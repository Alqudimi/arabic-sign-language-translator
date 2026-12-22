"""MediaPipe hand-landmark extraction with a robust preprocessing cascade.

The MediaPipe palm detector struggles with tiny grayscale crops (64x64
ArASL images), thin-hand borders and noisy backgrounds. Instead of a single
detection attempt, every image walks a cascade of cheap preprocessing
variants until a hand is found::

    raw  ->  replicate-pad  ->  pad + bilateral denoise  ->  pad + upscale

Each variant records the strategy that finally succeeded, so dataset rows
carry their provenance and weak extraction paths stay measurable.

The cascade names are stable identifiers persisted in the ``strategy``
column of every landmark row (``raw``, ``pad1``, ``pad1-bilateral``, ...).
"""

from __future__ import annotations

import urllib.request
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from arsl.config import ExtractionConfig
from arsl.constants import (
    HAND_SCALE_ANCHOR_INDEX,
    NUM_HAND_LANDMARKS,
    WRIST_INDEX,
)
from arsl.exceptions import ExtractionError
from arsl.logging_utils import get_logger

logger = get_logger(__name__)

#: Official Google-hosted hand-landmark model bundle (Apache 2.0).
HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

#: Fallback mirror (same Google file, mirrored on Hugging Face).
HAND_LANDMARKER_FALLBACK_URL = (
    "https://huggingface.co/eng7mi/arabic-sign-language-translator/"
    "resolve/main/hand_landmarker.task"
)

#: Layout: primary hand (63) then secondary hand (63) in image space.
LANDMARKS_PER_ROW = 2 * NUM_HAND_LANDMARKS * 3
#: Detection scores of the (up to) two detected hands.
SCORES_PER_ROW = 2


# --------------------------------------------------------------------------- #
# Preprocessing variants
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class CascadeStep:
    """One preprocessing variant: a name and a small-image-only flag."""

    name: str
    preprocess: Callable[[np.ndarray], np.ndarray]
    #: Upscaling steps are skipped for images that are already large enough.
    upscale_only: bool = False


def _identity(image: np.ndarray) -> np.ndarray:
    return image


def _replicate_pad(image: np.ndarray, border: int) -> np.ndarray:
    return cv2.copyMakeBorder(
        image, border, border, border, border, cv2.BORDER_REPLICATE
    )


def _bilateral(image: np.ndarray) -> np.ndarray:
    return cv2.bilateralFilter(image, 9, 75, 75)


def _upscale(image: np.ndarray, factor: float) -> np.ndarray:
    height, width = image.shape[:2]
    return cv2.resize(
        image,
        (int(width * factor), int(height * factor)),
        interpolation=cv2.INTER_CUBIC,
    )


def build_cascade(config: ExtractionConfig) -> tuple[CascadeStep, ...]:
    """Preprocessing variants tried in order, cheapest first.

    Upscale variants (built from ``config.retry_scale_factors``) are skipped
    at runtime for images whose short side already reaches
    ``config.upscale_short_side``.
    """
    cascade: list[CascadeStep] = [
        CascadeStep("raw", _identity),
        CascadeStep("pad1", lambda image: _replicate_pad(image, 1)),
        CascadeStep(
            "pad1-bilateral", lambda image: _bilateral(_replicate_pad(image, 1))
        ),
        CascadeStep(
            "pad15-bilateral", lambda image: _bilateral(_replicate_pad(image, 15))
        ),
    ]
    for factor in config.retry_scale_factors:
        if factor <= 1.0:
            continue
        label = f"pad1-up{int(round(factor))}-bilateral"

        def _step(image: np.ndarray, f: float = factor) -> np.ndarray:
            return _bilateral(_upscale(_replicate_pad(image, 1), f))

        cascade.append(CascadeStep(label, _step, upscale_only=True))
    return tuple(cascade)


#: Default cascade used by the predictor for still-image inference.
PREPROCESSING_CASCADE: tuple[CascadeStep, ...] = build_cascade(ExtractionConfig())


def ensure_hand_landmarker_model(model_path: Path) -> Path:
    """Make sure the MediaPipe .task bundle exists, downloading it if needed.

    Raises:
        ExtractionError: If the model cannot be downloaded.
    """
    if model_path.is_file() and model_path.stat().st_size > 0:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    for url in (HAND_LANDMARKER_URL, HAND_LANDMARKER_FALLBACK_URL):
        try:
            logger.info("Fetching hand landmarker model from %s ...", url)
            with urllib.request.urlopen(url, timeout=120) as response:
                data = response.read()
            model_path.write_bytes(data)
            logger.info(
                "Hand landmarker model saved: %s (%.1f MB)", model_path, len(data) / 1e6
            )
            return model_path
        except OSError as error:
            logger.warning("Download failed (%s); trying fallback", error)
    raise ExtractionError(
        f"Could not fetch the hand landmarker model to {model_path}. "
        f"Download it manually from {HAND_LANDMARKER_URL}."
    )


# --------------------------------------------------------------------------- #
# Extraction result types
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class LandmarkRow:
    """One extraction outcome in the unified schema (without label mapping)."""

    image_id: str
    source: str
    label: str
    width: int
    height: int
    ok: bool
    strategy: str
    n_hands: int
    landmarks: np.ndarray  # (126,) float32, image-space
    scores: np.ndarray  # (2,) float32
    handedness: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "image_id": self.image_id,
            "source": self.source,
            "label": self.label,
            "width": self.width,
            "height": self.height,
            "ok": self.ok,
            "strategy": self.strategy,
            "n_hands": self.n_hands,
            "landmarks": self.landmarks.tolist(),
            "scores": self.scores.tolist(),
            "handedness": list(self.handedness),
        }


def _empty_landmarks() -> np.ndarray:
    return np.zeros(LANDMARKS_PER_ROW, dtype=np.float32)


# --------------------------------------------------------------------------- #
# Worker-side extraction
# --------------------------------------------------------------------------- #
_WORKER_STATE: dict[str, object] = {}


def _init_worker(
    model_path: str,
    min_detection_confidence: float,
    num_hands: int,
    cascade_steps: tuple[tuple[str, bool], ...],
) -> None:
    """Process initializer: preload libraries, landmarker and cascade.

    The cascade is rebuilt here from plain tuples because callables cannot
    cross process boundaries.
    """
    from arsl.runtime import ensure_runtime_libraries

    ensure_runtime_libraries()
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=num_hands,
        min_hand_detection_confidence=min_detection_confidence,
    )
    _WORKER_STATE["landmarker"] = mp_vision.HandLandmarker.create_from_options(options)
    _WORKER_STATE["cascade"] = _cascade_from_serialised(cascade_steps)


def _serialise_cascade(
    cascade: tuple[CascadeStep, ...],
) -> tuple[tuple[str, bool], ...]:
    return tuple((step.name, step.upscale_only) for step in cascade)


def _cascade_from_serialised(
    steps: tuple[tuple[str, bool], ...],
) -> tuple[CascadeStep, ...]:
    builders: dict[str, Callable[[], CascadeStep]] = {
        "raw": lambda: CascadeStep("raw", _identity),
        "pad1": lambda: CascadeStep(
            "pad1", lambda image: _replicate_pad(image, 1)
        ),
        "pad1-bilateral": lambda: CascadeStep(
            "pad1-bilateral", lambda image: _bilateral(_replicate_pad(image, 1))
        ),
        "pad15-bilateral": lambda: CascadeStep(
            "pad15-bilateral", lambda image: _bilateral(_replicate_pad(image, 15))
        ),
    }

    def _upscaler(name: str) -> CascadeStep:
        factor = float(name.split("-up")[1].split("-")[0])

        def _step(image: np.ndarray) -> np.ndarray:
            return _bilateral(_upscale(_replicate_pad(image, 1), factor))

        return CascadeStep(name, _step, upscale_only=True)

    cascade = []
    for name, upscale_only in steps:
        if name in builders:
            cascade.append(builders[name]())
        elif "-up" in name:
            cascade.append(_upscaler(name))
        else:
            raise ExtractionError(f"unknown cascade step '{name}'")
    return tuple(cascade)


def _to_mediapipe_image(image_bgr: np.ndarray):
    import mediapipe as mp

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


def _decode_image(data: bytes) -> np.ndarray:
    """Decode encoded bytes into a 3-channel BGR image."""
    array = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("undecodable image bytes")
    return image


def _downscale_if_needed(image: np.ndarray, max_long_side: int) -> np.ndarray:
    long_side = max(image.shape[:2])
    if long_side <= max_long_side:
        return image
    ratio = max_long_side / long_side
    return cv2.resize(
        image,
        (int(image.shape[1] * ratio), int(image.shape[0] * ratio)),
        interpolation=cv2.INTER_AREA,
    )


def _hand_matrix(detection, hand_index: int) -> tuple[np.ndarray, float, str]:
    """One hand as a (21, 3) matrix plus detection score and handedness."""
    hand = detection.hand_landmarks[hand_index]
    handed = detection.handedness[hand_index][0]
    matrix = np.array(
        [[point.x, point.y, point.z] for point in hand], dtype=np.float64
    )
    return matrix, float(handed.score), str(handed.category_name)


def _valid_landmarks(matrix: np.ndarray) -> bool:
    """Reject degenerate detections (all landmarks collapsed onto the wrist)."""
    span = np.linalg.norm(matrix[HAND_SCALE_ANCHOR_INDEX] - matrix[WRIST_INDEX])
    return bool(span > 1e-4)


def detect_hand_landmarks(
    image_bgr: np.ndarray,
    landmarker,
    cascade: tuple[CascadeStep, ...],
    upscale_short_side: int,
) -> tuple[str, object] | None:
    """Run the cascade; return ``(strategy, detection)`` on first success."""
    for step in cascade:
        if step.upscale_only and min(image_bgr.shape[:2]) >= upscale_short_side:
            continue
        prepared = step.preprocess(image_bgr)
        if prepared.shape[0] < 2 or prepared.shape[1] < 2:
            continue
        try:
            detection = landmarker.detect(_to_mediapipe_image(prepared))
        except Exception:  # noqa: BLE001 - one bad variant must not kill the run
            continue
        if not detection.hand_landmarks:
            continue
        primary = np.array(
            [[p.x, p.y, p.z] for p in detection.hand_landmarks[0]], dtype=np.float64
        )
        if _valid_landmarks(primary):
            return step.name, detection
    return None


def _extract_payload(payload, config: ExtractionConfig) -> LandmarkRow:
    """Full extraction for one image payload (runs inside a worker process)."""
    landmarker = _WORKER_STATE["landmarker"]
    cascade = _WORKER_STATE["cascade"]
    try:
        image = _decode_image(payload.data)
    except ValueError:
        return _failed_row(payload)
    image = _downscale_if_needed(image, config.max_image_long_side)
    height, width = image.shape[:2]

    found = detect_hand_landmarks(
        image, landmarker, cascade, config.upscale_short_side
    )
    if found is None:
        return _failed_row(payload, width=width, height=height)
    strategy, detection = found

    landmarks = _empty_landmarks()
    scores = np.zeros(SCORES_PER_ROW, dtype=np.float32)
    labels: list[str] = []
    for hand_index in range(min(len(detection.hand_landmarks), 2)):
        matrix, score, handed = _hand_matrix(detection, hand_index)
        offset = hand_index * NUM_HAND_LANDMARKS * 3
        landmarks[offset : offset + NUM_HAND_LANDMARKS * 3] = matrix.reshape(-1)
        scores[hand_index] = score
        labels.append(handed)
    return LandmarkRow(
        image_id=payload.image_id,
        source=payload.source,
        label=payload.label,
        width=width,
        height=height,
        ok=True,
        strategy=strategy,
        n_hands=len(detection.hand_landmarks),
        landmarks=landmarks.astype(np.float32),
        scores=scores,
        handedness=tuple(labels),
    )


def _failed_row(payload, width: int = 0, height: int = 0) -> LandmarkRow:
    return LandmarkRow(
        image_id=payload.image_id,
        source=payload.source,
        label=payload.label,
        width=width,
        height=height,
        ok=False,
        strategy="none",
        n_hands=0,
        landmarks=_empty_landmarks(),
        scores=np.zeros(SCORES_PER_ROW, dtype=np.float32),
        handedness=(),
    )


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def _done_image_ids(output_dir: Path, source: str) -> set[str]:
    """Image ids already extracted in previous part files (resume support)."""
    import pyarrow.parquet as pq

    done: set[str] = set()
    for path in sorted(output_dir.glob(f"{source}_part*.parquet")):
        table = pq.read_table(path, columns=["image_id"])
        done.update(table.column("image_id").to_pylist())
    if done:
        logger.info("Resume: %d images already extracted for %s", len(done), source)
    return done


def _part_schema():
    import pyarrow as pa

    return {
        "image_id": pa.string(),
        "source": pa.string(),
        "label": pa.string(),
        "width": pa.int32(),
        "height": pa.int32(),
        "ok": pa.bool_(),
        "strategy": pa.string(),
        "n_hands": pa.int8(),
        "landmarks": pa.list_(pa.float32(), 126),
        "scores": pa.list_(pa.float32(), 2),
        "handedness": pa.list_(pa.string()),
    }


def _write_part(rows: list[dict[str, object]], path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = _part_schema()
    table = pa.table(
        {
            name: pa.array([row[name] for row in rows], type=type_)
            for name, type_ in schema.items()
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def _merge_parts(output_dir: Path, source: str) -> Path:
    """Concatenate all part files into one per-source parquet (streamed)."""
    import pyarrow.parquet as pq

    parts = sorted(output_dir.glob(f"{source}_part*.parquet"))
    if not parts:
        raise ExtractionError(f"no extraction output for source '{source}'")
    destination = output_dir / f"{source}.parquet"
    writer = None
    total = 0
    try:
        for part in parts:
            reader = pq.ParquetFile(part)
            for batch in reader.iter_batches(batch_size=8192):
                if writer is None:
                    writer = pq.ParquetWriter(destination, reader.schema_arrow)
                writer.write_batch(batch)
                total += batch.num_rows
    finally:
        if writer is not None:
            writer.close()
    for path in parts:
        path.unlink()
    logger.info("Merged %d parts -> %s (%d rows)", len(parts), destination, total)
    return destination


def _bounded_payload_batches(
    payloads: Iterable,
    workers: int,
    max_batch_bytes: int,
) -> Iterator[list]:
    """Yield bounded batches of payloads for worker submission.

    Keeps both the number of queued payloads and their encoded size below
    the configured ceilings, so the producer never materialises the whole
    archive in memory.
    """
    target = max(workers * 4, 8)
    batch: list = []
    inflight = 0
    for payload in payloads:
        batch.append(payload)
        inflight += len(payload.data)
        if len(batch) >= target or inflight >= max_batch_bytes:
            yield batch
            batch = []
            inflight = 0
    if batch:
        yield batch


def run_extraction(
    payloads: Iterable,
    output_dir: Path,
    model_path: Path,
    config: ExtractionConfig,
    source: str,
) -> Path:
    """Extract landmarks for every payload of one source.

    Args:
        payloads: Iterable of :class:`arsl.data.ingest.ImagePayload`.
        output_dir: Directory for per-source parquet output.
        model_path: Path to the MediaPipe hand-landmarker ``.task`` file.
        config: Extraction settings (workers, confidence, cascade, ...).
        source: Source id, used for output naming and resume bookkeeping.

    Returns:
        Path to the merged per-source parquet file.

    Raises:
        ExtractionError: If no payload could be processed at all.
    """
    from concurrent.futures import ProcessPoolExecutor, as_completed

    ensure_hand_landmarker_model(model_path)
    cascade = build_cascade(config)
    output_dir.mkdir(parents=True, exist_ok=True)
    done_ids = _done_image_ids(output_dir, source)

    part_index = _next_part_index(output_dir, source)
    buffer: list[dict[str, object]] = []
    extracted = 0
    failed = 0
    skipped_resume = 0

    def _flush() -> None:
        nonlocal part_index, buffer
        if not buffer:
            return
        _write_part(buffer, output_dir / f"{source}_part{part_index:04d}.parquet")
        part_index += 1
        buffer = []

    with ProcessPoolExecutor(
        max_workers=config.workers,
        initializer=_init_worker,
        initargs=(
            str(model_path),
            config.min_detection_confidence,
            config.max_num_hands,
            _serialise_cascade(cascade),
        ),
    ) as pool:
        for batch in _bounded_payload_batches(
            payloads, config.workers, config.max_batch_bytes
        ):
            futures = [
                pool.submit(_extract_payload, payload, config) for payload in batch
            ]
            for future in as_completed(futures):
                row = future.result()
                if not row.ok:
                    failed += 1
                    continue
                if row.image_id in done_ids:
                    skipped_resume += 1
                    continue
                buffer.append(row.to_dict())
                done_ids.add(row.image_id)
                extracted += 1
            if len(buffer) >= config.checkpoint_batch_size:
                _flush()
                logger.info(
                    "%s: %d extracted | %d no-hand | %d resumed-skip",
                    source, extracted, failed, skipped_resume,
                )
    _flush()
    if extracted + failed + skipped_resume == 0:
        raise ExtractionError(f"source '{source}' produced no payloads")
    merged = _merge_parts(output_dir, source)
    logger.info(
        "Extraction complete for %s: %d ok / %d no-hand / %d resumed-skip",
        source, extracted, failed, skipped_resume,
    )
    return merged


def _next_part_index(output_dir: Path, source: str) -> int:
    """First unused part index for a source (for resumable writes)."""
    indices = [
        int(path.stem.split("part")[-1])
        for path in output_dir.glob(f"{source}_part*.parquet")
    ]
    return max(indices) + 1 if indices else 0
