"""Per-source ingest: physical archive layout -> stream of image payloads.

Each source has one small layout descriptor here; everything downstream
(landmark extraction, unification) is source-agnostic. Adding a new source
means registering its manifest in :mod:`arsl.data.sources` and adding one
generator function here.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

from arsl.constants import CANONICAL_CLASS_ORDER
from arsl.data.sources import SourceManifest, get_source
from arsl.exceptions import UnknownSourceError
from arsl.logging_utils import get_logger

logger = get_logger(__name__)

#: File extensions treated as images when walking archives.
IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})


@dataclass(frozen=True, slots=True)
class ImagePayload:
    """One image on its way into the extraction pipeline.

    ``label`` keeps the source-native class name (for provenance); the
    canonical mapping to a class id happens in :mod:`arsl.data.unify`.
    """

    image_id: str
    source: str
    label: str
    data: bytes


def build_payload_provider(
    source: str, raw_dir: Path
) -> tuple[SourceManifest, Iterator[ImagePayload]]:
    """Return the manifest and a lazy payload stream for one source.

    Args:
        source: Source id (``aslad``, ``arasl``, ``arsl21l``, ``aasl``).
        raw_dir: Directory the downloaded archives live in.

    Raises:
        UnknownSourceError: If the source has no layout descriptor.
    """
    manifest = get_source(source)
    providers = {
        "aslad": _aslad_payloads,
        "arasl": _arasl_payloads,
        "arsl21l": _arsl21l_payloads,
        "aasl": _aasl_payloads,
    }
    provider = providers.get(source)
    if provider is None:
        raise UnknownSourceError(f"No ingest layout registered for '{source}'")
    return manifest, provider(raw_dir)


# --------------------------------------------------------------------------- #
# Zip-walking helpers
# --------------------------------------------------------------------------- #
def _is_image_entry(entry: str) -> bool:
    name = entry.rsplit("/", 1)[-1]
    if not name or name.startswith("."):
        return False
    return Path(name).suffix.lower() in IMAGE_EXTENSIONS


def _zip_payloads(
    archive: Path, source: str, class_index: int
) -> Iterator[ImagePayload]:
    """Yield payloads from a zip whose class is a fixed path segment."""
    with ZipFile(archive) as zip_file:
        entries = sorted(
            entry
            for entry in zip_file.namelist()
            if _is_image_entry(entry) and not entry.startswith("__MACOSX")
        )
        for entry in entries:
            parts = entry.split("/")
            if len(parts) <= class_index:
                continue
            yield ImagePayload(
                image_id=f"{source}/{entry}",
                source=source,
                label=parts[class_index],
                data=zip_file.read(entry),
            )


def _find_archives(raw_dir: Path, source: str) -> list[Path]:
    """All zip archives belonging to a source, sorted for determinism."""
    directory = raw_dir / source
    if not directory.is_dir():
        raise FileNotFoundError(
            f"Raw data for '{source}' not found under {directory}. "
            "Run `arsl download --source " + source + "` first."
        )
    archives = sorted(directory.glob("*.zip"))
    if not archives:
        raise FileNotFoundError(f"No zip archives for '{source}' in {directory}")
    return archives


# --------------------------------------------------------------------------- #
# Source layouts
# --------------------------------------------------------------------------- #
def _aslad_payloads(raw_dir: Path) -> Iterator[ImagePayload]:
    """ASLAD-190K zip: ``ASLAD-190K/ASLAD-190K/<class>/<file>``.

    The archive also contains the ``ASLAD-96K`` subset; those entries are
    skipped to avoid duplicating images.
    """
    for archive in _find_archives(raw_dir, "aslad"):
        logger.info("Reading ASLAD archive %s", archive.name)
        with ZipFile(archive) as zip_file:
            entries = sorted(
                entry
                for entry in zip_file.namelist()
                if _is_image_entry(entry)
                and not entry.startswith("__MACOSX")
                and "ASLAD-96K" not in entry
            )
            for entry in entries:
                parts = entry.split("/")
                if len(parts) < 4:
                    continue
                yield ImagePayload(
                    image_id=f"aslad/{entry}",
                    source="aslad",
                    label=parts[-2],
                    data=zip_file.read(entry),
                )


def _parquet_image_payloads(
    raw_dir: Path, source: str, data_subdir: str, pattern: str
) -> Iterator[tuple[bytes, str]]:
    """Yield ``(data, embedded_path)`` from HF parquet shards.

    The Hugging Face sources (ArASL and ArSL21L) both store images as
    ``{bytes, path}`` structs; callers derive the label and the identity
    from the embedded path or a separate label column.
    """
    import pyarrow.parquet as pq

    directory = raw_dir / source / data_subdir
    if not directory.is_dir():
        raise FileNotFoundError(
            f"Raw data for '{source}' not found under {directory}. "
            f"Run `arsl download --source {source}` first."
        )
    for parquet_path in sorted(directory.glob(pattern)):
        logger.info("Reading %s shard %s", source, parquet_path.name)
        parquet = pq.ParquetFile(parquet_path)
        for batch in parquet.iter_batches(batch_size=256):
            for image in batch.column("image").to_pylist():
                data = image["bytes"] if isinstance(image, dict) else image
                embedded_path = image.get("path", "") if isinstance(image, dict) else ""
                yield data, embedded_path


def _arasl_payloads(raw_dir: Path) -> Iterator[ImagePayload]:
    """ArASL parquet: images carry their original archive path.

    The embedded path looks like
    ``ArASL_Database_54K_Final/ArASL_Database_54K_Final/<class>/<file>``
    and its parent folder is the canonical class name.
    """
    for data, embedded_path in _parquet_image_payloads(
        raw_dir, "arasl", "data", "*.parquet"
    ):
        if not embedded_path:
            continue
        yield ImagePayload(
            image_id=f"arasl/{embedded_path}",
            source="arasl",
            label=embedded_path.split("/")[-2],
            data=data,
        )


def _arsl21l_payloads(raw_dir: Path) -> Iterator[ImagePayload]:
    """ArSL21L parquet: ``image`` struct plus a canonical class-label id.

    Class-label ids follow the canonical class order (see the dataset card
    of ``arbml/ArSL21L``).
    """
    import pyarrow.parquet as pq

    directory = raw_dir / "arsl21l" / "data"
    if not directory.is_dir():
        raise FileNotFoundError(
            f"Raw data for 'arsl21l' not found under {directory}. "
            "Run `arsl download --source arsl21l` first."
        )
    for parquet_path in sorted(directory.glob("train-*.parquet")):
        logger.info("Reading ArSL21L shard %s", parquet_path.name)
        parquet = pq.ParquetFile(parquet_path)
        row_offset = 0
        for batch in parquet.iter_batches(batch_size=256):
            images = batch.column("image").to_pylist()
            labels = batch.column("label").to_pylist()
            for local_index, (image, label_id) in enumerate(zip(images, labels, strict=True)):
                data = image["bytes"] if isinstance(image, dict) else image
                yield ImagePayload(
                    image_id=f"arsl21l/{parquet_path.name}#{row_offset + local_index:06d}",
                    source="arsl21l",
                    label=CANONICAL_CLASS_ORDER[int(label_id)],
                    data=data,
                )
            row_offset += len(images)


def _aasl_payloads(raw_dir: Path) -> Iterator[ImagePayload]:
    """AASL zip: ``RGB ArSL dataset/<class>/<file>`` (English class names)."""
    for archive in _find_archives(raw_dir, "aasl"):
        logger.info("Reading AASL archive %s", archive.name)
        with ZipFile(archive) as zip_file:
            entries = sorted(
                entry
                for entry in zip_file.namelist()
                if _is_image_entry(entry) and not entry.startswith("__MACOSX")
            )
            for entry in entries:
                parts = entry.split("/")
                if len(parts) < 3:
                    continue
                yield ImagePayload(
                    image_id=f"aasl/{entry}",
                    source="aasl",
                    label=parts[-2],
                    data=zip_file.read(entry),
                )
