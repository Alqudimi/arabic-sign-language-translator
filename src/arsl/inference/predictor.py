"""End-to-end predictor: BGR frame -> Arabic letter.

Combines the three stages of the system: MediaPipe hand-landmark detection,
feature normalisation, and classifier inference (Torch or ONNX).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from arsl.constants import DATA_DIR
from arsl.data.features import build_feature_vector
from arsl.data.landmarks import PREPROCESSING_CASCADE, ensure_hand_landmarker_model
from arsl.exceptions import BundleError
from arsl.modeling.persistence import load_bundle

#: Result payload of one classified frame.


@dataclass(frozen=True, slots=True)
class Prediction:
    """Result of classifying one frame."""

    letter_ar: str | None
    letter_en: str | None
    class_id: int
    confidence: float
    hand_detected: bool
    landmarks: np.ndarray | None  # (21, 3) primary hand, image coordinates


class SignLanguagePredictor:
    """Turns images into Arabic sign-language letters.

    Args:
        bundle_dir: Model bundle produced by training.
        prefer_onnx: When True and ``model.onnx`` exists, run the ONNX graph
            instead of PyTorch (portable, dependency-free inference).
        model_path: Path to the MediaPipe hand-landmarker .task file.
        min_detection_confidence: MediaPipe detection threshold (video mode).
    """

    def __init__(
        self,
        bundle_dir: Path,
        prefer_onnx: bool = False,
        model_path: Path | None = None,
        min_detection_confidence: float = 0.40,
    ) -> None:
        from arsl.runtime import ensure_runtime_libraries

        # Pre-load GPU dispatch libraries BEFORE any (lazy) MediaPipe import.
        ensure_runtime_libraries()

        self._model_path = model_path or DATA_DIR / "assets" / "hand_landmarker.task"
        ensure_hand_landmarker_model(self._model_path)

        self._onnx_path = bundle_dir / "model.onnx"
        self._use_onnx = prefer_onnx and self._onnx_path.is_file()

        self._bundle = None if self._use_onnx else load_bundle(bundle_dir)
        self._session = None
        if self._use_onnx:
            self._session = self._make_onnx_session(self._onnx_path)

        self._class_order, self._labels = self._read_labels(bundle_dir)
        self._class_biases = self._read_class_biases(bundle_dir)
        self._min_detection_confidence = min_detection_confidence
        self._video_landmarker = None
        self._image_landmarker = None

    # ------------------------------------------------------------------ setup

    @staticmethod
    def _make_onnx_session(path: Path):
        """Create an ONNX Runtime session on the CPU provider."""
        import onnxruntime as ort

        return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    @staticmethod
    def _read_labels(bundle_dir: Path) -> tuple[tuple[str, ...], dict[str, str]]:
        """Load (class order, folder -> Arabic letter) from the bundle."""
        import json

        payload = json.loads((bundle_dir / "labels.json").read_text(encoding="utf-8"))
        return tuple(payload["class_order"]), payload["labels"]

    @staticmethod
    def _read_class_biases(bundle_dir: Path) -> np.ndarray | None:
        """Optional per-class calibration biases shipped with the bundle."""
        import json

        path = bundle_dir / "class_biases.json"
        if not path.is_file():
            return None
        return np.asarray(json.loads(path.read_text(encoding="utf-8"))["biases"])

    def _get_video_landmarker(self):
        """Create (once) the VIDEO-mode landmarker for the realtime loop."""
        if self._video_landmarker is None:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            from arsl.runtime import ensure_runtime_libraries

            ensure_runtime_libraries()
            options = mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(self._model_path)),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=self._min_detection_confidence,
                min_tracking_confidence=self._min_detection_confidence,
            )
            self._video_landmarker = mp_vision.HandLandmarker.create_from_options(options)
        return self._video_landmarker

    def _get_image_landmarker(self):
        """Create (once) the IMAGE-mode landmarker for still images."""
        if self._image_landmarker is None:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            from arsl.runtime import ensure_runtime_libraries

            ensure_runtime_libraries()
            options = mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(self._model_path)),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_hands=2,
                min_hand_detection_confidence=0.10,
            )
            self._image_landmarker = mp_vision.HandLandmarker.create_from_options(options)
        return self._image_landmarker

    # ------------------------------------------------------------ classification

    def _classify_features(self, features: np.ndarray) -> tuple[int, float, np.ndarray]:
        """Return ``(class_id, confidence, probabilities)`` for one vector."""
        batch = features.reshape(1, -1).astype(np.float32)
        if self._use_onnx:
            (input_meta,) = self._session.get_inputs()
            logits = self._session.run(None, {input_meta.name: batch})[0]
        else:
            import torch

            with torch.inference_mode():
                logits = (
                    self._bundle.model(torch.from_numpy(batch)).numpy()
                )
        probabilities = _softmax(logits[0])
        if self._class_biases is not None:
            from arsl.modeling.calibration import apply_class_biases

            probabilities = apply_class_biases(
                probabilities.reshape(1, -1), self._class_biases
            )[0]
        class_id = int(np.argmax(probabilities))
        return class_id, float(probabilities[class_id]), probabilities

    def _prediction_from_detection(self, detection, hand, handed) -> Prediction:
        matrix = np.array([[p.x, p.y, p.z] for p in hand], dtype=np.float64)
        features = build_feature_vector(
            primary=matrix,
            secondary=None,
            primary_is_left=handed[0].category_name == "Left",
        )
        class_id, confidence, _ = self._classify_features(features)
        folder = self._class_order[class_id]
        arabic = self._labels.get(folder, "?")
        return Prediction(arabic, folder, class_id, confidence, True, matrix)

    # ------------------------------------------------------------- public API

    def predict_from_frame(self, frame_bgr: np.ndarray, timestamp_ms: int) -> Prediction:
        """Classify one video frame (VIDEO mode, temporally smoothed landmarks).

        Args:
            frame_bgr: OpenCV BGR frame.
            timestamp_ms: Monotonic frame timestamp in milliseconds.
        """
        import mediapipe as mp

        landmarker = self._get_video_landmarker()
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        detection = landmarker.detect_for_video(mp_image, timestamp_ms)
        if not detection.hand_landmarks:
            return Prediction(None, None, -1, 0.0, False, None)
        hand, handed = self._best_hand(detection)
        return self._prediction_from_detection(detection, hand, handed)

    def predict_from_image(self, image_bgr: np.ndarray) -> Prediction:
        """Classify a still image using the extraction cascade (offline mode)."""
        for step in PREPROCESSING_CASCADE:
            prepared = step.preprocess(image_bgr)
            mp_image = _to_mediapipe_image(prepared)
            detection = self._get_image_landmarker().detect(mp_image)
            if detection.hand_landmarks:
                hand, handed = self._best_hand(detection)
                return self._prediction_from_detection(detection, hand, handed)
        return Prediction(None, None, -1, 0.0, False, None)

    @staticmethod
    def _best_hand(detection) -> tuple:
        """Pick the highest-confidence hand from a MediaPipe detection."""
        ordered = sorted(
            zip(detection.hand_landmarks, detection.handedness, strict=False),
            key=lambda pair: -pair[1][0].score,
        )
        return ordered[0]


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = np.exp(values - values.max())
    return shifted / shifted.sum()


def _to_mediapipe_image(rgb_array: np.ndarray):
    """Wrap an RGB numpy array into a MediaPipe image object."""
    import mediapipe as mp

    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_array)


def load_predictor(
    bundle_dir: Path | None = None, prefer_onnx: bool = False
) -> SignLanguagePredictor:
    """Convenience factory used by the CLI.

    Raises:
        BundleError: If no trained bundle exists yet.
    """
    from arsl.constants import MODEL_BUNDLE_DIR

    directory = bundle_dir or MODEL_BUNDLE_DIR
    if not (directory / "labels.json").is_file():
        raise BundleError(
            f"No trained model bundle at {directory}. Train first: `arsl train`."
        )
    return SignLanguagePredictor(directory, prefer_onnx=prefer_onnx)
