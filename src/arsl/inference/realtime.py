"""Real-time translation loop: webcam / video file -> Arabic text overlay.

The loop wires together :class:`~arsl.inference.predictor.SignLanguagePredictor`
and :class:`~arsl.inference.smoothing.PredictionSmoother`, renders the
detected hand skeleton and the stable Arabic letter on every frame, and can
write the annotated stream to an output video for demos.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from arsl.config import PipelineConfig, SmoothingConfig
from arsl.constants import CANONICAL_LABELS
from arsl.inference.predictor import SignLanguagePredictor
from arsl.inference.smoothing import PredictionSmoother
from arsl.logging_utils import get_logger

logger = get_logger(__name__)

#: MediaPipe hand skeleton edges (pairs of landmark indices).
_HAND_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


def draw_landmarks(frame: np.ndarray, landmarks: np.ndarray | None) -> np.ndarray:
    """Draw the hand skeleton onto a frame (in place)."""
    if landmarks is None:
        return frame
    height, width = frame.shape[:2]
    points = [
        (int(x * width), int(y * height))
        for x, y, _ in landmarks
    ]
    for start, end in _HAND_EDGES:
        cv2.line(frame, points[start], points[end], (60, 180, 90), 2)
    for x, y in points:
        cv2.circle(frame, (x, y), 3, (30, 120, 255), -1)
    return frame


def draw_overlay(
    frame: np.ndarray,
    letter: str | None,
    confidence: float,
    caption: str,
) -> np.ndarray:
    """Render the big Arabic letter and status text (in place)."""
    if letter is not None:
        cv2.rectangle(frame, (12, 12), (150, 150), (245, 245, 245), -1)
        cv2.rectangle(frame, (12, 12), (150, 150), (60, 60, 60), 2)
        cv2.putText(
            frame, letter, (35, 115), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (20, 60, 160), 4
        )
        cv2.putText(
            frame, f"{confidence * 100:5.1f}%", (12, 178),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2,
        )
    cv2.putText(
        frame, caption, (12, frame.shape[0] - 16),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (250, 250, 250), 2,
    )
    return frame


def run_realtime_translation(
    predictor: SignLanguagePredictor,
    smoothing_config: SmoothingConfig,
    source: str | int = 0,
    output_video: Path | None = None,
    max_frames: int | None = None,
    show_window: bool = False,
    mirror: bool = True,
) -> dict[str, object]:
    """Run the translation loop over a webcam or video file.

    Args:
        predictor: Initialised predictor.
        smoothing_config: Smoothing settings.
        source: Camera index or video file path.
        output_video: Optional path for the annotated video.
        max_frames: Stop after N frames (used by tests and demos).
        show_window: Open a live window (requires a display).
        mirror: Flip the frame horizontally (natural for webcams).

    Returns:
        Summary dict with frame count, average FPS and the emitted text.
    """
    capture = cv2.VideoCapture(source if isinstance(source, int) else str(source))
    if not capture.isOpened():
        raise FileNotFoundError(f"Cannot open video source: {source}")

    smoother = PredictionSmoother(smoothing_config)
    writer = None
    if output_video is not None:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = capture.get(cv2.CAP_PROP_FPS) or 24.0
        writer = cv2.VideoWriter(
            str(output_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )

    emitted_letters: list[str] = []
    frame_index = 0
    started = time.time()
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if mirror:
                frame = cv2.flip(frame, 1)

            timestamp_ms = int(capture.get(cv2.CAP_PROP_POS_MSEC))
            if timestamp_ms <= 0:
                timestamp_ms = frame_index * 33

            prediction = predictor.predict_from_frame(frame, timestamp_ms)
            draw_landmarks(frame, prediction.landmarks)

            stable = smoother.update(
                prediction.letter_en, prediction.confidence
            )
            if stable is not None and (
                not emitted_letters or emitted_letters[-1] != stable
            ):
                emitted_letters.append(stable)

            letter_display = stable
            letter_ar = (
                CANONICAL_LABELS.get(letter_display, ("?", ""))[0] if letter_display else None
            )
            text_so_far = "".join(
                CANONICAL_LABELS.get(letter, ("",))[0] for letter in emitted_letters[-12:]
            )
            caption = (
                f"ArSL -> Arabic  |  text: {text_so_far}"
                if emitted_letters
                else "ArSL -> Arabic  |  show a hand sign..."
            )
            draw_overlay(frame, letter_ar, prediction.confidence, caption)

            if writer is not None:
                writer.write(frame)
            if show_window:
                cv2.imshow("ArSL translator (q to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_index += 1
            if max_frames is not None and frame_index >= max_frames:
                break
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if show_window:
            cv2.destroyAllWindows()

    elapsed = time.time() - started
    summary = {
        "frames": frame_index,
        "fps": frame_index / elapsed if elapsed > 0 else 0.0,
        "text": "".join(emitted_letters),
        "letters": emitted_letters,
    }
    logger.info(
        "Realtime run: %d frames, %.1f FPS, text=%r",
        summary["frames"], summary["fps"], summary["text"],
    )
    return summary


def build_default_config() -> PipelineConfig:
    """Default pipeline configuration for the demo runner."""
    return PipelineConfig()
