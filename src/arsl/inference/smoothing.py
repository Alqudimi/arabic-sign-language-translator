"""Temporal smoothing for real-time predictions.

Single-frame classification is noisy; viewers expect stable text. This
module implements a sliding-window majority vote with a stability rule:
a letter is only emitted once it has been the dominant class for
``min_stable_frames`` consecutive frames with sufficient confidence.
"""

from __future__ import annotations

from collections import Counter, deque

from arsl.config import SmoothingConfig


class PredictionSmoother:
    """Sliding-window stabiliser for streamed predictions."""

    def __init__(self, config: SmoothingConfig) -> None:
        self._config = config
        self._window: deque[tuple[str, float]] = deque(maxlen=config.window_size)
        self._stable_counter = 0
        self._stable_label: str | None = None

    def update(self, letter: str | None, confidence: float) -> str | None:
        """Feed one frame; return the currently stable letter (or None).

        Args:
            letter: Predicted letter of this frame (None when no hand found).
            confidence: Class probability of this frame's prediction.
        """
        effective_letter = (
            letter if letter is not None and confidence >= self._config.min_confidence else None
        )
        self._window.append((effective_letter, confidence))

        if self._stable_label is not None and effective_letter == self._stable_label:
            self._stable_counter += 1
        else:
            self._stable_counter = 1
            self._stable_label = effective_letter

        if self._stable_counter >= self._config.min_stable_frames:
            return self._stable_label
        return None

    def dominant_letter(self) -> tuple[str | None, float]:
        """Most frequent letter in the window and its average confidence."""
        valid = [(letter, conf) for letter, conf in self._window if letter is not None]
        if not valid:
            return None, 0.0
        counts = Counter(letter for letter, _ in valid)
        letter, occurrences = counts.most_common(1)[0]
        average_confidence = sum(
            conf for candidate, conf in valid if candidate == letter
        ) / max(occurrences, 1)
        return letter, float(average_confidence)

    def reset(self) -> None:
        """Clear the window (e.g., after emitting a letter)."""
        self._window.clear()
        self._stable_counter = 0
        self._stable_label = None
