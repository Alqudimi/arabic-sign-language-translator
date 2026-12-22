"""Tests for the real-time prediction smoother."""

from __future__ import annotations

from arsl.config import SmoothingConfig
from arsl.inference.smoothing import PredictionSmoother


def test_no_letter_without_stability():
    smoother = PredictionSmoother(SmoothingConfig(min_stable_frames=3))
    assert smoother.update("bb", 0.9) is None
    assert smoother.update("bb", 0.9) is None
    assert smoother.update("bb", 0.9) == "bb"


def test_flickering_predictions_stay_unstable():
    smoother = PredictionSmoother(SmoothingConfig(min_stable_frames=4))
    outputs = [smoother.update("bb" if i % 2 == 0 else "seen", 0.9) for i in range(10)]
    assert outputs == [None] * 10


def test_low_confidence_is_ignored():
    smoother = PredictionSmoother(SmoothingConfig(min_stable_frames=2, min_confidence=0.9))
    assert smoother.update("bb", 0.5) is None
    assert smoother.update("bb", 0.5) is None


def test_dominant_letter_counts():
    smoother = PredictionSmoother(SmoothingConfig(window_size=5))
    for _ in range(4):
        smoother.update("aleff", 0.8)
    smoother.update("bb", 0.99)
    letter, confidence = smoother.dominant_letter()
    assert letter == "aleff"
    assert 0.0 < confidence <= 1.0


def test_reset_clears_history():
    smoother = PredictionSmoother(SmoothingConfig(min_stable_frames=2))
    smoother.update("bb", 0.9)
    smoother.reset()
    assert smoother.dominant_letter() == (None, 0.0)
