"""Tests for per-class calibration: floor lifting, no test leakage."""

from __future__ import annotations

import numpy as np

from arsl.modeling.calibration import (
    apply_class_biases,
    optimize_class_biases,
    robust_class_biases,
)


def _skewed_probabilities(rows: int = 3000, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Three classes where class 2 loses the argmax to class 0 half the time."""
    rng = np.random.default_rng(seed)
    targets = rng.integers(0, 3, size=rows)
    probabilities = np.zeros((rows, 3), dtype=np.float64)
    for row in range(rows):
        true_class = targets[row]
        if true_class == 2:
            probabilities[row] = [0.50, 0.05, 0.45]
        else:
            probabilities[row] = [0.90 if true_class == 0 else 0.05,
                                  0.05 if true_class == 0 else 0.90,
                                  0.05]
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return probabilities, targets


def test_calibration_lifts_the_weakest_class() -> None:
    probabilities, targets = _skewed_probabilities()
    biases = optimize_class_biases(probabilities, targets, num_classes=3)

    def min_recall(probs: np.ndarray) -> float:
        predictions = probs.argmax(axis=1)
        recalls = [
            (predictions[targets == c] == c).mean() for c in range(3)
        ]
        return min(recalls)

    calibrated = apply_class_biases(probabilities, biases)
    assert min_recall(calibrated) > min_recall(probabilities)
    # the weak class must end with recall above the uncalibrated floor
    assert min_recall(calibrated) >= 0.99


def test_calibration_never_lowers_the_floor() -> None:
    probabilities, targets = _skewed_probabilities(seed=11)
    biases = optimize_class_biases(probabilities, targets, num_classes=3)
    calibrated = apply_class_biases(probabilities, biases)
    predictions = calibrated.argmax(axis=1)
    recalls = [(predictions[targets == c] == c).mean() for c in range(3)]
    # floor strictly improves or stays (never degrades)
    uncalibrated_predictions = probabilities.argmax(axis=1)
    uncalibrated_recalls = [
        (uncalibrated_predictions[targets == c] == c).mean() for c in range(3)
    ]
    assert min(recalls) >= min(uncalibrated_recalls)


def test_zero_biases_leave_probabilities_unchanged() -> None:
    probabilities, _ = _skewed_probabilities(rows=50)
    unbiased = apply_class_biases(probabilities, np.zeros(3))
    expected = probabilities / probabilities.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(unbiased, expected, atol=1e-9)


def test_robust_biases_lift_the_floor_too() -> None:
    """Fold-averaged tuning still promotes the weak class."""
    probabilities, targets = _skewed_probabilities()
    biases = robust_class_biases(probabilities, targets, num_classes=3, folds=4)
    calibrated = apply_class_biases(probabilities, biases)
    predictions = calibrated.argmax(axis=1)
    recalls = [(predictions[targets == c] == c).mean() for c in range(3)]
    uncalibrated_predictions = probabilities.argmax(axis=1)
    uncalibrated_recalls = [
        (uncalibrated_predictions[targets == c] == c).mean() for c in range(3)
    ]
    assert min(recalls) >= min(uncalibrated_recalls)
    assert min(recalls) >= 0.99


def test_biased_output_stays_normalised() -> None:
    probabilities, _ = _skewed_probabilities(rows=50)
    biased = apply_class_biases(probabilities, np.array([0.3, -0.2, 0.1]))
    np.testing.assert_allclose(biased.sum(axis=1), 1.0, atol=1e-9)
