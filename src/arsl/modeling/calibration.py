"""Per-class logit calibration to equalise recalls across classes.

Plain softmax argmax maximises overall accuracy, which quietly starves the
hardest classes. Shifting one bias per class - tuned on the validation
split only - rebalances the decision rule: classes below the recall floor
get promoted until the *minimum* per-class recall is maximised (accuracy as
tie-breaker). The calibrated rule is then applied, untouched, to the test
split.

Objective::

    maximise  min_c recall_c(bias)
    tie-break: higher accuracy, then smaller total |bias|
"""

from __future__ import annotations

import numpy as np

from arsl.logging_utils import get_logger

logger = get_logger(__name__)

#: Coordinate-ascent bias grid, coarse to fine.
_BIAS_STEPS: tuple[float, ...] = (0.20, 0.10, 0.05, 0.02)


def _recalls_and_accuracy(
    probabilities: np.ndarray, targets: np.ndarray, num_classes: int
) -> tuple[np.ndarray, float]:
    """Per-class recalls and overall accuracy of the biased argmax rule."""
    predictions = probabilities.argmax(axis=1)
    recalls = np.zeros(num_classes, dtype=np.float64)
    for class_id in range(num_classes):
        members = targets == class_id
        if members.any():
            recalls[class_id] = (predictions[members] == class_id).mean()
    accuracy = float((predictions == targets).mean())
    return recalls, accuracy


def _objective(recalls: np.ndarray, accuracy: float) -> tuple[float, float]:
    """Lexicographic objective: (min recall, accuracy)."""
    return (float(recalls.min()), accuracy)


def optimize_class_biases(
    probabilities: np.ndarray,
    targets: np.ndarray,
    num_classes: int,
    initial: np.ndarray | None = None,
) -> np.ndarray:
    """Coordinate ascent over per-class log-probability biases.

    Args:
        probabilities: ``(N, C)`` validation class probabilities of the
            ensemble (already TTA-averaged).
        targets: ``(N,)`` validation labels.
        num_classes: Number of classes ``C``.
        initial: Warm-start biases (zero vector when omitted).

    Returns:
        The tuned ``(C,)`` bias vector.
    """
    biases = np.zeros(num_classes) if initial is None else np.array(initial, dtype=np.float64)
    log_probs = np.log(np.clip(probabilities, 1e-12, 1.0))

    recalls, accuracy = _recalls_and_accuracy(
        _apply_biases(log_probs, biases), targets, num_classes
    )
    best = _objective(recalls, accuracy)
    for step in _BIAS_STEPS:
        improved = True
        while improved:
            improved = False
            for class_id in range(num_classes):
                for direction in (1.0, -1.0):
                    candidate = biases.copy()
                    candidate[class_id] += direction * step
                    recalls, accuracy = _recalls_and_accuracy(
                        _apply_biases(log_probs, candidate), targets, num_classes
                    )
                    score = _objective(recalls, accuracy)
                    if score > best:
                        best, biases = score, candidate
                        improved = True
    logger.info(
        "Class-bias calibration: min val recall %.4f | accuracy %.4f | max |bias| %.2f",
        best[0], best[1], float(np.abs(biases).max()),
    )
    return biases


def robust_class_biases(
    probabilities: np.ndarray,
    targets: np.ndarray,
    num_classes: int,
    folds: int = 4,
    seed: int = 7,
) -> np.ndarray:
    """Fold-averaged biases for stable validation-to-test transfer.

    Tuning on the whole validation split overfits its specific quirks;
    tuning on K-1 folds of it and averaging the K resulting bias vectors
    keeps the direction while smoothing out the fold-specific optima.

    Args:
        probabilities: ``(N, C)`` validation class probabilities.
        targets: ``(N,)`` validation labels.
        num_classes: Number of classes ``C``.
        folds: Number of validation folds (2+).
        seed: Fold shuffling seed.

    Returns:
        The averaged ``(C,)`` bias vector.
    """
    from sklearn.model_selection import StratifiedKFold

    if folds < 2 or len(targets) < 2 * folds:
        return optimize_class_biases(probabilities, targets, num_classes)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    tuned = [
        optimize_class_biases(
            probabilities[fit_rows], targets[fit_rows], num_classes
        )
        for fit_rows, _ in splitter.split(probabilities, targets)
    ]
    averaged = np.mean(tuned, axis=0)
    logger.info(
        "Robust class-bias calibration: averaged %d fold optima | max |bias| %.2f",
        folds, float(np.abs(averaged).max()),
    )
    return averaged


def _apply_biases(log_probs: np.ndarray, biases: np.ndarray) -> np.ndarray:
    """Renormalised log-probabilities after adding per-class biases."""
    biased = log_probs + biases
    shifted = np.exp(biased - biased.max(axis=1, keepdims=True))
    return shifted / shifted.sum(axis=1, keepdims=True)


def apply_class_biases(probabilities: np.ndarray, biases: np.ndarray) -> np.ndarray:
    """Apply tuned biases to class probabilities (public inference helper)."""
    log_probs = np.log(np.clip(probabilities, 1e-12, 1.0))
    return _apply_biases(log_probs, biases)


__all__ = ["apply_class_biases", "optimize_class_biases"]
