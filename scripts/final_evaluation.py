"""Final campaign evaluation: generation-weighted union + robust calibration.

Generation soft-vote weights are coordinate-ascended on the validation
split (lexicographic objective: minimum per-class recall, then accuracy),
then the frozen rule is applied once to the test split. The bundle root is
refreshed from the strongest member and everything is published.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from arsl.config import CampaignConfig, TTAConfig
from arsl.constants import ENSEMBLE_MEMBER_DIRNAME
from arsl.modeling.calibration import apply_class_biases, robust_class_biases
from arsl.modeling.campaign import (
    _load_members,
    ensemble_probability_matrix,
    evaluate_ensemble,
    refresh_bundle_root,
)
from arsl.modeling.datasets import build_feature_matrix, split_indices_of

TABLE = Path("data/processed/verified4_landmarks.parquet")
GENERATIONS = (
    ("ensemble_v2", (101, 202, 303, 404, 505)),
    ("ensemble_v3", (101, 202, 303, 404, 505)),
    ("ensemble_v4", (606, 707, 808, 909)),
    ("ensemble_v5", (1010, 1111)),
)
_WEIGHT_STEPS = (1.0, 0.5, 0.25)


def _member_dirs() -> list[Path]:
    directories = []
    for variant, seeds in GENERATIONS:
        directories += [
            Path(f"models/{variant}/{ENSEMBLE_MEMBER_DIRNAME.format(seed)}")
            for seed in seeds
        ]
    return [path for path in directories if (path / "model.pt").is_file()]


def _recalls_and_accuracy(
    probabilities: np.ndarray, targets: np.ndarray, num_classes: int
) -> tuple[float, float]:
    predictions = probabilities.argmax(axis=1)
    recalls = [
        (predictions[targets == c] == c).mean() for c in range(num_classes)
    ]
    return float(min(recalls)), float((predictions == targets).mean())


def main() -> None:
    table = pq.read_table(TABLE)
    features, labels = build_feature_matrix(table)
    _, val_rows, _ = split_indices_of(table, CampaignConfig().training.split)
    config = CampaignConfig()
    directories = _member_dirs()
    print(f"members: {len(directories)}")

    members = _load_members(directories)
    val_probs = ensemble_probability_matrix(
        members, features[val_rows], TTAConfig(enabled=False)
    )
    val_y = labels[val_rows]
    num_classes = 32

    sizes = [len(seeds) for _, seeds in GENERATIONS]
    weights = np.array([1.0] * sum(sizes), dtype=np.float64)

    def expand(generation_weights: np.ndarray) -> np.ndarray:
        return np.repeat(generation_weights, sizes)

    floor, accuracy = _recalls_and_accuracy(val_probs, val_y, num_classes)
    best = (floor, accuracy)
    print(f"flat val: floor {floor:.4f} acc {accuracy:.4f}")
    for step in _WEIGHT_STEPS:
        improved = True
        while improved:
            improved = False
            for generation in range(len(sizes)):
                for direction in (1.0, -1.0):
                    candidate = weights.copy()
                    candidate[generation] += direction * step
                    if candidate.min() < 0:
                        continue
                    mixed = expand(candidate)
                    mixed = mixed / mixed.sum()
                    weighted = np.tensordot(
                        mixed, np.stack([val_probs]), axes=(0, 0)
                    )[0]
                    floor, accuracy = _recalls_and_accuracy(weighted, val_y, num_classes)
                    if (floor, accuracy) > best:
                        best, weights = (floor, accuracy), candidate
                        improved = True
    print(f"tuned generation weights: {weights.tolist()} | val floor {best[0]:.4f}")

    member_weights = expand(weights).tolist()
    summary = evaluate_ensemble(
        member_dirs=directories,
        table=table,
        training=config.training,
        tta=config.tta,
        member_weights=member_weights,
    )
    print(json.dumps(
        {
            "plain": summary["overall_plain"]["accuracy"],
            "tta": summary["overall_tta"]["accuracy"],
            "calibrated": summary["overall_calibrated"]["accuracy"],
            "min_class_recall": summary["min_class_recall"],
            "classes_below_99_recall": summary["classes_below_99_recall"],
            "member_weights": summary["member_weights"],
        },
        ensure_ascii=False,
        indent=2,
    ))

    promoted = refresh_bundle_root(directories, Path("models/bundle"))
    print("bundle root refreshed from", promoted)


if __name__ == "__main__":
    main()
