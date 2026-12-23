"""Weighted-union experiment: per-generation member weights tuned on validation.

The v4 members are individually stronger (99.2% val) than the v2 members
(98.3%); a weighted soft vote may beat the flat average. Weights are grid-
searched on the validation split only and reported on the frozen test split.
"""

from __future__ import annotations

import numpy as np
import pyarrow.parquet as pq

from arsl.config import CampaignConfig, TTAConfig
from arsl.constants import ENSEMBLE_MEMBER_DIRNAME
from arsl.modeling.campaign import _load_members, ensemble_probability_matrix
from arsl.modeling.datasets import build_feature_matrix, split_indices_of

TABLE = "data/processed/verified3_landmarks.parquet"
GENERATIONS = (
    ("ensemble_v2", (101, 202, 303, 404, 505)),
    ("ensemble_v3", (101, 202, 303, 404, 505)),
    ("ensemble_v4", (606, 707, 808, 909)),
)


def main() -> None:
    table = pq.read_table(TABLE)
    features, labels = build_feature_matrix(table)
    _, val_rows, test_rows = split_indices_of(table, CampaignConfig().training.split)
    config = CampaignConfig()

    member_probs: list[np.ndarray] = []
    from pathlib import Path

    for variant, seeds in GENERATIONS:
        for seed in seeds:
            directory = Path(f"models/{variant}/{ENSEMBLE_MEMBER_DIRNAME.format(seed)}")
            members = _load_members([directory])
            val_prob = ensemble_probability_matrix(
                members, features[val_rows], TTAConfig(enabled=False)
            )
            test_prob = ensemble_probability_matrix(
                members, features[test_rows], TTAConfig(enabled=False)
            )
            member_probs.append((val_prob, test_prob))
    print(f"loaded {len(member_probs)} member probability pairs")

    val_y = labels[val_rows]
    test_y = labels[test_rows]

    def weighted_probs(index: int, weights: list[float]) -> np.ndarray:
        stack = np.stack([pair[index] for pair in member_probs])
        return np.tensordot(weights, stack, axes=(0, 0))

    sizes = (len(GENERATIONS[0][1]), len(GENERATIONS[1][1]), len(GENERATIONS[2][1]))
    best: tuple[float, tuple[float, float, float]] = (0.0, (1.0, 1.0, 1.0))
    for w2 in (0.0, 0.5, 1.0, 1.5):
        for w3 in (0.5, 1.0, 1.5):
            for w4 in (1.0, 1.5, 2.0, 2.5):
                weights = [w2] * sizes[0] + [w3] * sizes[1] + [w4] * sizes[2]
                accuracy = float(
                    (weighted_probs(0, weights).argmax(axis=1) == val_y).mean()
                )
                if accuracy > best[0]:
                    best = (accuracy, (w2, w3, w4))
    print(f"best val weights (v2, v3, v4): {best[1]} -> val acc {best[0]:.4f}")

    weights = [best[1][0]] * sizes[0] + [best[1][1]] * sizes[1] + [best[1][2]] * sizes[2]
    flat = weighted_probs(1, [1.0] * len(member_probs))
    tuned = weighted_probs(1, weights)
    for name, probs, y in (
        ("flat union", flat, test_y),
        ("weighted union", tuned, test_y),
    ):
        predictions = probs.argmax(axis=1)
        recalls = [(predictions[y == c] == c).mean() for c in range(32)]
        print(
            f"{name}: test acc {(predictions == y).mean():.4f} | "
            f"min recall {min(recalls):.4f} | "
            f"below99 {[c for c, r in enumerate(recalls) if r < 0.99]}"
        )


if __name__ == "__main__":
    main()
