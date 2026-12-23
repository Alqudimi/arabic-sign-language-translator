"""Error analysis: confusion pairs and per-source error breakdown of the ensemble."""

from __future__ import annotations

import numpy as np
import pyarrow.parquet as pq

from arsl.config import CampaignConfig, TTAConfig
from arsl.constants import CANONICAL_CLASS_ORDER, ENSEMBLE_DIR, ENSEMBLE_MEMBER_DIRNAME
from arsl.modeling.campaign import _load_members, ensemble_probability_matrix
from arsl.modeling.datasets import build_feature_matrix, stratified_split_indices


def main() -> None:
    table = pq.read_table("data/processed/cleaned_landmarks.parquet")
    features, labels = build_feature_matrix(table)
    sources = np.asarray(table.column("source").to_pylist())
    config = CampaignConfig()

    member_dirs = [ENSEMBLE_DIR / ENSEMBLE_MEMBER_DIRNAME.format(s) for s in config.seeds]
    members = _load_members(member_dirs)
    _, _, test_rows = stratified_split_indices(labels, config.training.split)
    test_x, test_y = features[test_rows], labels[test_rows]
    test_sources = sources[test_rows]

    probs = ensemble_probability_matrix(members, test_x, TTAConfig(enabled=False))
    y_pred = probs.argmax(axis=1)
    errors = y_pred != test_y
    print(f"test rows: {len(test_y)}, errors: {errors.sum()} ({errors.mean():.2%})")

    print("\n== Top confusion pairs (true -> pred) ==")
    pairs: dict[tuple[int, int], int] = {}
    for true_id, pred_id in zip(test_y[errors], y_pred[errors], strict=True):
        pairs[(int(true_id), int(pred_id))] = pairs.get((int(true_id), int(pred_id)), 0) + 1
    for (true_id, pred_id), count in sorted(pairs.items(), key=lambda kv: -kv[1])[:20]:
        print(f"  {CANONICAL_CLASS_ORDER[true_id]:>6} -> "
              f"{CANONICAL_CLASS_ORDER[pred_id]:<6} {count:4d}")

    print("\n== Per-class errors by source ==")
    header = (
        f"{'class':>6} {'errors':>6} {'total':>6} "
        f"{'arasl':>6} {'aslad':>6} {'21l':>5} {'aasl':>5}"
    )
    print(header)
    for class_id in range(len(CANONICAL_CLASS_ORDER)):
        rows = test_y == class_id
        errs = errors & rows
        print(f"{CANONICAL_CLASS_ORDER[class_id]:>6} {int(errs.sum()):>6} {int(rows.sum()):>6} "
              f"{int((test_sources[errs] == 'arasl').sum()):>6} "
              f"{int((test_sources[errs] == 'aslad').sum()):>6} "
              f"{int((test_sources[errs] == 'arsl21l').sum()):>5} "
              f"{int((test_sources[errs] == 'aasl').sum()):>5}")

    print("\n== Error confidence structure ==")
    given = probs[np.arange(len(test_y)), test_y]
    confident = errors & (probs.max(axis=1) > 0.90)
    very_low = errors & (given < 0.05)
    low = errors & (given < 0.20)
    print(f"errors with model confidence > 0.90: {int(confident.sum())}")
    print(f"errors where given-label prob < 0.05: {int(very_low.sum())}")
    print(f"errors where given-label prob < 0.20: {int(low.sum())}")

    print("\n== Given-label prob distribution of errors ==")
    for lo, hi in ((0.0, 0.05), (0.05, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.01)):
        mask = errors & (given >= lo) & (given < hi)
        print(f"  [{lo:.2f}, {hi:.2f}): {int(mask.sum())}")


if __name__ == "__main__":
    main()
