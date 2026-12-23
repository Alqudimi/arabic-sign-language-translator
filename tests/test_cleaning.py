"""Tests for label-noise cleaning: detectors, report and planted-noise recall."""

from __future__ import annotations

import numpy as np
from arsl.data.cleaning import (
    build_cleaned_dataset,
    find_label_issues,
    find_shape_conflicts,
)

from arsl.config import CleaningConfig
from arsl.modeling.datasets import build_feature_matrix
from tests.conftest import make_landmark_table


def _clusters_table(rows_per_class: int = 60, noise_rows: int = 10, seed: int = 5):
    """Three well-separated shape clusters plus planted wrong-label rows.

    Classes differ in *shape* (a landmark displaced per class), not by
    translation or scale - both of which cancel in normalisation.
    """
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(3, 21, 3)) * 0.02
    centers[:, 0] = (0.4, 0.5, 0.0)
    centers[:, 9] = (0.5, 0.42, 0.05)
    for class_id, center in enumerate(centers):
        center[8, 1] += 0.30 * class_id
        center[12, 2] += 0.20 * class_id

    hands: list[np.ndarray] = []
    labels: list[int] = []
    planted: list[int] = []
    row = 0
    for class_id, center in enumerate(centers):
        for _ in range(rows_per_class):
            hands.append(center + rng.normal(size=(21, 3)) * 0.0004)
            labels.append(class_id)
            row += 1
    # planted noise: copies of class-0 shapes carrying the class-2 label
    for _ in range(noise_rows):
        hands.append(centers[0] + rng.normal(size=(21, 3)) * 0.0004)
        labels.append(2)
        planted.append(row)
        row += 1

    landmarks = np.zeros((len(hands), 126), dtype=np.float32)
    for i, hand in enumerate(hands):
        landmarks[i, :63] = hand.reshape(-1)
    table = make_landmark_table(
        landmarks,
        class_ids=labels,
        sources=[["arasl", "aslad"][i % 2] for i in range(len(labels))],
    )
    return table, np.array(planted)


def test_shape_conflicts_flag_minority_duplicates() -> None:
    table, planted = _clusters_table(noise_rows=10)
    features, labels = build_feature_matrix(table)
    conflicts = find_shape_conflicts(
        features, labels, CleaningConfig(duplicate_radius=0.05)
    )
    flagged = set(conflicts.tolist())
    # only planted rows may be flagged, and the strong majority of them is
    assert flagged.issubset(set(planted.tolist()))
    assert len(flagged) >= int(0.8 * len(planted))


def test_shape_conflicts_keep_majority_side() -> None:
    """Rows whose duplicates mostly agree with them are kept."""
    table, planted = _clusters_table(noise_rows=2)
    features, labels = build_feature_matrix(table)
    conflicts = find_shape_conflicts(
        features, labels, CleaningConfig(duplicate_radius=0.05)
    )
    flagged = set(conflicts.tolist())
    assert flagged == set(planted.tolist())
    # every majority-side row of the conflict stays
    class0_rows = set(np.flatnonzero(labels == 0).tolist())
    assert class0_rows.isdisjoint(flagged)


def test_label_issues_find_planted_noise() -> None:
    """Confident learning over clean separation must recover planted rows."""
    table, planted = _clusters_table(noise_rows=25)
    _, labels = build_feature_matrix(table)
    # near-perfect out-of-sample probabilities for the planted rows
    pred_probs = np.full((len(labels), 3), 0.02, dtype=np.float32)
    for i, label in enumerate(labels):
        pred_probs[i, label] = 0.96
    for i in planted:
        pred_probs[i] = 0.01
        pred_probs[i, 0] = 0.98
    issues = find_label_issues(labels, pred_probs)
    assert set(issues.tolist()) == set(planted.tolist())


def test_build_cleaned_dataset_removes_planted_noise(tmp_path) -> None:
    table, planted = _clusters_table(rows_per_class=50, noise_rows=12)
    output_path = tmp_path / "cleaned.parquet"
    report = build_cleaned_dataset(
        table=table,
        config=CleaningConfig(
            n_folds=3, n_estimators=60, max_depth=5, learning_rate=0.3,
            duplicate_radius=0.05, report_example_rows=5,
        ),
        output_path=output_path,
        report_path=tmp_path / "report.json",
    )
    cleaned_ids = _parquet_ids(output_path)
    kept_planted = sum(
        1 for row in planted
        if table.column("image_id")[row].as_py() in cleaned_ids
    )
    # the strong majority of planted rows must be gone
    assert kept_planted <= len(planted) // 4
    assert report.kept_rows == len(cleaned_ids)
    assert report.total_rows == 162
    assert report.examples  # audit trail carries examples


def _parquet_ids(path) -> set[str]:
    import pyarrow.parquet as pq

    return set(pq.read_table(path).column("image_id").to_pylist())
