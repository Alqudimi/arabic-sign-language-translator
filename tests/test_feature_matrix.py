"""Tests for the vectorised feature matrix (equivalence + invariants)."""

from __future__ import annotations

import numpy as np

from arsl.modeling.datasets import build_feature_matrix, build_matrices
from tests.conftest import make_landmark_table


def _sample_table(rows: int = 64, seed: int = 7) -> object:
    rng = np.random.default_rng(seed)
    landmarks = rng.normal(size=(rows, 126)).astype(np.float32)
    landmarks[:, 63:] = 0.0  # single-hand rows by default
    return make_landmark_table(landmarks)


def test_feature_matrix_matches_row_loop() -> None:
    """The vectorised path must reproduce the per-row reference exactly."""
    table = _sample_table()
    features, labels = build_feature_matrix(table)

    from arsl.data.features import build_feature_vector_from_row

    handedness = table.column("handedness").to_pylist()
    landmark_rows = [
        np.asarray(row, dtype=np.float64)
        for row in table.column("landmarks").to_pylist()
    ]
    reference = np.stack(
        [
            build_feature_vector_from_row(row, handedness[i])
            for i, row in enumerate(landmark_rows)
        ]
    )
    assert features.shape == reference.shape
    np.testing.assert_allclose(features, reference.astype(np.float32), atol=1e-6)
    assert labels.tolist() == table.column("class_id").to_pylist()


def test_feature_matrix_handles_secondary_hands() -> None:
    """Rows with two detected hands keep their secondary block and flag."""
    rng = np.random.default_rng(11)
    landmarks = rng.normal(size=(16, 126)).astype(np.float32)
    table = make_landmark_table(
        landmarks,
        handedness=[["Right", "Left"]] * 16,
    )
    features, _ = build_feature_matrix(table)
    assert features[:, 63:126].any()
    assert (features[:, 127] == 1.0).all()
    assert (features[:, 126] == 1.0).all()


def test_feature_matrix_mirrors_left_hands() -> None:
    """A left hand mirrors onto the same canonical shape as its mirror image."""
    from arsl.data.features import normalize_hand

    left = np.random.default_rng(3).normal(size=(21, 3)) * 0.1
    left[0] = (0.4, 0.5, 0.0)
    left[9] = (0.5, 0.42, 0.05)
    right = left.copy()
    right[:, 0] = 1.0 - right[:, 0]  # mirrored pose

    landmarks = np.zeros((2, 126), dtype=np.float32)
    landmarks[0, :63] = left.reshape(-1)
    landmarks[1, :63] = right.reshape(-1)
    table = make_landmark_table(landmarks, handedness=[["Left"], ["Right"]])
    features, _ = build_feature_matrix(table)

    expected = normalize_hand(left)
    expected[:, 0] = -expected[:, 0]
    np.testing.assert_allclose(features[0, :63], expected.reshape(-1), atol=1e-6)
    np.testing.assert_allclose(features[0, :63], features[1, :63], atol=1e-6)


def test_build_matrices_slices_rows() -> None:
    table = _sample_table()
    indices = np.array([0, 5, 9])
    features, labels = build_matrices(table, indices)
    assert features.shape == (3, 128)
    assert labels.tolist() == [table.column("class_id").to_pylist()[i] for i in indices]
