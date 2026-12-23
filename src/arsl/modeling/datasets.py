"""Torch datasets and loaders over the unified landmark parquet.

The dataset applies feature building (:mod:`arsl.data.features`) on the fly,
plus training-only augmentation. This keeps raw landmarks on disk as the
single source of truth and makes every split reproducible from the config.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyarrow as pa
from torch.utils.data import DataLoader, Dataset

from arsl.config import AugmentationConfig, SplitConfig
from arsl.constants import (
    HAND_SCALE_ANCHOR_INDEX,
    LANDMARK_COORDINATES,
    NUM_HAND_LANDMARKS,
    UNIFIED_LANDMARKS_PATH,
    WRIST_INDEX,
)
from arsl.data.features import (
    FEATURE_VECTOR_SIZE,
    LandmarkAugmenter,
    build_feature_vector_from_row,
)
from arsl.exceptions import DataError

#: 21 landmarks x 3 coordinates of a single hand.
_HAND_BLOCK = NUM_HAND_LANDMARKS * LANDMARK_COORDINATES
_LEFT_HAND_LABEL = "Left"


class LandmarkDataset(Dataset):
    """In-memory dataset of feature vectors built from landmark rows.

    Args:
        table: Unified Arrow table (see :func:`arsl.data.unify.load_unified_dataset`).
        indices: Row indices belonging to this split.
        augmenter: Optional callable applied to the feature vector
            (training split only).
    """

    def __init__(
        self, features: np.ndarray, labels: np.ndarray, augmenter: Callable | None
    ) -> None:
        self._features = features
        self._labels = labels
        self._augmenter = augmenter

    def __len__(self) -> int:
        return len(self._labels)

    def __getitem__(self, index: int) -> tuple[np.ndarray, int]:
        features = self._features[index]
        if self._augmenter is not None:
            features = self._augmenter(features)
        return features.astype(np.float32), int(self._labels[index])


def _landmark_matrix(table: pa.Table) -> np.ndarray:
    """All landmark rows as one ``(N, 126)`` float32 matrix."""
    column = table.column("landmarks").combine_chunks()
    if isinstance(column, pa.ChunkedArray):
        column = column.chunk(0)
    if column.null_count:
        raise DataError("landmarks column contains null values")
    return np.asarray(column.flatten()).reshape(-1, 2 * _HAND_BLOCK)


def _normalize_blocks(hands: np.ndarray) -> np.ndarray:
    """Wrist-centre and scale-normalise ``(N, 21, 3)`` hands in place-safe form."""
    centered = hands - hands[:, WRIST_INDEX : WRIST_INDEX + 1, :]
    span = np.linalg.norm(centered[:, HAND_SCALE_ANCHOR_INDEX], axis=1)
    if np.any(span < 1e-9):
        raise DataError("degenerate hand: wrist and scale anchor coincide")
    return centered / span[:, None, None]


def build_feature_matrix(table: pa.Table) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised feature building for the whole table.

    Equivalent to applying :func:`arsl.data.features.build_feature_vector_from_row`
    to every row (see ``tests/test_feature_matrix.py``), but expressed as a
    handful of array operations over the full table.

    Returns:
        ``(features, labels)`` with shapes ``(N, 128)`` float32 and ``(N,)`` int64.
    """
    landmarks = _landmark_matrix(table)
    count = landmarks.shape[0]
    handedness = table.column("handedness").to_pylist()

    features = np.zeros((count, FEATURE_VECTOR_SIZE), dtype=np.float32)

    primary = _normalize_blocks(landmarks[:, :_HAND_BLOCK].reshape(-1, NUM_HAND_LANDMARKS, 3))
    primary_left = np.fromiter(
        (bool(labels) and labels[0] == _LEFT_HAND_LABEL for labels in handedness),
        dtype=bool,
        count=count,
    )
    primary[primary_left, :, 0] *= -1.0
    features[:, :_HAND_BLOCK] = primary.reshape(-1, _HAND_BLOCK)
    features[:, 2 * _HAND_BLOCK] = 1.0

    has_secondary = np.abs(landmarks[:, _HAND_BLOCK:]).sum(axis=1) > 0
    if np.any(has_secondary):
        secondary = _normalize_blocks(
            landmarks[has_secondary, _HAND_BLOCK:].reshape(-1, NUM_HAND_LANDMARKS, 3)
        )
        secondary_left = np.fromiter(
            (
                len(labels) > 1 and labels[1] == _LEFT_HAND_LABEL
                for labels, keep in zip(handedness, has_secondary, strict=True) if keep
            ),
            dtype=bool,
            count=int(has_secondary.sum()),
        )
        secondary[secondary_left, :, 0] *= -1.0
        features[has_secondary, _HAND_BLOCK : 2 * _HAND_BLOCK] = secondary.reshape(
            -1, _HAND_BLOCK
        )
        features[has_secondary, 2 * _HAND_BLOCK + 1] = 1.0

    labels = table.column("class_id").to_numpy().astype(np.int64, copy=False)
    return features, labels


def build_matrices(table: pa.Table, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert unified-table rows into (features, labels) matrices."""
    features, labels = build_feature_matrix(table)
    return features[indices], labels[indices]


def stratified_split_indices(
    labels: np.ndarray, split_config: SplitConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split row indices into train/val/test, stratified by class.

    Sizes per class are rounded deterministically so the three splits
    partition the data exactly while keeping class balance.
    """
    rng = np.random.default_rng(split_config.seed)
    train_idx, val_idx, test_idx = [], [], []
    for class_id in np.unique(labels):
        rows = np.flatnonzero(labels == class_id)
        rng.shuffle(rows)
        n_rows = len(rows)
        n_val = int(n_rows * split_config.val_ratio + 0.5)
        n_test = int(n_rows * split_config.test_ratio + 0.5)
        n_train = n_rows - n_val - n_test
        train_idx.append(rows[:n_train])
        val_idx.append(rows[n_train : n_train + n_val])
        test_idx.append(rows[n_train + n_val :])
    return (
        np.concatenate(train_idx),
        np.concatenate(val_idx),
        np.concatenate(test_idx),
    )


_SPLIT_COLUMN = "split"
_SPLIT_VALUES = ("train", "val", "test")


def assign_split_column(table: pa.Table, split_config: SplitConfig) -> pa.Table:
    """Persist the stratified split as a ``split`` column on the table.

    Later cleaning passes can drop rows while keeping every survivor's split
    membership unchanged, which prevents train/test leakage without
    re-splitting (and therefore without retraining).
    """
    labels = table.column("class_id").to_numpy()
    train_rows, val_rows, test_rows = stratified_split_indices(labels, split_config)
    splits = np.empty(len(labels), dtype=object)
    splits[train_rows] = "train"
    splits[val_rows] = "val"
    splits[test_rows] = "test"
    return table.append_column(
        _SPLIT_COLUMN, pa.array(list(splits), type=pa.string())
    )


def split_indices_of(
    table: pa.Table, split_config: SplitConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row indices per split, honouring a stored ``split`` column.

    Falls back to recomputing the stratified split when the column is
    absent (fresh tables, unit tests).
    """
    if _SPLIT_COLUMN in table.column_names:
        values = np.asarray(table.column(_SPLIT_COLUMN).to_pylist())
        return (
            np.flatnonzero(values == "train"),
            np.flatnonzero(values == "val"),
            np.flatnonzero(values == "test"),
        )
    return stratified_split_indices(table.column("class_id").to_numpy(), split_config)


def build_split_matrices(
    table: pa.Table, split_config: SplitConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Feature matrices for all three splits in one pass.

    Returns:
        ``(train_x, train_y, val_x, val_y, test_x, test_y)``
    """
    features, labels = build_feature_matrix(table)
    train_rows, val_rows, test_rows = stratified_split_indices(labels, split_config)
    return (
        features[train_rows],
        labels[train_rows],
        features[val_rows],
        labels[val_rows],
        features[test_rows],
        labels[test_rows],
    )


def create_dataloaders(
    table,
    split_config: SplitConfig,
    augmentation_config: AugmentationConfig,
    batch_size: int,
    num_workers: int = 0,
    dataset_path: Path = UNIFIED_LANDMARKS_PATH,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build the three dataloaders from the unified landmark table.

    Returns:
        ``(train_loader, val_loader, test_loader)``
    """
    del dataset_path  # table is already loaded; path kept for API symmetry
    labels = table.column("class_id").to_numpy()
    train_rows, val_rows, test_rows = split_indices_of(table, split_config)

    train_x, train_y = build_matrices(table, train_rows)
    val_x, val_y = build_matrices(table, val_rows)
    test_x, test_y = build_matrices(table, test_rows)

    augmenter = LandmarkAugmenter(augmentation_config) if augmentation_config.enabled else None
    train_ds = LandmarkDataset(train_x, train_y, augmenter)
    val_ds = LandmarkDataset(val_x, val_y, None)
    test_ds = LandmarkDataset(test_x, test_y, None)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader


__all__ = [
    "LandmarkDataset",
    "assign_split_column",
    "build_feature_matrix",
    "build_feature_vector_from_row",
    "build_matrices",
    "build_split_matrices",
    "create_dataloaders",
    "split_indices_of",
    "stratified_split_indices",
]
