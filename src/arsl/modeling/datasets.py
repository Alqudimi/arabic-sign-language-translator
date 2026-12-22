"""Torch datasets and loaders over the unified landmark parquet.

The dataset applies feature building (:mod:`arsl.data.features`) on the fly,
plus training-only augmentation. This keeps raw landmarks on disk as the
single source of truth and makes every split reproducible from the config.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader, Dataset

from arsl.config import AugmentationConfig, SplitConfig
from arsl.constants import UNIFIED_LANDMARKS_PATH
from arsl.data.features import LandmarkAugmenter, build_feature_vector_from_row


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


def build_matrices(table, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert unified-table rows into (features, labels) matrices."""
    landmarks = table.column("landmarks").to_numpy()
    handedness = table.column("handedness").to_pylist()
    labels = table.column("class_id").to_numpy()
    features = np.stack(
        [
            build_feature_vector_from_row(np.asarray(landmarks[i]), handedness[i])
            for i in indices
        ]
    )
    return features.astype(np.float32), labels[indices].astype(np.int64)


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
    train_rows, val_rows, test_rows = stratified_split_indices(labels, split_config)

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
