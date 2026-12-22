"""Shared test fixtures: unified-table builders for landmark-level tests."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest

from arsl.data.unify import unified_schema


def hand_like(seed: int, scale: float = 0.1) -> np.ndarray:
    """A random but valid (21, 3) hand: wrist and scale anchor are distinct."""
    rng = np.random.default_rng(seed)
    hand = rng.normal(size=(21, 3)) * scale
    hand[0] = (0.40, 0.50, 0.00)
    hand[9] = (0.50, 0.42, 0.05)
    return hand


def make_landmark_table(
    landmarks: np.ndarray,
    class_ids: list[int] | None = None,
    sources: list[str] | None = None,
    handedness: list[list[str]] | None = None,
) -> pa.Table:
    """Wrap a ``(N, 126)`` landmark matrix in the unified schema."""
    rows = landmarks.shape[0]
    class_ids = class_ids if class_ids is not None else [i % 32 for i in range(rows)]
    sources = sources if sources is not None else ["arasl"] * rows
    handedness = handedness if handedness is not None else [["Right"]] * rows
    schema = unified_schema()
    payload = {
        "image_id": pa.array([f"img-{i}" for i in range(rows)], type=schema["image_id"]),
        "source": pa.array(sources, type=schema["source"]),
        "label": pa.array([f"label-{c}" for c in class_ids], type=schema["label"]),
        "width": pa.array([64] * rows, type=schema["width"]),
        "height": pa.array([64] * rows, type=schema["height"]),
        "ok": pa.array([True] * rows, type=schema["ok"]),
        "strategy": pa.array(["raw"] * rows, type=schema["strategy"]),
        "n_hands": pa.array([1] * rows, type=schema["n_hands"]),
        "landmarks": pa.array(landmarks.tolist(), type=schema["landmarks"]),
        "scores": pa.array([[0.9, 0.0]] * rows, type=schema["scores"]),
        "handedness": pa.array(handedness, type=schema["handedness"]),
        "class_id": pa.array(class_ids, type=schema["class_id"]),
        "label_ar": pa.array(["أ"] * rows, type=schema["label_ar"]),
        "label_en": pa.array(["A"] * rows, type=schema["label_en"]),
    }
    return pa.table(payload)


@pytest.fixture
def small_landmark_table() -> pa.Table:
    """64 single-hand rows with a fixed random layout."""
    rng = np.random.default_rng(7)
    landmarks = rng.normal(size=(64, 126)).astype(np.float32)
    landmarks[:, 63:] = 0.0
    return make_landmark_table(landmarks)
