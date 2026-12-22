"""Tests for the extraction cascade and landmark-row plumbing."""

from __future__ import annotations

import numpy as np
import pytest

from arsl.config import ExtractionConfig
from arsl.data.landmarks import (
    LANDMARKS_PER_ROW,
    CascadeStep,
    LandmarkRow,
    _cascade_from_serialised,
    _downscale_if_needed,
    _serialise_cascade,
    _valid_landmarks,
    build_cascade,
)


def _hand_like(scale: float = 0.1) -> np.ndarray:
    rng = np.random.default_rng(7)
    hand = rng.normal(size=(21, 3)) * scale
    hand[0] = (0.4, 0.5, 0.0)
    hand[9] = (0.5, 0.42, 0.05)
    return hand


def test_cascade_starts_with_raw_and_orders_by_cost():
    cascade = build_cascade(ExtractionConfig())
    names = [step.name for step in cascade]
    assert names[0] == "raw"
    assert "pad1" in names
    assert "pad1-bilateral" in names
    assert "pad15-bilateral" in names
    # upscale steps come from retry_scale_factors, cheapest last
    assert names[-1] == "pad1-up3-bilateral"


def test_cascade_steps_change_image_size_or_not():
    cascade = {step.name: step for step in build_cascade(ExtractionConfig())}
    image = np.full((16, 16, 3), 128, dtype=np.uint8)
    assert cascade["raw"].preprocess(image).shape == (16, 16, 3)
    assert cascade["pad1"].preprocess(image).shape == (18, 18, 3)
    assert cascade["pad1-up2-bilateral"].preprocess(image).shape == (36, 36, 3)


def test_cascade_serialisation_round_trip():
    cascade = build_cascade(ExtractionConfig())
    restored = _cascade_from_serialised(_serialise_cascade(cascade))
    assert [step.name for step in restored] == [step.name for step in cascade]
    assert [step.upscale_only for step in restored] == [
        step.upscale_only for step in cascade
    ]


def test_upscale_steps_flagged_as_upscale_only():
    for step in build_cascade(ExtractionConfig()):
        if "-up" in step.name:
            assert step.upscale_only


def test_valid_landmarks_rejects_degenerate_hands():
    good = _hand_like()
    assert _valid_landmarks(good)
    collapsed = np.zeros((21, 3))
    assert not _valid_landmarks(collapsed)


def test_downscale_respects_long_side_cap():
    image = np.zeros((2000, 1000, 3), dtype=np.uint8)
    resized = _downscale_if_needed(image, 1024)
    assert max(resized.shape[:2]) <= 1024
    assert resized.shape[1] == 512


def test_landmark_row_serialises_landmarks_and_handedness():
    row = LandmarkRow(
        image_id="x/1.jpg",
        source="x",
        label="ain",
        width=64,
        height=64,
        ok=True,
        strategy="raw",
        n_hands=1,
        landmarks=np.zeros(LANDMARKS_PER_ROW, dtype=np.float32),
        scores=np.zeros(2, dtype=np.float32),
        handedness=("Right",),
    )
    payload = row.to_dict()
    assert payload["landmarks"] == [0.0] * LANDMARKS_PER_ROW
    assert payload["handedness"] == ["Right"]
    assert payload["ok"] is True


def test_cascade_step_dataclass_is_frozen():
    step = CascadeStep("raw", lambda image: image)
    with pytest.raises(AttributeError):
        step.name = "other"  # type: ignore[misc]
