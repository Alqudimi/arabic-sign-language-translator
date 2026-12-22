"""Tests for feature normalisation, mirroring and augmentation."""

from __future__ import annotations

import numpy as np

from arsl.config import AugmentationConfig
from arsl.constants import NUM_HAND_LANDMARKS
from arsl.data.features import (
    FEATURE_VECTOR_SIZE,
    LandmarkAugmenter,
    build_feature_vector,
    mirror_hand,
    normalize_hand,
)


def _synthetic_hand(seed: int = 0) -> np.ndarray:
    """A deterministic, plausible hand: wrist at origin, spread fingers."""
    rng = np.random.default_rng(seed)
    hand = rng.normal(size=(NUM_HAND_LANDMARKS, 3)) * 0.1
    hand[0] = (0.4, 0.5, 0.0)  # wrist
    hand[9] = (0.5, 0.42, 0.05)  # middle-finger MCP at distance ~0.14
    return hand


def test_normalization_is_translation_invariant():
    hand = _synthetic_hand()
    shifted = hand + np.array([3.0, -2.0, 5.0])
    np.testing.assert_allclose(normalize_hand(hand), normalize_hand(shifted), atol=1e-12)


def test_normalization_is_scale_invariant():
    hand = _synthetic_hand()
    np.testing.assert_allclose(
        normalize_hand(hand), normalize_hand(hand * 7.5), atol=1e-12
    )


def test_normalization_preserves_shape():
    hand = _synthetic_hand()
    normalized = normalize_hand(hand)
    assert normalized.shape == hand.shape
    # wrist sits at the origin after normalisation
    np.testing.assert_allclose(normalized[0], np.zeros(3), atol=1e-12)
    # anchor keeps unit length
    np.testing.assert_allclose(np.linalg.norm(normalized[9]), 1.0, atol=1e-9)


def test_mirror_hand_flips_x_only():
    hand = _synthetic_hand()
    mirrored = mirror_hand(hand)
    np.testing.assert_allclose(mirrored[:, 0], -hand[:, 0])
    np.testing.assert_allclose(mirrored[:, 1:], hand[:, 1:])


def test_feature_vector_layout():
    hand = _synthetic_hand()
    features = build_feature_vector(primary=hand)
    assert features.shape == (FEATURE_VECTOR_SIZE,)
    assert features[0] == 0.0  # wrist at origin
    assert features[-2] == 1.0  # primary presence flag
    assert features[-1] == 0.0  # secondary absent


def test_feature_vector_zero_when_no_hands():
    features = build_feature_vector(primary=None)
    assert not features.any()


def test_feature_vector_mirrors_left_hands():
    hand = _synthetic_hand()
    right = build_feature_vector(primary=hand, primary_is_left=False)
    left = build_feature_vector(primary=hand, primary_is_left=True)
    # Only the x axis flips; y and z stay identical, and so do the flags.
    np.testing.assert_allclose(right[0:63:3], -left[0:63:3], atol=1e-12)
    np.testing.assert_allclose(right[1:63:3], left[1:63:3], atol=1e-12)
    np.testing.assert_allclose(right[2:63:3], left[2:63:3], atol=1e-12)
    np.testing.assert_allclose(right[63:], left[63:], atol=1e-12)


def test_augmentation_preserves_shape_and_presence_flags():
    augmenter = LandmarkAugmenter(AugmentationConfig(enabled=True, probability=1.0))
    features = build_feature_vector(primary=_synthetic_hand())
    augmented = augmenter(features)
    assert augmented.shape == features.shape
    assert augmented[-2] == 1.0  # presence flags untouched
    np.testing.assert_allclose(augmented[63:126], features[63:126])  # secondary block untouched


def test_augmentation_disabled_is_identity():
    augmenter = LandmarkAugmenter(AugmentationConfig(enabled=False))
    features = build_feature_vector(primary=_synthetic_hand())
    assert np.array_equal(augmenter(features), features)
