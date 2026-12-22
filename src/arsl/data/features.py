"""Feature engineering: raw MediaPipe landmarks -> model-ready feature vectors.

A raw detection gives up to two hands with 21 landmarks each in image-space
coordinates. The feature pipeline makes those invariant to everything that
does not change the sign itself:

- **translation** - the wrist is moved to the origin,
- **scale** - distances are divided by the wrist->middle-MCP span,
- **handedness** - left hands are mirrored into the canonical right-hand
  frame, so the model sees one consistent geometry,
- **secondary hand** - a second detected hand (usually a bystander) is
  appended with its own presence flag, keeping the vector length fixed.

The resulting 128-float vector is what the classifier consumes.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from arsl.config import AugmentationConfig
from arsl.constants import (
    HAND_SCALE_ANCHOR_INDEX,
    LANDMARK_COORDINATES,
    NUM_HAND_LANDMARKS,
    WRIST_INDEX,
)

#: 2 hands x 21 landmarks x 3 coordinates + 2 presence flags.
_FEATURES_PER_HAND = NUM_HAND_LANDMARKS * LANDMARK_COORDINATES
FEATURE_VECTOR_SIZE = 2 * _FEATURES_PER_HAND + 2

_PRIMARY_OFFSET = 0
_SECONDARY_OFFSET = _FEATURES_PER_HAND
_PRESENCE_OFFSET = 2 * _FEATURES_PER_HAND
_LEFT_HAND_LABEL = "Left"


def normalize_hand(hand: np.ndarray) -> np.ndarray:
    """Translate the wrist to the origin and divide by the hand span.

    The result is invariant to where the hand appears in the image and how
    large it is; only the articulated shape remains.

    Args:
        hand: ``(21, 3)`` landmark matrix.

    Raises:
        ValueError: If the input has the wrong shape or the hand span is zero.
    """
    matrix = np.asarray(hand, dtype=np.float64)
    if matrix.shape != (NUM_HAND_LANDMARKS, LANDMARK_COORDINATES):
        raise ValueError(
            f"hand must have shape ({NUM_HAND_LANDMARKS}, {LANDMARK_COORDINATES}), "
            f"got {matrix.shape}"
        )
    centered = matrix - matrix[WRIST_INDEX]
    span = np.linalg.norm(centered[HAND_SCALE_ANCHOR_INDEX])
    if span < 1e-9:
        raise ValueError("degenerate hand: wrist and scale anchor coincide")
    return centered / span


def mirror_hand(hand: np.ndarray) -> np.ndarray:
    """Mirror a hand across the vertical axis (left <-> right)."""
    mirrored = np.array(hand, dtype=np.float64, copy=True)
    mirrored[:, 0] = -mirrored[:, 0]
    return mirrored


def _canonical_hand(
    hand: np.ndarray | None, is_left: bool
) -> np.ndarray | None:
    """Normalise one hand and mirror it into the canonical right-hand frame."""
    if hand is None:
        return None
    normalized = normalize_hand(hand)
    return mirror_hand(normalized) if is_left else normalized


def _as_handedness_list(handedness: object) -> list[str]:
    """Accept either a list of labels or a single label string."""
    if isinstance(handedness, str):
        return [handedness]
    return list(handedness or [])


def build_feature_vector(
    primary: np.ndarray | None,
    primary_is_left: bool = False,
    secondary: np.ndarray | None = None,
    secondary_is_left: bool = False,
) -> np.ndarray:
    """Assemble the fixed-length feature vector from up to two hands.

    Args:
        primary: ``(21, 3)`` matrix of the strongest hand, or ``None`` when
            no hand was detected.
        primary_is_left: Mirror the primary hand when it is a left hand.
        secondary: Optional second ``(21, 3)`` hand.
        secondary_is_left: Mirror the secondary hand when it is a left hand.

    Returns:
        A ``(128,)`` float64 vector: primary block, secondary block, then
        two presence flags (primary, secondary). All zeros when no hand was
        detected.
    """
    features = np.zeros(FEATURE_VECTOR_SIZE, dtype=np.float64)
    canonical_primary = _canonical_hand(primary, primary_is_left)
    if canonical_primary is None:
        return features
    features[_PRIMARY_OFFSET : _PRIMARY_OFFSET + _FEATURES_PER_HAND] = (
        canonical_primary.reshape(-1)
    )
    features[_PRESENCE_OFFSET] = 1.0
    canonical_secondary = _canonical_hand(secondary, secondary_is_left)
    if canonical_secondary is not None:
        features[_SECONDARY_OFFSET : _SECONDARY_OFFSET + _FEATURES_PER_HAND] = (
            canonical_secondary.reshape(-1)
        )
        features[_PRESENCE_OFFSET + 1] = 1.0
    return features


def build_feature_vector_from_row(
    landmarks: np.ndarray, handedness: object
) -> np.ndarray:
    """Build the feature vector from a unified-dataset row.

    Args:
        landmarks: ``(126,)`` array - two concatenated ``(21, 3)`` hand
            blocks in image space (the second block is all zeros when only
            one hand was detected).
        handedness: Per-hand labels such as ``["Right"]`` or
            ``["Right", "Left"]`` (a single string is also accepted).
    """
    values = np.asarray(landmarks, dtype=np.float64).reshape(-1)
    if values.shape[0] != 2 * _FEATURES_PER_HAND:
        raise ValueError(
            f"landmarks must hold 126 values, got {values.shape[0]}"
        )
    labels = _as_handedness_list(handedness)

    primary = values[:_FEATURES_PER_HAND].reshape(
        NUM_HAND_LANDMARKS, LANDMARK_COORDINATES
    )
    primary_is_left = bool(labels) and labels[0] == _LEFT_HAND_LABEL

    secondary_block = values[_FEATURES_PER_HAND:]
    has_secondary = bool(np.any(secondary_block))
    secondary = (
        secondary_block.reshape(NUM_HAND_LANDMARKS, LANDMARK_COORDINATES)
        if has_secondary
        else None
    )
    secondary_is_left = (
        len(labels) > 1 and labels[1] == _LEFT_HAND_LABEL
    )
    return build_feature_vector(
        primary=primary,
        primary_is_left=primary_is_left,
        secondary=secondary,
        secondary_is_left=secondary_is_left,
    )


class _AugmentationRng(Protocol):
    """The subset of ``numpy.random.Generator`` used by the augmenter."""

    def random(self) -> float: ...

    def uniform(self, low: float, high: float) -> float: ...

    def normal(self, loc: float, scale: float, size: tuple[int, ...]) -> np.ndarray: ...


class LandmarkAugmenter:
    """On-the-fly augmentation of normalised feature vectors.

    Applies, to the primary-hand block only: in-plane rotation around the
    wrist, scale jitter, small translations, and gaussian noise - then
    re-anchors the wrist at the origin. Presence flags and the secondary
    block are never touched, and ``enabled=False`` makes the call a no-op.
    """

    def __init__(
        self,
        config: AugmentationConfig,
        rng: _AugmentationRng | None = None,
    ) -> None:
        self._config = config
        self._rng = rng or np.random.default_rng()

    def __call__(self, features: np.ndarray) -> np.ndarray:
        if not self._config.enabled:
            return features
        if self._rng.random() >= self._config.probability:
            return features
        augmented = np.array(features, dtype=np.float64, copy=True)
        primary = augmented[
            _PRIMARY_OFFSET : _PRIMARY_OFFSET + _FEATURES_PER_HAND
        ].reshape(NUM_HAND_LANDMARKS, LANDMARK_COORDINATES)

        angle = np.deg2rad(
            self._rng.uniform(
                -self._config.max_rotation_degrees, self._config.max_rotation_degrees
            )
        )
        scale = self._rng.uniform(*self._config.scale_jitter_range)
        shift = self._rng.normal(
            0.0, self._config.translation_std, size=(1, LANDMARK_COORDINATES)
        )
        primary = primary * scale + shift

        cos, sin = np.cos(angle), np.sin(angle)
        rotation = np.array(
            [[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]]
        )
        primary = primary @ rotation.T
        primary = primary + self._rng.normal(
            0.0, self._config.gaussian_noise_std, size=primary.shape
        )
        primary = primary - primary[WRIST_INDEX]

        augmented[
            _PRIMARY_OFFSET : _PRIMARY_OFFSET + _FEATURES_PER_HAND
        ] = primary.reshape(-1)
        return augmented
