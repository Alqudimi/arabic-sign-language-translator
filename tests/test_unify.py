"""Tests for the unified-dataset label mapping and schema."""

from __future__ import annotations

import pyarrow as pa
import pytest

from arsl.constants import CANONICAL_CLASS_ORDER, CANONICAL_LABELS, NUM_CLASSES
from arsl.data.unify import (
    AASL_ALIASES,
    to_canonical_label,
    unified_schema,
)


def test_all_aasl_aliases_map_to_valid_canonical_labels():
    assert len(AASL_ALIASES) == 31  # AASL covers 31 of the 32 classes
    for alias, canonical in AASL_ALIASES.items():
        assert canonical in CANONICAL_LABELS, f"{alias} -> {canonical} invalid"


def test_aasl_aliases_are_unique_and_disjoint_from_canonical():
    values = set(AASL_ALIASES.values())
    assert len(values) == len(AASL_ALIASES)
    assert not (set(AASL_ALIASES) & set(CANONICAL_LABELS))


def test_to_canonical_label_passes_canonical_through():
    assert to_canonical_label("aslad", "ain") == "ain"
    assert to_canonical_label("arasl", "ya") == "ya"


def test_to_canonical_label_maps_aasl_aliases():
    assert to_canonical_label("aasl", "Beh") == "bb"
    assert to_canonical_label("aasl", "Teh_Marbuta") == "toot"
    assert to_canonical_label("aasl", "Zain") == "zay"
    assert to_canonical_label("aasl", "Qaf") == "gaaf"


def test_to_canonical_label_returns_none_for_unknown():
    assert to_canonical_label("aslad", "Beh") is None
    assert to_canonical_label("aasl", "ain") is None
    assert to_canonical_label("aslad", "not-a-class") is None


def test_unified_schema_matches_published_layout():
    schema = unified_schema()
    assert list(schema) == [
        "image_id", "source", "label", "width", "height", "ok", "strategy",
        "n_hands", "landmarks", "scores", "handedness", "class_id",
        "label_ar", "label_en",
    ]
    assert schema["landmarks"] == pa.list_(pa.float32(), 126)
    assert schema["scores"] == pa.list_(pa.float32(), 2)
    assert schema["class_id"] == pa.int16()


def test_alias_coverage_spans_almost_all_classes():
    covered = set(AASL_ALIASES.values())
    missing = set(CANONICAL_CLASS_ORDER) - covered
    # Only the alef-maqsura class is absent from AASL.
    assert missing == {"yaa"}


@pytest.mark.parametrize("folder", list(CANONICAL_LABELS)[:5])
def test_canonical_labels_carry_arabic_and_english(folder):
    arabic, english = CANONICAL_LABELS[folder]
    assert arabic and english


def test_num_classes_is_32():
    assert NUM_CLASSES == 32
