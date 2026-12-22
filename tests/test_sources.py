"""Tests for the data-source registry and the canonical label schema."""

from __future__ import annotations

import pytest

from arsl.constants import CANONICAL_CLASS_ORDER, CANONICAL_LABELS, NUM_CLASSES
from arsl.data.sources import all_sources, get_source
from arsl.exceptions import UnknownSourceError


def test_canonical_schema_has_32_classes():
    assert NUM_CLASSES == 32
    assert len(CANONICAL_CLASS_ORDER) == 32
    assert len(set(CANONICAL_CLASS_ORDER)) == 32


def test_every_class_has_arabic_and_english_label():
    for folder, (arabic, english) in CANONICAL_LABELS.items():
        assert arabic.strip(), f"missing Arabic letter for {folder}"
        assert english.strip(), f"missing English name for {folder}"


def test_class_order_is_deterministic():
    assert tuple(sorted(CANONICAL_CLASS_ORDER)) == CANONICAL_CLASS_ORDER


def test_source_manifests_are_complete():
    for manifest in all_sources():
        assert manifest.source_id
        assert manifest.name
        assert manifest.provider in {"kaggle", "huggingface"}
        assert manifest.reference
        assert manifest.homepage.startswith("http")
        assert manifest.license_name
        assert "http" in manifest.license_url or "creativecommons" in manifest.license_url
        assert manifest.expected_images > 0
        assert manifest.citation


def test_unknown_source_raises():
    with pytest.raises(UnknownSourceError):
        get_source("not-a-source")


def test_expected_total_images():
    total = sum(manifest.expected_images for manifest in all_sources())
    assert total > 250_000  # the merged corpus is deliberately large
