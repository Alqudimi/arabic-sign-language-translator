"""Unify per-source landmark parquets into one canonical dataset.

The unified dataset is the single source of truth for training and
evaluation. It keeps every row's provenance (``image_id``, ``source``,
``strategy``, native ``label``) and adds the canonical mapping:
``class_id``, ``label_ar`` and ``label_en``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from arsl.constants import (
    CANONICAL_CLASS_ORDER,
    CANONICAL_LABELS,
    LABEL_MAPPING_PATH,
    UNIFIED_LANDMARKS_PATH,
)
from arsl.logging_utils import get_logger

logger = get_logger(__name__)

#: Native AASL class names -> canonical folder names.
#: AASL uses transliterations such as ``Beh`` (ب) or ``Teh_Marbuta`` (ة).
AASL_ALIASES: dict[str, str] = {
    "Ain": "ain",
    "Al": "al",
    "Alef": "aleff",
    "Beh": "bb",
    "Dad": "dhad",
    "Dal": "dal",
    "Feh": "fa",
    "Ghain": "ghain",
    "Hah": "haa",
    "Heh": "ha",
    "Jeem": "jeem",
    "Kaf": "kaaf",
    "Khah": "khaa",
    "Laa": "la",
    "Lam": "laam",
    "Meem": "meem",
    "Noon": "nun",
    "Qaf": "gaaf",
    "Reh": "ra",
    "Sad": "saad",
    "Seen": "seen",
    "Sheen": "sheen",
    "Tah": "ta",
    "Teh": "taa",
    "Teh_Marbuta": "toot",
    "Thal": "thal",
    "Theh": "thaa",
    "Waw": "waw",
    "Yeh": "ya",
    "Zah": "dha",
    "Zain": "zay",
}

_ALIASES = dict.fromkeys(CANONICAL_CLASS_ORDER, None) | {
    alias: canonical for alias, canonical in AASL_ALIASES.items()
}


def to_canonical_label(source: str, native_label: str) -> str | None:
    """Map a source-native class name to the canonical folder name.

    Each source has a strict vocabulary: ASLAD / ArASL / ArSL21L rows must
    already carry canonical names, AASL rows must carry their English
    aliases. Anything else is a mapping bug and is rejected.

    Returns:
        The canonical name, or ``None`` when the label is unknown for the
        source (the row is then skipped with a warning).
    """
    if source == "aasl":
        return AASL_ALIASES.get(native_label)
    return native_label if native_label in CANONICAL_LABELS else None


def unified_schema() -> dict[str, pa.DataType]:
    """Column order and types of the unified landmark dataset."""
    return {
        "image_id": pa.string(),
        "source": pa.string(),
        "label": pa.string(),
        "width": pa.int32(),
        "height": pa.int32(),
        "ok": pa.bool_(),
        "strategy": pa.string(),
        "n_hands": pa.int8(),
        "landmarks": pa.list_(pa.float32(), 126),
        "scores": pa.list_(pa.float32(), 2),
        "handedness": pa.list_(pa.string()),
        "class_id": pa.int16(),
        "label_ar": pa.string(),
        "label_en": pa.string(),
    }


def build_unified_dataset(
    source_parquets: list[Path],
    output_path: Path = UNIFIED_LANDMARKS_PATH,
    drop_failed: bool = True,
) -> Path:
    """Merge per-source parquets into the unified dataset.

    Args:
        source_parquets: Parquet files written by landmark extraction.
        output_path: Destination of the unified parquet.
        drop_failed: Exclude rows whose extraction found no hand.

    Returns:
        The path of the written dataset.
    """
    if not source_parquets:
        raise FileNotFoundError(
            "No per-source landmark parquets found. Run `arsl extract` first."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    class_ids: dict[str, int] = {
        folder: index for index, folder in enumerate(CANONICAL_CLASS_ORDER)
    }
    arrays: dict[str, list] = {name: [] for name in unified_schema()}
    seen_ids: set[str] = set()
    skipped_unknown = 0
    skipped_failed = 0
    skipped_duplicates = 0

    for parquet_path in source_parquets:
        logger.info("Reading %s", parquet_path.name)
        table = pq.read_table(parquet_path)
        sources = table.column("source").to_pylist()
        labels = table.column("label").to_pylist()
        for record in table.to_pylist():
            canonical = to_canonical_label(record["source"], record["label"])
            if canonical is None:
                skipped_unknown += 1
                continue
            if drop_failed and not record["ok"]:
                skipped_failed += 1
                continue
            if record["image_id"] in seen_ids:
                skipped_duplicates += 1
                continue
            seen_ids.add(record["image_id"])
            arabic, english = CANONICAL_LABELS[canonical]
            for name in ("image_id", "source", "label", "width", "height",
                         "ok", "strategy", "n_hands", "landmarks", "scores",
                         "handedness"):
                arrays[name].append(record[name])
            arrays["class_id"].append(class_ids[canonical])
            arrays["label_ar"].append(arabic)
            arrays["label_en"].append(english)
        del sources, labels

    schema = unified_schema()
    table = pa.table(
        {name: pa.array(values, type=type_) for name, type_ in schema.items()}
    )
    pq.write_table(table, output_path)
    logger.info(
        "Unified dataset: %d rows (%d unknown-label, %d no-hand, %d duplicate rows skipped)",
        table.num_rows, skipped_unknown, skipped_failed, skipped_duplicates,
    )

    LABEL_MAPPING_PATH.parent.mkdir(parents=True, exist_ok=True)
    LABEL_MAPPING_PATH.write_text(
        json.dumps(
            {
                "class_order": list(CANONICAL_CLASS_ORDER),
                "aasl_aliases": AASL_ALIASES,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return output_path


def load_unified_dataset(
    path: Path = UNIFIED_LANDMARKS_PATH,
) -> pa.Table:
    """Load the unified dataset as an Arrow table.

    Raises:
        FileNotFoundError: If the dataset has not been built yet.
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"Unified dataset not found at {path}. Run `arsl build-dataset` first."
        )
    return pq.read_table(path, memory_map=True)
