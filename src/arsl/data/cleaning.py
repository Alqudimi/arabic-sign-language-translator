"""Label-noise cleaning: confident learning + near-duplicate shape conflicts.

Round-1 of the data-quality pipeline over the unified landmark table. The
module computes deterministic out-of-sample class probabilities via
k-fold cross-validated XGBoost, then flags three kinds of label noise:

- **confident-learning label issues** (Northcutt et al., 2021): per class,
  the surplus of rows predicted into the class over rows labelled with it
  is removed, strongest evidence first;
- **near-duplicate shape conflicts**: rows whose near-duplicate neighbours
  (primary-hand L2 distance below ``duplicate_radius``) predominantly
  carry a different label - the majority side of every conflict stays;
- **essentially-certain wrong labels** (optional second round): rows whose
  out-of-sample probability of their own label falls below
  ``low_confidence_threshold`` (``None`` disables the rule).

Survivors keep every input column untouched - including a frozen ``split``
membership column when one exists, so later verification passes stay
leak-free without re-splitting. A JSON audit report with per-class,
per-source and probabilistic examples is written next to the cleaned
parquet (see the dataset card on Hugging Face for the round-1 numbers).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from arsl.config import CleaningConfig
from arsl.constants import (
    CANONICAL_CLASS_ORDER,
    CLEANED_LANDMARKS_PATH,
    CLEANING_REPORT_PATH,
    UNIFIED_LANDMARKS_PATH,
)
from arsl.logging_utils import get_logger
from arsl.modeling.datasets import build_feature_matrix

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class CleaningReport:
    """Audit summary of one cleaning pass."""

    total_rows: int
    kept_rows: int
    removed_rows: int
    #: Rows flagged by the confident-learning counting procedure.
    label_issue_rows: int
    #: Rows flagged as the minority side of a near-duplicate conflict.
    conflict_rows: int
    #: Rows below ``low_confidence_threshold`` (0 when the rule is off).
    low_confidence_rows: int
    #: Audit-trail examples (at most ``report_example_rows`` entries).
    examples: list[dict[str, object]] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        """JSON-ready copy of the report."""
        return asdict(self)


def find_label_issues(labels: np.ndarray, pred_probs: np.ndarray) -> np.ndarray:
    """Confident-learning label issues (Northcutt et al., 2021).

    For every class, the counting procedure compares how many rows are
    *predicted* into the class with how many rows are *labelled* with it.
    A positive surplus is label noise: the surplus rows with the strongest
    evidence (highest predicted probability of the class they are mistaken
    for) are returned as issue indices.

    Args:
        labels: ``(N,)`` integer class ids.
        pred_probs: ``(N, C)`` out-of-sample class probabilities.

    Returns:
        Sorted row indices carrying a confident-learning label issue.
    """
    labels = np.asarray(labels)
    pred_probs = np.asarray(pred_probs, dtype=np.float64)
    predicted = pred_probs.argmax(axis=1)
    issues: list[int] = []
    for class_id in range(pred_probs.shape[1]):
        surplus = int((predicted == class_id).sum()) - int((labels == class_id).sum())
        if surplus <= 0:
            continue
        candidates = np.flatnonzero((predicted == class_id) & (labels != class_id))
        order = candidates[np.argsort(-pred_probs[candidates, class_id])]
        issues.extend(int(index) for index in order[:surplus])
    return np.array(sorted(set(issues)), dtype=np.int64)


def find_shape_conflicts(
    features: np.ndarray,
    labels: np.ndarray,
    config: CleaningConfig,
) -> np.ndarray:
    """Minority side of near-duplicate shape conflicts.

    Two rows whose (normalised, scale/translation-invariant) feature
    vectors sit within ``config.duplicate_radius`` are near-duplicates -
    augmented copies of one pose, so they must carry the same label. A row
    is flagged when at least ``config.disagreement_threshold`` of its
    near-duplicate neighbours carries a different label; the majority side
    of every conflict is always kept.

    Args:
        features: ``(N, F)`` normalised feature matrix.
        labels: ``(N,)`` integer class ids.
        config: cleaning settings (``duplicate_radius``,
            ``disagreement_threshold``).

    Returns:
        Sorted row indices on the minority side of a conflict.
    """
    from scipy.spatial import cKDTree

    features = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels)
    tree = cKDTree(features)
    groups = tree.query_ball_point(features, r=config.duplicate_radius, workers=-1)
    flagged: list[int] = []
    for index, group in enumerate(groups):
        if len(group) <= 1:
            continue
        disagreement = float(np.mean(labels[group] != labels[index]))
        if disagreement >= config.disagreement_threshold:
            flagged.append(index)
    return np.array(sorted(flagged), dtype=np.int64)


def _out_of_sample_probabilities(
    features: np.ndarray,
    labels: np.ndarray,
    config: CleaningConfig,
    cache_path: Path | str | None,
) -> np.ndarray:
    """Cross-validated class probabilities, one row at a time.

    Stratified k-fold XGBoost with a fixed tree count (no early stopping)
    keeps the probabilities deterministic across runs. When
    ``cache_path`` is given and matches the current table shape, the
    cached matrix is reused instead of re-training.
    """
    from sklearn.model_selection import StratifiedKFold
    from xgboost import XGBClassifier

    num_classes = int(labels.max()) + 1
    if cache_path is not None and Path(cache_path).is_file():
        cached = np.load(cache_path)
        if cached.shape == (len(labels), num_classes):
            logger.info("pred_probs cache hit: %s", cache_path)
            return cached

    probabilities = np.zeros((len(labels), num_classes), dtype=np.float64)
    folds = StratifiedKFold(
        n_splits=config.n_folds, shuffle=True, random_state=config.seed
    )
    for train_rows, held_rows in folds.split(features, labels):
        model = XGBClassifier(
            n_estimators=config.n_estimators,
            max_depth=config.max_depth,
            learning_rate=config.learning_rate,
            tree_method="hist",
            objective="multi:softprob",
            random_state=config.seed,
            verbosity=0,
        )
        model.fit(features[train_rows], labels[train_rows])
        probabilities[held_rows] = model.predict_proba(features[held_rows])

    if cache_path is not None:
        destination = Path(cache_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.save(destination, probabilities)
    return probabilities


def _low_confidence_rows(
    labels: np.ndarray,
    pred_probs: np.ndarray,
    threshold: float | None,
) -> np.ndarray:
    """Rows whose own-label probability is essentially zero (round 2)."""
    if threshold is None:
        return np.array([], dtype=np.int64)
    own = np.asarray(pred_probs)[np.arange(len(labels)), np.asarray(labels)]
    return np.flatnonzero(own < float(threshold)).astype(np.int64)


def _class_name(class_id: int) -> str:
    if 0 <= class_id < len(CANONICAL_CLASS_ORDER):
        return CANONICAL_CLASS_ORDER[class_id]
    return str(class_id)


def _per_key_counts(table: pa.Table, column_name: str, removed: list[int]) -> dict:
    """Removed-row counts grouped by one table column (class or source)."""
    if not removed or column_name not in table.column_names:
        return {}
    values = table.column(column_name).to_pylist()
    counts: dict[str, int] = {}
    for index in removed:
        value = values[index]
        key = _class_name(int(value)) if column_name == "class_id" else str(value)
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: -item[1]))


def _audit_examples(
    table: pa.Table,
    labels: np.ndarray,
    pred_probs: np.ndarray,
    removed: list[int],
    issue_set: set[int],
    conflict_set: set[int],
    low_confidence_set: set[int],
    limit: int,
) -> list[dict[str, object]]:
    """Probabilistic examples of removed rows for the audit trail."""
    if not removed or limit <= 0:
        return []

    def column(name: str, fallback: object) -> list:
        return table.column(name).to_pylist() if name in table.column_names else [
            fallback
        ] * table.num_rows

    sources = column("source", "")
    image_ids = column("image_id", "")
    native_labels = column("label", "")
    examples: list[dict[str, object]] = []
    for index in removed[:limit]:
        probabilities = pred_probs[index]
        predicted_class = int(probabilities.argmax())
        mechanisms = []
        if index in issue_set:
            mechanisms.append("label_issue")
        if index in conflict_set:
            mechanisms.append("shape_conflict")
        if index in low_confidence_set:
            mechanisms.append("low_confidence")
        examples.append(
            {
                "image_id": image_ids[index],
                "source": sources[index],
                "class_id": int(labels[index]),
                "label": native_labels[index],
                "own_label_probability": round(float(probabilities[labels[index]]), 4),
                "predicted_class_id": predicted_class,
                "predicted_probability": round(float(probabilities[predicted_class]), 4),
                "mechanisms": mechanisms,
            }
        )
    return examples


def build_cleaned_dataset(
    table: pa.Table | None = None,
    config: CleaningConfig | None = None,
    unified_path: Path | str | None = None,
    output_path: Path | str | None = None,
    report_path: Path | str | None = None,
    pred_probs_cache: Path | str | None = None,
) -> CleaningReport:
    """Clean label noise out of a unified landmark table.

    Args:
        table: the unified landmark table; loaded from ``unified_path``
            (default: the canonical unified dataset) when omitted.
        config: cleaning settings; ``CleaningConfig()`` when omitted.
        unified_path: input parquet used when ``table`` is not given.
        output_path: cleaned parquet destination (default:
            ``data/processed/cleaned_landmarks.parquet``).
        report_path: JSON audit report destination (default:
            ``data/processed/cleaning_report.json``).
        pred_probs_cache: optional ``.npy`` cache for the cross-validated
            probabilities (reused when the shape matches).

    Returns:
        The :class:`CleaningReport` of this pass.
    """
    cleaning_config = config if config is not None else CleaningConfig()
    if table is None:
        source = Path(unified_path) if unified_path is not None else UNIFIED_LANDMARKS_PATH
        logger.info("Loading landmark table: %s", source)
        table = pq.read_table(source)

    features, labels = build_feature_matrix(table)
    pred_probs = _out_of_sample_probabilities(features, labels, cleaning_config, pred_probs_cache)

    label_issues = find_label_issues(labels, pred_probs)
    conflicts = find_shape_conflicts(features, labels, cleaning_config)
    low_confidence = _low_confidence_rows(labels, pred_probs, cleaning_config.low_confidence_threshold)

    removed = sorted(
        set(label_issues.tolist())
        | set(conflicts.tolist())
        | set(low_confidence.tolist())
    )
    keep_mask = np.ones(table.num_rows, dtype=bool)
    keep_mask[removed] = False
    kept_table = table.filter(pa.array(keep_mask))

    destination = Path(output_path) if output_path is not None else CLEANED_LANDMARKS_PATH
    destination.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(kept_table, destination)

    report = CleaningReport(
        total_rows=table.num_rows,
        kept_rows=kept_table.num_rows,
        removed_rows=len(removed),
        label_issue_rows=len(label_issues),
        conflict_rows=len(conflicts),
        low_confidence_rows=len(low_confidence),
        examples=_audit_examples(
            table,
            labels,
            pred_probs,
            removed,
            set(label_issues.tolist()),
            set(conflicts.tolist()),
            set(low_confidence.tolist()),
            cleaning_config.report_example_rows,
        ),
    )

    report_file = Path(report_path) if report_path is not None else CLEANING_REPORT_PATH
    report_file.parent.mkdir(parents=True, exist_ok=True)
    payload = report.to_dict()
    payload["per_class_removed"] = _per_key_counts(table, "class_id", removed)
    payload["per_source_removed"] = _per_key_counts(table, "source", removed)
    report_file.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info(
        "Cleaning: kept %d/%d rows (%d removed: %d label issues, "
        "%d near-duplicate conflicts, %d low-confidence) -> %s",
        report.kept_rows,
        report.total_rows,
        report.removed_rows,
        report.label_issue_rows,
        report.conflict_rows,
        report.low_confidence_rows,
        destination,
    )
    return report


__all__ = [
    "CleaningReport",
    "build_cleaned_dataset",
    "find_label_issues",
    "find_shape_conflicts",
]
