"""Evaluation: metrics, per-class reports and confusion-matrix figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from arsl.constants import CANONICAL_CLASS_ORDER, CANONICAL_LABELS
from arsl.logging_utils import get_logger

logger = get_logger(__name__)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Headline metrics for a classification run."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def per_class_report(y_true: np.ndarray, y_pred: np.ndarray) -> list[dict[str, object]]:
    """Per-class metrics enriched with Arabic/English labels."""
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CANONICAL_CLASS_ORDER))),
        output_dict=True,
        zero_division=0,
    )
    rows = []
    for class_id, folder in enumerate(CANONICAL_CLASS_ORDER):
        arabic, english = CANONICAL_LABELS[folder]
        entry = report[str(class_id)]
        rows.append(
            {
                "class_id": class_id,
                "folder": folder,
                "arabic": arabic,
                "english": english,
                "precision": float(entry["precision"]),
                "recall": float(entry["recall"]),
                "f1": float(entry["f1-score"]),
                "support": int(entry["support"]),
            }
        )
    return rows


def worst_classes(per_class: list[dict[str, object]], top_k: int = 8) -> list[dict[str, object]]:
    """The classes with the lowest recall (used for error analysis)."""
    return sorted(per_class, key=lambda row: row["recall"])[:top_k]


def save_confusion_figure(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
    normalize: bool = True,
) -> Path:
    """Render and save the confusion matrix as a PNG figure."""
    labels = list(range(len(CANONICAL_CLASS_ORDER)))
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    if normalize:
        with np.errstate(divide="ignore", invalid="ignore"):
            matrix = matrix.astype(float) / matrix.sum(axis=1, keepdims=True)
        matrix = np.nan_to_num(matrix)

    display_labels = [CANONICAL_LABELS[f][0] for f in CANONICAL_CLASS_ORDER]
    figure, axis = plt.subplots(figsize=(14, 12))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    axis.set_xticks(range(len(labels)), display_labels, rotation=90, fontsize=9)
    axis.set_yticks(range(len(labels)), display_labels, fontsize=9)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    axis.set_title("Confusion matrix (row-normalised)")
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = matrix[row, col]
            if value >= 0.5:
                axis.text(
                    col, row, f"{value:.2f}"[1:],
                    ha="center", va="center", fontsize=6, color="white",
                )
            elif value >= 0.02:
                axis.text(
                    col, row, f"{value:.2f}"[1:],
                    ha="center", va="center", fontsize=6, color="#1f3b73",
                )
    figure.colorbar(image, fraction=0.046, pad=0.04)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def save_metrics_bundle(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_dir: Path,
) -> dict[str, object]:
    """Write metrics.json and confusion.png; return the payload for callers."""
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "overall": compute_metrics(y_true, y_pred),
        "per_class": per_class_report(y_true, y_pred),
        "worst_classes": worst_classes(per_class_report(y_true, y_pred)),
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    save_confusion_figure(y_true, y_pred, output_dir / "confusion.png")
    logger.info(
        "Metrics: accuracy=%.4f macro_f1=%.4f -> %s",
        payload["overall"]["accuracy"],
        payload["overall"]["macro_f1"],
        output_dir / "metrics.json",
    )
    return payload
