"""Improvement campaign: clean -> multi-seed ensemble -> evaluate -> publish.

The campaign is the durable replacement for ad-hoc experiment scripts:

- every step appends an auditable entry to the campaign journal, and the
  journal is part of every model upload, so no state is ever lost;
- members already trained are skipped on re-run (crash-safe resume);
- strong results are published to Hugging Face immediately after each
  milestone - the cleaned dataset right after cleaning, each ensemble
  member right after it finishes, and the final evaluated bundle last.
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from arsl.config import CampaignConfig, TrainingConfig, TTAConfig
from arsl.constants import (
    CAMPAIGN_DIR,
    CAMPAIGN_JOURNAL_PATH,
    CANONICAL_CLASS_ORDER,
    CLEANED_LANDMARKS_PATH,
    ENSEMBLE_MEMBER_DIRNAME,
    MODEL_BUNDLE_DIR,
    UNIFIED_LANDMARKS_PATH,
    VERIFIED2_LANDMARKS_PATH,
    VERIFIED4_LANDMARKS_PATH,
    VERIFIED_LANDMARKS_PATH,
)
from arsl.data.cleaning import build_cleaned_dataset
from arsl.logging_utils import get_logger
from arsl.modeling.calibration import apply_class_biases, robust_class_biases
from arsl.modeling.datasets import build_feature_matrix, split_indices_of
from arsl.modeling.evaluation import per_class_report, save_confusion_figure
from arsl.modeling.models import build_model
from arsl.modeling.persistence import export_onnx, save_bundle
from arsl.modeling.training import Trainer, predict_logits

logger = get_logger(__name__)

#: Number of landmark coordinates of the primary hand block (21 x 3).
_PRIMARY_BLOCK = 63
_HAND_ROWS = 21


class CampaignJournal:
    """Append-only, crash-safe JSON journal of campaign steps."""

    def __init__(self, path: Path = CAMPAIGN_JOURNAL_PATH) -> None:
        self._path = path
        self._entries: list[dict[str, str]] = []
        if path.is_file():
            try:
                self._entries = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                logger.warning("Journal %s is unreadable; starting fresh.", path)
                self._entries = []

    @property
    def entries(self) -> list[dict[str, str]]:
        return list(self._entries)

    def append(self, step: str, status: str, detail: str = "") -> None:
        """Write one durable entry; flushes after every append."""
        self._entries.append(
            {
                "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "step": step,
                "status": status,
                "detail": detail,
            }
        )
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(
            json.dumps(self._entries, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def tta_view(features: np.ndarray, angle_degrees: float, scale: float) -> np.ndarray:
    """One deterministic test-time view of the primary-hand block.

    Applies a rigid in-plane rotation and a uniform scale, then re-anchors
    the wrist at the origin. Everything outside the primary block (the
    secondary hand, presence flags) is left untouched.
    """
    view = np.array(features, dtype=np.float32, copy=True)
    primary = view[:, :_PRIMARY_BLOCK].reshape(-1, _HAND_ROWS, 3) * scale
    angle = np.deg2rad(angle_degrees)
    cos, sin = np.cos(angle), np.sin(angle)
    rotation = np.array(
        [[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32
    )
    primary = primary @ rotation.T
    primary = primary - primary[:, :1, :]
    view[:, :_PRIMARY_BLOCK] = primary.reshape(-1, _PRIMARY_BLOCK)
    return view


def _softmax(matrix: np.ndarray) -> np.ndarray:
    shifted = np.exp(matrix - matrix.max(axis=1, keepdims=True))
    return shifted / shifted.sum(axis=1, keepdims=True)


def model_probability_matrix(model, features: np.ndarray, tta: TTAConfig) -> np.ndarray:
    """Softmax probabilities of one model, averaged over TTA views."""
    if not tta.enabled:
        return _softmax(predict_logits(model, features))
    views = [(0.0, 1.0), *tta.views]
    probabilities = [
        _softmax(predict_logits(model, tta_view(features, angle, scale)))
        for angle, scale in views
    ]
    return np.mean(probabilities, axis=0)


def ensemble_probability_matrix(
    models: list,
    features: np.ndarray,
    tta: TTAConfig,
    weights: list[float] | None = None,
) -> np.ndarray:
    """(Weighted) mean softmax over members (each TTA-averaged)."""
    member_probs = [model_probability_matrix(model, features, tta) for model in models]
    if weights is None:
        return np.mean(member_probs, axis=0)
    coefficients = np.asarray(weights, dtype=np.float64)
    coefficients = coefficients / coefficients.sum()
    return np.tensordot(coefficients, np.stack(member_probs), axes=(0, 0))


def train_ensemble_member(
    member_dir: Path,
    seed: int,
    training: TrainingConfig,
    table: pa.Table,
) -> float:
    """Train one ensemble member; returns its best validation accuracy."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    member_training = replace(training, augmentation=replace(training.augmentation, seed=seed))

    from arsl.modeling.datasets import create_dataloaders

    train_loader, val_loader, _ = create_dataloaders(
        table=table,
        split_config=member_training.split,
        augmentation_config=member_training.augmentation,
        batch_size=member_training.optimizer.batch_size,
        num_workers=member_training.optimizer.num_workers,
    )
    model = build_model(member_training.model, num_classes=len(CANONICAL_CLASS_ORDER))
    trainer = Trainer(model, member_training)
    run = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        checkpoint_path=member_dir / "best_state.pt",
    )

    from arsl.config import PipelineConfig

    save_bundle(
        bundle_dir=member_dir,
        model=model,
        config=PipelineConfig(training=member_training),
        run=run,
        metrics={"best_val_accuracy": run.best_val_accuracy},
    )
    export_onnx(model, member_dir / "model.onnx")
    return run.best_val_accuracy


def _load_members(member_dirs: list[Path]) -> list:
    """Load ensemble member models (Torch modules, eval mode)."""
    from arsl.modeling.persistence import load_bundle

    members = []
    for directory in member_dirs:
        bundle = load_bundle(directory)
        members.append(bundle.model)
    return members


def evaluate_ensemble(
    member_dirs: list[Path],
    table: pa.Table,
    training: TrainingConfig,
    tta: TTAConfig,
    output_dir: Path = MODEL_BUNDLE_DIR,
    campaign_dir: Path = CAMPAIGN_DIR,
    member_weights: list[float] | None = None,
) -> dict[str, object]:
    """Evaluate the ensemble on the held-out test split.

    Produces the headline metrics.json + confusion.png (test-time augmented,
    per-class calibrated) in ``output_dir``, the tuned class biases
    (``class_biases.json``) used at inference, and a plain-vs-TTA-vs-
    calibrated summary with per-source accuracy in ``campaign_dir``. Member
    weights (e.g. per generation) default to a flat average; pass weights
    tuned on the validation split to promote stronger members.
    """
    features, labels = build_feature_matrix(table)
    sources = np.asarray(table.column("source").to_pylist())
    _, val_rows, test_rows = split_indices_of(table, training.split)
    test_x, test_y = features[test_rows], labels[test_rows]
    test_sources = sources[test_rows]

    members = _load_members(member_dirs)
    logger.info("Evaluating %d ensemble members on %d test rows...",
                len(members), len(test_y))

    plain = ensemble_probability_matrix(
        members, test_x, TTAConfig(enabled=False), member_weights
    )
    augmented = ensemble_probability_matrix(members, test_x, tta, member_weights)

    logger.info("Tuning per-class calibration on the validation split...")
    val_probs = ensemble_probability_matrix(
        members, features[val_rows], tta, member_weights
    )
    biases = robust_class_biases(val_probs, labels[val_rows], len(CANONICAL_CLASS_ORDER))
    calibrated = apply_class_biases(augmented, biases)
    y_pred = calibrated.argmax(axis=1)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "class_biases.json").write_text(
        json.dumps(
            {
                "biases": [round(float(bias), 4) for bias in biases],
                "class_order": list(CANONICAL_CLASS_ORDER),
                "tuned_on": "validation split (never test)",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    from arsl.modeling.evaluation import compute_metrics

    summary: dict[str, object] = {
        "num_members": len(members),
        "test_rows": len(test_y),
        "member_weights": (
            [round(float(w), 3) for w in member_weights] if member_weights else None
        ),
        "overall_plain": compute_metrics(test_y, plain.argmax(axis=1)),
        "overall_tta": compute_metrics(test_y, augmented.argmax(axis=1)),
        "overall_calibrated": compute_metrics(test_y, y_pred),
        "per_source": {
            str(source): {
                "rows": int(np.count_nonzero(test_sources == source)),
                "accuracy": float(
                    (y_pred[test_sources == source] == test_y[test_sources == source]).mean()
                ),
            }
            for source in np.unique(test_sources)
        },
        "member_dirs": [str(directory) for directory in member_dirs],
    }
    per_class = per_class_report(test_y, y_pred)
    recalls = [row["recall"] for row in per_class]
    summary["min_class_recall"] = float(min(recalls))
    summary["classes_below_99_recall"] = [
        row["folder"] for row in per_class if row["recall"] < 0.99
    ]

    payload = {
        "overall": summary["overall_calibrated"],
        "per_class": per_class,
        "worst_classes": sorted(per_class, key=lambda row: row["recall"])[:8],
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    save_confusion_figure(test_y, y_pred, output_dir / "confusion.png")

    campaign_dir.mkdir(parents=True, exist_ok=True)
    (campaign_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info(
        "Ensemble: test acc plain %.4f | tta %.4f | calibrated %.4f "
        "| min class recall %.4f | %d classes < 99%%",
        summary["overall_plain"]["accuracy"],
        summary["overall_tta"]["accuracy"],
        summary["overall_calibrated"]["accuracy"],
        summary["min_class_recall"],
        len(summary["classes_below_99_recall"]),
    )
    return summary


def _dataset_path(name: str) -> Path:
    """Resolve a dataset variant name to its parquet path."""
    variants = {
        "unified": UNIFIED_LANDMARKS_PATH,
        "cleaned": CLEANED_LANDMARKS_PATH,
        "verified": VERIFIED_LANDMARKS_PATH,
        "verified2": VERIFIED2_LANDMARKS_PATH,
        "verified4": VERIFIED4_LANDMARKS_PATH,
    }
    if name not in variants:
        raise ValueError(
            f"Unknown dataset variant '{name}'. Valid: {', '.join(variants)}"
        )
    return variants[name]


def _resolve_dataset(config: CampaignConfig, journal: CampaignJournal) -> tuple[Path, pa.Table]:
    """Return the campaign dataset, cleaning first when needed."""
    if config.dataset == "cleaned" and not CLEANED_LANDMARKS_PATH.is_file():
        journal.append("clean", "start")
        report = build_cleaned_dataset(config=None)
        journal.append(
            "clean", "done",
            f"kept {report.kept_rows}/{report.total_rows} rows "
            f"({report.removed_rows} removed)",
        )
        _publish_dataset_milestone(config)
    path = _dataset_path(config.dataset)
    return path, pq.read_table(path)


def _publish_dataset_milestone(config: CampaignConfig) -> None:
    """Upload the cleaned dataset immediately (loss protection)."""
    if not config.publish_milestones:
        return
    try:
        from arsl.publishing.hf_publisher import publish_dataset_only

        publish_dataset_only()
    except Exception as error:
        logger.warning("Dataset milestone publish failed: %s", error)


def _publish_member_milestone(config: CampaignConfig, member_dir: Path, seed: int) -> None:
    """Upload one finished ensemble member immediately (loss protection)."""
    if not config.publish_milestones:
        return
    try:
        from arsl.publishing.hf_publisher import publish_member

        publish_member(member_dir, seed)
    except Exception as error:
        logger.warning("Member seed=%s publish failed: %s", seed, error)


def _publish_model_milestone(config: CampaignConfig) -> None:
    """Upload the evaluated model bundle immediately (loss protection)."""
    if not config.publish_milestones:
        return
    try:
        from arsl.publishing.hf_publisher import publish_model_only

        publish_model_only()
    except Exception as error:
        logger.warning("Model milestone publish failed: %s", error)


def _train_members(
    config: CampaignConfig, table: pa.Table, journal: CampaignJournal
) -> list[Path]:
    """Train (or resume) every ensemble member; returns their directories."""
    member_dirs: list[Path] = []
    for seed in config.seeds:
        member_dir = config.ensemble_dir / ENSEMBLE_MEMBER_DIRNAME.format(seed)
        if (member_dir / "model.pt").is_file():
            logger.info("Member seed=%d already trained - skipping.", seed)
            journal.append(f"train:{seed}", "resume", str(member_dir))
            member_dirs.append(member_dir)
            continue
        journal.append(f"train:{seed}", "start")
        val_accuracy = train_ensemble_member(
            member_dir=member_dir, seed=seed, training=config.training, table=table
        )
        journal.append(
            f"train:{seed}", "done", f"best val accuracy {val_accuracy:.4f}"
        )
        _publish_member_milestone(config, member_dir, seed)
        member_dirs.append(member_dir)
    return member_dirs


_BUNDLE_ROOT_FILES = (
    "model.pt",
    "model.onnx",
    "best_state.pt",
    "config.yaml",
    "labels.json",
    "training_history.json",
)


def refresh_bundle_root(member_dirs: list[Path], bundle_dir: Path) -> Path:
    """Copy the strongest member's artefacts into the bundle root.

    The published bundle keeps a coherent single-model fast path (ONNX +
    Torch weights of the best-validation member) next to the ensemble
    metrics, so the root never mixes model generations.

    Returns:
        The member directory that was promoted to the root.
    """
    import json
    import shutil

    def val_accuracy(directory: Path) -> float:
        payload = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        return float(payload.get("best_val_accuracy", 0.0))

    best = max(member_dirs, key=val_accuracy)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    for name in _BUNDLE_ROOT_FILES:
        source = best / name
        if source.is_file():
            shutil.copyfile(source, bundle_dir / name)
    logger.info("Bundle root refreshed from %s", best)
    return best


def run_campaign(
    config: CampaignConfig | None = None,
    bundle_dir: Path = MODEL_BUNDLE_DIR,
) -> dict[str, object]:
    """Execute the full improvement campaign end to end.

    Steps: clean (when needed) -> train every member -> evaluate the
    ensemble with TTA -> refresh the bundle root -> publish the final
    bundle. The journal records every transition; already-finished members
    are resumed, never redone.
    """
    campaign_config = config or CampaignConfig()
    journal = CampaignJournal()

    dataset_path, table = _resolve_dataset(campaign_config, journal)
    journal.append("campaign", "start", f"dataset {dataset_path.name}")

    member_dirs = _train_members(campaign_config, table, journal)

    journal.append("evaluate", "start")
    summary = evaluate_ensemble(
        member_dirs=member_dirs,
        table=table,
        training=campaign_config.training,
        tta=campaign_config.tta,
        output_dir=bundle_dir,
    )
    journal.append(
        "evaluate", "done",
        f"test acc {summary['overall_calibrated']['accuracy']:.4f} | "
        f"min class recall {summary['min_class_recall']:.4f}",
    )

    promoted = refresh_bundle_root(member_dirs, bundle_dir)
    journal.append("bundle", "root", str(promoted))

    _publish_model_milestone(campaign_config)
    journal.append("campaign", "done", "model bundle published")
    return summary


__all__ = [
    "CampaignJournal",
    "ensemble_probability_matrix",
    "evaluate_ensemble",
    "model_probability_matrix",
    "refresh_bundle_root",
    "run_campaign",
    "train_ensemble_member",
    "tta_view",
]
