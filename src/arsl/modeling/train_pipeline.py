"""High-level training and evaluation pipeline (used by the CLI).

Keeps the CLI thin while making the full flow reusable from scripts and
notebooks: load -> split -> train -> evaluate -> export bundle.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from arsl.config import PipelineConfig
from arsl.constants import MODEL_BUNDLE_DIR, NUM_CLASSES, OUTPUTS_DIR, UNIFIED_LANDMARKS_PATH
from arsl.data.unify import load_unified_dataset
from arsl.logging_utils import get_logger
from arsl.modeling.datasets import build_matrices, create_dataloaders, stratified_split_indices
from arsl.modeling.evaluation import save_metrics_bundle
from arsl.modeling.models import build_model, count_parameters
from arsl.modeling.persistence import export_onnx, save_bundle
from arsl.modeling.training import Trainer, predict_logits

logger = get_logger(__name__)


def train_model(
    bundle_dir: Path = MODEL_BUNDLE_DIR,
    config: PipelineConfig | None = None,
    unified_path: Path = UNIFIED_LANDMARKS_PATH,
) -> dict[str, object]:
    """Train, evaluate and export the landmark classifier.

    Returns:
        A summary payload with metrics and artefact paths.
    """
    pipeline_config = config or PipelineConfig()
    table = load_unified_dataset(unified_path)
    logger.info("Unified dataset: %d rows", table.num_rows)

    train_loader, val_loader, _ = create_dataloaders(
        table=table,
        split_config=pipeline_config.training.split,
        augmentation_config=pipeline_config.training.augmentation,
        batch_size=pipeline_config.training.optimizer.batch_size,
        num_workers=pipeline_config.training.optimizer.num_workers,
    )

    model = build_model(pipeline_config.training.model, num_classes=NUM_CLASSES)
    logger.info(
        "Model: %s (%d parameters)",
        pipeline_config.training.model.name,
        count_parameters(model),
    )

    trainer = Trainer(model, pipeline_config.training)
    run = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        checkpoint_path=bundle_dir / "best_state.pt",
    )

    # Final evaluation on the held-out test split.
    labels = table.column("class_id").to_numpy()
    _, _, test_rows = stratified_split_indices(labels, pipeline_config.training.split)
    test_x, test_y = build_matrices(table, test_rows)
    logits = predict_logits(model, test_x)
    y_pred = logits.argmax(axis=1)
    metrics = save_metrics_bundle(test_y, y_pred, OUTPUTS_DIR / "evaluation")

    save_bundle(
        bundle_dir=bundle_dir,
        model=model,
        config=pipeline_config,
        run=run,
        metrics=metrics,
    )
    export_onnx(model, bundle_dir / "model.onnx")

    summary = {
        "best_val_accuracy": run.best_val_accuracy,
        "test_metrics": metrics["overall"],
        "parameters": run.parameters,
        "bundle_dir": str(bundle_dir),
    }
    logger.info(
        "Training complete | val acc %.4f | test acc %.4f | macro F1 %.4f",
        run.best_val_accuracy,
        metrics["overall"]["accuracy"],
        metrics["overall"]["macro_f1"],
    )
    return summary


def evaluate_model(
    bundle_dir: Path = MODEL_BUNDLE_DIR,
    split: str = "test",
    unified_path: Path = UNIFIED_LANDMARKS_PATH,
) -> dict[str, object]:
    """Evaluate a saved bundle on the requested split (reproducible split)."""
    import torch

    from arsl.modeling.persistence import load_bundle

    bundle = load_bundle(bundle_dir)
    table = load_unified_dataset(unified_path)
    labels = table.column("class_id").to_numpy()
    split_config = bundle.config.training.split
    train_rows, val_rows, test_rows = stratified_split_indices(labels, split_config)
    rows = val_rows if split == "val" else test_rows
    features, targets = build_matrices(table, rows)
    logits = predict_logits(bundle.model, features)
    y_pred = logits.argmax(axis=1)
    metrics = save_metrics_bundle(targets, y_pred, bundle_dir / f"evaluation_{split}")
    del train_rows, torch
    logger.info(
        "[%s] accuracy=%.4f macro_f1=%.4f",
        split,
        metrics["overall"]["accuracy"],
        metrics["overall"]["macro_f1"],
    )
    return metrics


def predict_probabilities(
    model, features: np.ndarray
) -> np.ndarray:
    """Softmax probabilities for a matrix of feature rows."""
    logits = predict_logits(model, features)
    shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
    return shifted / shifted.sum(axis=1, keepdims=True)
