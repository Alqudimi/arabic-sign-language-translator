"""Soft-voting ensemble: landmark MLP + gradient-boosted trees.

The MLP learns smooth geometric decision boundaries; XGBoost excels at
axis-aligned threshold rules over individual landmark coordinates. Averaging
their probabilities reliably squeezes out another fraction of a percent - the
difference between a good model and a 99%+ model.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from arsl.constants import MODEL_BUNDLE_DIR
from arsl.exceptions import BundleError
from arsl.logging_utils import get_logger
from arsl.modeling.datasets import build_matrices, stratified_split_indices
from arsl.modeling.persistence import load_bundle
from arsl.modeling.training import predict_logits

logger = get_logger(__name__)

XGB_MODEL_FILENAME = "xgboost_model.json"
ENSEMBLE_META_FILENAME = "ensemble.json"


@dataclass(frozen=True, slots=True)
class EnsembleMeta:
    """Voting configuration persisted next to the models."""

    mlp_weight: float
    xgb_weight: float
    num_classes: int


class SoftVotingEnsemble:
    """Average of MLP (Torch) and XGBoost class probabilities."""

    def __init__(self, bundle_dir: Path, bundle=None) -> None:
        import xgboost as xgb

        self._bundle = bundle or load_bundle(bundle_dir)
        xgb_path = bundle_dir / XGB_MODEL_FILENAME
        if not xgb_path.is_file():
            raise BundleError(f"XGBoost model missing: {xgb_path}")
        self._xgb = xgb.XGBClassifier()
        self._xgb.load_model(str(xgb_path))
        meta_path = bundle_dir / ENSEMBLE_META_FILENAME
        if meta_path.is_file():
            import json

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self._mlp_weight = float(meta["mlp_weight"])
            self._xgb_weight = float(meta["xgb_weight"])
        else:
            self._mlp_weight, self._xgb_weight = 0.5, 0.5

    def mlp_probabilities(self, features: np.ndarray) -> np.ndarray:
        logits = predict_logits(self._bundle.model, features)
        shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
        return shifted / shifted.sum(axis=1, keepdims=True)

    def xgb_probabilities(self, features: np.ndarray) -> np.ndarray:
        return self._xgb.predict_proba(features)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        combined = (
            self._mlp_weight * self.mlp_probabilities(features)
            + self._xgb_weight * self.xgb_probabilities(features)
        )
        return combined

    def predict(self, features: np.ndarray) -> np.ndarray:
        return self.predict_proba(features).argmax(axis=1)


def train_xgboost(
    unified_table,
    split_config,
    bundle_dir: Path = MODEL_BUNDLE_DIR,
    num_classes: int = 32,
) -> dict[str, float]:
    """Train the ensemble's XGBoost member on the training split.

    Returns validation metrics of the tree model alone.
    """
    import xgboost as xgb

    labels = unified_table.column("class_id").to_numpy()
    train_rows, val_rows, _ = stratified_split_indices(labels, split_config)
    train_x, train_y = build_matrices(unified_table, train_rows)
    val_x, val_y = build_matrices(unified_table, val_rows)

    model = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=8,
        learning_rate=0.15,
        subsample=0.9,
        colsample_bytree=0.8,
        min_child_weight=2,
        tree_method="hist",
        n_jobs=2,
        objective="multi:softprob",
        num_class=num_classes,
        eval_metric="mlogloss",
        early_stopping_rounds=25,
    )
    model.fit(train_x, train_y, eval_set=[(val_x, val_y)], verbose=50)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(str(bundle_dir / XGB_MODEL_FILENAME))
    val_accuracy = float((model.predict(val_x) == val_y).mean())
    logger.info("XGBoost val accuracy: %.4f", val_accuracy)
    return {"xgb_val_accuracy": val_accuracy}


def tune_voting_weight(
    ensemble: SoftVotingEnsemble, val_x: np.ndarray, val_y: np.ndarray
) -> EnsembleMeta:
    """Grid-search the MLP/XGB mix on the validation split."""
    mlp_probs = ensemble.mlp_probabilities(val_x)
    xgb_probs = ensemble.xgb_probabilities(val_x)
    best = (0.5, 0.5)
    best_accuracy = 0.0
    for weight in np.linspace(0.0, 1.0, 21):
        mixed = weight * mlp_probs + (1 - weight) * xgb_probs
        accuracy = float((mixed.argmax(axis=1) == val_y).mean())
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best = (float(weight), float(1 - weight))
    meta = EnsembleMeta(mlp_weight=best[0], xgb_weight=best[1], num_classes=32)
    logger.info(
        "Ensemble voting weights: mlp=%.2f xgb=%.2f (val acc %.4f)",
        meta.mlp_weight,
        meta.xgb_weight,
        best_accuracy,
    )
    return meta


def save_ensemble_meta(meta: EnsembleMeta, bundle_dir: Path) -> None:
    import json

    (bundle_dir / ENSEMBLE_META_FILENAME).write_text(
        json.dumps(
            {
                "mlp_weight": meta.mlp_weight,
                "xgb_weight": meta.xgb_weight,
                "num_classes": meta.num_classes,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


class MultiSeedMLPEnsemble:
    """Average of several MLP bundles trained with different random seeds.

    All members share the same architecture and feature pipeline; only their
    initialisation and augmentation streams differ, which decorrelates their
    mistakes. Prediction averages the members' softmax outputs.
    """

    def __init__(self, member_dirs: list[Path]) -> None:
        self._members = [load_bundle(path) for path in member_dirs]
        if not self._members:
            raise BundleError("MultiSeedMLPEnsemble needs at least one member.")
        self._class_order = self._members[0].class_order

    @property
    def num_members(self) -> int:
        return len(self._members)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Mean softmax over members (features: (N, D) or a single (D,) vector)."""
        single = features.ndim == 1
        matrix = features.reshape(1, -1) if single else features
        probs = [
            _softmax_matrix(predict_logits(member.model, matrix))
            for member in self._members
        ]
        averaged = np.mean(probs, axis=0)
        return averaged[0] if single else averaged

    def predict(self, features: np.ndarray) -> int:
        return int(self.predict_proba(features).argmax())


def _softmax_matrix(logits: np.ndarray) -> np.ndarray:
    shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
    return shifted / shifted.sum(axis=1, keepdims=True)
