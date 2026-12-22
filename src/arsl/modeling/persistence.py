"""Model bundles: saving, loading, and ONNX export.

A bundle is a self-contained directory:

- ``model.pt``        Torch state dict.
- ``model.onnx``      ONNX graph for portable, dependency-free inference.
- ``config.yaml``     Full pipeline configuration used at training time.
- ``labels.json``     Class-id -> label mapping.
- ``metrics.json``    Final evaluation metrics.
- ``training_history.json``  Loss/accuracy curve.
- ``model_card.md``   Hugging Face model card.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from arsl.config import PipelineConfig, TrainingConfig, from_yaml, to_yaml
from arsl.constants import (
    CANONICAL_CLASS_ORDER,
    CANONICAL_LABELS,
    MODEL_BUNDLE_DIR,
    NUM_CLASSES,
)
from arsl.data.features import FEATURE_VECTOR_SIZE
from arsl.exceptions import BundleError
from arsl.logging_utils import get_logger
from arsl.modeling.models import build_model
from arsl.modeling.training import TrainingRun

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class ModelBundle:
    """Everything needed to run inference for the trained model."""

    model: torch.nn.Module
    config: PipelineConfig
    class_order: tuple[str, ...]

    @property
    def num_classes(self) -> int:
        return len(self.class_order)


def save_bundle(
    bundle_dir: Path,
    model: torch.nn.Module,
    config: PipelineConfig,
    run: TrainingRun,
    metrics: dict[str, object],
    class_order: tuple[str, ...] = CANONICAL_CLASS_ORDER,
) -> Path:
    """Persist a training result as a portable bundle directory."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), bundle_dir / "model.pt")
    (bundle_dir / "config.yaml").write_text(to_yaml(config), encoding="utf-8")
    (bundle_dir / "labels.json").write_text(
        json.dumps(
            {
                "class_order": list(class_order),
                "labels": {
                    folder: CANONICAL_LABELS.get(folder, ("?", "?"))[0]
                    for folder in class_order
                },
                "num_classes": len(class_order),
                "feature_vector_size": FEATURE_VECTOR_SIZE,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (bundle_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (bundle_dir / "training_history.json").write_text(
        json.dumps(run.history, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("Bundle saved to %s", bundle_dir)
    return bundle_dir


def load_bundle(bundle_dir: Path = MODEL_BUNDLE_DIR) -> ModelBundle:
    """Load a saved bundle back into memory.

    Raises:
        BundleError: If files are missing or the configuration is invalid.
    """
    required = ["model.pt", "config.yaml", "labels.json"]
    missing = [name for name in required if not (bundle_dir / name).is_file()]
    if missing:
        raise BundleError(f"Bundle at {bundle_dir} is missing: {', '.join(missing)}")
    try:
        config = from_yaml((bundle_dir / "config.yaml").read_text(encoding="utf-8"))
    except Exception as error:
        raise BundleError(f"Invalid config.yaml in {bundle_dir}: {error}") from error
    labels = json.loads((bundle_dir / "labels.json").read_text(encoding="utf-8"))
    model = build_model(config.training.model, num_classes=labels["num_classes"])
    state = torch.load(bundle_dir / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return ModelBundle(model=model, config=config, class_order=tuple(labels["class_order"]))


def export_onnx(
    model: torch.nn.Module,
    output_path: Path,
    input_size: int = FEATURE_VECTOR_SIZE,
) -> Path:
    """Export the classifier to ONNX with dynamic batch dimension."""
    import onnx

    output_path.parent.mkdir(parents=True, exist_ok=True)
    model = model.eval()
    dummy = torch.zeros(1, input_size, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(output_path),
        input_names=["features"],
        output_names=["logits"],
        dynamic_axes={"features": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,  # classic exporter: no onnxscript dependency needed
    )
    onnx.checker.check_model(str(output_path))
    logger.info("ONNX export OK: %s", output_path)
    return output_path


def onnx_inference(onnx_path: Path, features: np.ndarray) -> np.ndarray:
    """Run the exported ONNX graph (used to verify parity with Torch)."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    (input_meta,) = session.get_inputs()
    outputs = session.run(None, {input_meta.name: features.astype(np.float32)})
    return outputs[0]


def default_training_config() -> TrainingConfig:
    """Convenience accessor used by the CLI."""
    return TrainingConfig()


def _num_classes_guard() -> None:
    """Sanity check tying the label schema to the constant in constants.py."""
    assert len(CANONICAL_CLASS_ORDER) == NUM_CLASSES
