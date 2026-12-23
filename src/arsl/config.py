"""Typed, immutable configuration for every pipeline stage.

All tunables live here - nothing is hard-coded inside pipeline code. A
configuration can be exported to (or loaded from) YAML so that every training
run and every published model bundle carries its exact provenance.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from arsl.constants import ENSEMBLE_DIR
from arsl.exceptions import ArslError


@dataclass(frozen=True, slots=True)
class ExtractionConfig:
    """MediaPipe hand-landmark extraction settings."""

    #: Maximum hands detected per image (Arabic fingerspelling is single-handed,
    #: but a second hand may be visible in some photos).
    max_num_hands: int = 2
    #: Initial detection confidence; low on purpose, we retry at higher scales.
    min_detection_confidence: float = 0.30
    #: Shorter image side is upscaled to this size before detection.
    upscale_short_side: int = 256
    #: Upscale multipliers tried (in order) when detection fails.
    retry_scale_factors: tuple[float, ...] = (1.0, 2.0, 3.0)
    #: Number of parallel worker processes.
    workers: int = 2
    #: Images per checkpoint flush during batch extraction.
    checkpoint_batch_size: int = 4000
    #: Hard cap on in-memory raw image bytes per batch (high-res sources).
    max_batch_bytes: int = 256 * 1024 * 1024
    #: Images larger than this (long side) are down-scaled before detection.
    max_image_long_side: int = 1024


@dataclass(frozen=True, slots=True)
class SplitConfig:
    """Stratified train/validation/test split settings."""

    train_ratio: float = 0.80
    val_ratio: float = 0.10
    test_ratio: float = 0.10
    seed: int = 42


@dataclass(frozen=True, slots=True)
class CleaningConfig:
    """Label-noise cleaning settings (confident learning + duplicate conflicts)."""

    #: Stratified CV folds used to obtain out-of-sample probabilities.
    n_folds: int = 5
    #: Seed of the CV fold shuffling.
    seed: int = 42
    #: XGBoost trees per fold (fixed-count, no early stopping: deterministic).
    #: Multi:softprob builds num_class trees per round, so this stays modest:
    #: enough rounds for stable out-of-sample probabilities, not for a
    #: leaderboard score.
    n_estimators: int = 100
    #: XGBoost maximum tree depth.
    max_depth: int = 7
    #: XGBoost learning rate.
    learning_rate: float = 0.25
    #: Two rows whose primary-hand shapes are closer than this L2 distance
    #: are near-duplicates (augmented copies of one pose).
    duplicate_radius: float = 0.02
    #: A row is label noise when at least this share of its near-duplicate
    #: neighbours carries a different label (majority side stays).
    disagreement_threshold: float = 0.50
    #: Rows shown in the audit-trail examples of the cleaning report.
    report_example_rows: int = 25
    #: Optional second-round rule: rows whose out-of-sample probability of
    #: their own label falls below this threshold are removed outright
    #: (essentially-certain wrong labels; None disables the rule).
    low_confidence_threshold: float | None = None


@dataclass(frozen=True, slots=True)
class TTAConfig:
    """Deterministic test-time augmentation over the primary-hand block."""

    enabled: bool = True
    #: (rotation degrees, scale factor) views; the identity view is implicit.
    views: tuple[tuple[float, float], ...] = (
        (-12.0, 1.0),
        (-6.0, 1.0),
        (6.0, 1.0),
        (12.0, 1.0),
        (0.0, 0.92),
        (0.0, 1.08),
    )


@dataclass(frozen=True, slots=True)
class AugmentationConfig:
    """On-the-fly landmark augmentation (applied to the training set only)."""

    enabled: bool = True
    max_rotation_degrees: float = 12.0
    scale_jitter_range: tuple[float, float] = (0.90, 1.10)
    translation_std: float = 0.01
    gaussian_noise_std: float = 0.005
    probability: float = 0.85
    #: Seed of the augmentation RNG; different ensemble members use different seeds.
    seed: int = 0


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Architecture hyper-parameters of the landmark classifier."""

    name: str = "mlp"
    hidden_dims: tuple[int, ...] = (256, 512, 512, 256)
    dropout: float = 0.15
    activation: str = "silu"


@dataclass(frozen=True, slots=True)
class OptimizerConfig:
    """Optimisation schedule for training."""

    epochs: int = 200
    batch_size: int = 256
    learning_rate: float = 3e-3
    weight_decay: float = 1e-4
    label_smoothing: float = 0.02
    early_stopping_patience: int = 25
    num_workers: int = 0


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Everything needed to reproduce a training run."""

    model: ModelConfig = field(default_factory=ModelConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    split: SplitConfig = field(default_factory=SplitConfig)


@dataclass(frozen=True, slots=True)
class CampaignConfig:
    """Improvement-campaign orchestration settings."""

    #: Random seeds of the ensemble members (one model per seed).
    seeds: tuple[int, ...] = (101, 202, 303, 404, 505)
    #: Dataset variant trained on: "verified" (round-2 label verification),
    #: "cleaned" (round-1 confident learning) or "unified" (raw merge).
    dataset: str = "cleaned"
    #: Directory the ensemble members are trained into.
    ensemble_dir: Path = ENSEMBLE_DIR
    #: Publish strong results to Hugging Face immediately after each milestone.
    publish_milestones: bool = True
    #: Per-member training configuration (shared architecture, own seed).
    #: v1 evidence: wider members scored higher val accuracy (636K params ->
    #: 98.12%, 2.45M -> 98.33%); (384, 640, 640, 384) sits near the sweet
    #: spot of accuracy per CPU-hour.
    training: TrainingConfig = field(default_factory=lambda: TrainingConfig(
        model=ModelConfig(hidden_dims=(384, 640, 640, 384), dropout=0.10),
        optimizer=OptimizerConfig(epochs=140, early_stopping_patience=18),
    ))
    #: Test-time augmentation applied when evaluating the ensemble.
    tta: TTAConfig = field(default_factory=TTAConfig)


@dataclass(frozen=True, slots=True)
class SmoothingConfig:
    """Real-time prediction smoothing."""

    window_size: int = 12
    min_stable_frames: int = 5
    min_confidence: float = 0.60


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """Top-level aggregation of every stage configuration."""

    extraction: ExtractionConfig = field(default_factory=ExtractionConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    smoothing: SmoothingConfig = field(default_factory=SmoothingConfig)
    cleaning: CleaningConfig = field(default_factory=CleaningConfig)
    campaign: CampaignConfig = field(default_factory=CampaignConfig)


def _to_builtin(value: Any) -> Any:
    """Recursively convert dataclass values into plain YAML-friendly types."""
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "__dataclass_fields__"):
        return {k: _to_builtin(v) for k, v in asdict(value).items()}
    if isinstance(value, dict):
        return {k: _to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(v) for v in value]
    return value


@dataclass(frozen=True, slots=True)
class ConfigError(ArslError):
    """Raised when a config file is missing or malformed."""


def to_yaml(config: Any) -> str:
    """Serialise any config dataclass to a readable YAML string."""
    return yaml.safe_dump(_to_builtin(config), sort_keys=False, allow_unicode=True)


def from_yaml(payload: str) -> PipelineConfig:
    """Rebuild a :class:`PipelineConfig` from a YAML string."""

    def build(dataclass_type: type, data: dict[str, Any]) -> Any:
        known = {field.name: field for field in fields(dataclass_type)}
        kwargs: dict[str, Any] = {}
        for key, value in data.items():
            spec = known.get(key)
            if spec is None:
                continue
            if "Path" in str(spec.type) and isinstance(value, str):
                value = Path(value)
            kwargs[key] = value
        return dataclass_type(**kwargs)

    raw = yaml.safe_load(payload) or {}
    training = raw.get("training", {})
    return PipelineConfig(
        extraction=build(ExtractionConfig, raw.get("extraction", {})),
        training=TrainingConfig(
            model=build(ModelConfig, training.get("model", {})),
            optimizer=build(OptimizerConfig, training.get("optimizer", {})),
            augmentation=build(AugmentationConfig, training.get("augmentation", {})),
            split=build(SplitConfig, training.get("split", {})),
        ),
        smoothing=build(SmoothingConfig, raw.get("smoothing", {})),
    )
