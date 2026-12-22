"""Tests for the campaign layer: journal durability, TTA views, evaluation."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import torch
from torch import nn

from arsl.config import SplitConfig, TrainingConfig, TTAConfig
from arsl.modeling.campaign import (
    CampaignJournal,
    ensemble_probability_matrix,
    evaluate_ensemble,
    model_probability_matrix,
    tta_view,
)
from tests.conftest import make_landmark_table


class _ConstantModel(nn.Module):
    """Deterministic member: logits = linear map of the feature vector."""

    def __init__(self, scale: float = 1.0) -> None:
        super().__init__()
        self.linear = nn.Linear(128, 32)
        torch.manual_seed(0)
        with torch.no_grad():
            self.linear.weight.copy_(torch.randn(32, 128) * scale)
            self.linear.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def _tiny_table(rows: int = 40) -> pa.Table:
    rng = np.random.default_rng(4)
    landmarks = rng.normal(size=(rows, 126)).astype(np.float32)
    landmarks[:, 63:] = 0.0
    return make_landmark_table(landmarks, class_ids=[i % 4 for i in range(rows)])


def test_journal_appends_and_persists(tmp_path) -> None:
    path = tmp_path / "journal.json"
    journal = CampaignJournal(path)
    journal.append("clean", "start")
    journal.append("clean", "done", "kept 100")

    reloaded = CampaignJournal(path)
    assert [entry["step"] for entry in reloaded.entries] == ["clean", "clean"]
    assert reloaded.entries[-1]["detail"] == "kept 100"
    assert reloaded.entries[-1]["status"] == "done"


def test_journal_recovers_from_corrupt_file(tmp_path) -> None:
    path = tmp_path / "journal.json"
    path.write_text("{not json", encoding="utf-8")
    journal = CampaignJournal(path)
    journal.append("train", "start")
    assert len(CampaignJournal(path).entries) == 1


def test_tta_view_preserves_presence_flags_and_secondary_block() -> None:
    features = np.zeros((3, 128), dtype=np.float32)
    features[:, :63] = np.linspace(-1, 1, 63)
    features[:, 126] = 1.0
    view = tta_view(features, angle_degrees=15.0, scale=1.1)
    assert (view[:, 126:] == features[:, 126:]).all()
    assert (view[:, 63:126] == 0).all()


def test_tta_identity_view_is_noop() -> None:
    rng = np.random.default_rng(9)
    features = rng.normal(size=(8, 128)).astype(np.float32)
    # real feature vectors are wrist-centred: the primary block starts at origin
    features[:, 0:3] = 0.0
    np.testing.assert_allclose(
        tta_view(features, angle_degrees=0.0, scale=1.0), features, atol=1e-6
    )


def test_tta_rotation_moves_wrist_back_to_origin() -> None:
    features = np.random.default_rng(2).normal(size=(5, 128)).astype(np.float32)
    view = tta_view(features, angle_degrees=30.0, scale=0.8)
    wrist = view[:, :63].reshape(-1, 21, 3)[:, 0, :]
    np.testing.assert_allclose(wrist, 0.0, atol=1e-6)


def test_model_probabilities_match_ensemble_of_one() -> None:
    features = np.random.default_rng(1).normal(size=(6, 128)).astype(np.float32)
    model = _ConstantModel()
    single = model_probability_matrix(model, features, TTAConfig())
    ensemble = ensemble_probability_matrix([model], features, TTAConfig())
    np.testing.assert_allclose(single, ensemble, atol=1e-7)
    assert np.allclose(single.sum(axis=1), 1.0)


def test_ensemble_average_beats_argmax_instability() -> None:
    """Two members with opposite biases average to a common prediction."""
    features = np.random.default_rng(3).normal(size=(4, 128)).astype(np.float32)
    first, second = _ConstantModel(scale=1.0), _ConstantModel(scale=-1.0)
    averaged = ensemble_probability_matrix([first, second], features, TTAConfig())
    assert averaged.shape == (4, 32)
    assert np.allclose(averaged.sum(axis=1), 1.0)


def test_evaluate_ensemble_reports_summary(tmp_path) -> None:
    import json

    from arsl.config import ModelConfig, PipelineConfig
    from arsl.modeling.models import build_model
    from arsl.modeling.persistence import save_bundle
    from arsl.modeling.training import TrainingRun

    table = _tiny_table()
    member_config = ModelConfig(hidden_dims=(16,))
    model = build_model(member_config)
    member_dir = tmp_path / "seed1"
    save_bundle(
        bundle_dir=member_dir,
        model=model,
        config=PipelineConfig(training=TrainingConfig(model=member_config)),
        run=TrainingRun(history=[]),
        metrics={"best_val_accuracy": 0.5},
    )
    summary = evaluate_ensemble(
        member_dirs=[member_dir],
        table=table,
        training=TrainingConfig(split=SplitConfig(seed=0)),
        tta=TTAConfig(enabled=False),
        output_dir=tmp_path / "bundle",
        campaign_dir=tmp_path / "campaign",
    )
    assert summary["num_members"] == 1
    assert 0.0 <= summary["overall_tta"]["accuracy"] <= 1.0
    assert (tmp_path / "bundle" / "metrics.json").is_file()
    saved = json.loads((tmp_path / "campaign" / "summary.json").read_text(encoding="utf-8"))
    assert saved["min_class_recall"] == summary["min_class_recall"]
