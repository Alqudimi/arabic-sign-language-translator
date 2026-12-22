"""Tests for the model architecture and persistence round-trip."""

from __future__ import annotations

import pytest
import torch

from arsl.config import ModelConfig
from arsl.constants import NUM_CLASSES
from arsl.data.features import FEATURE_VECTOR_SIZE
from arsl.exceptions import UnknownModelError
from arsl.modeling.models import LandmarkMLP, build_model, count_parameters


def test_model_forward_shape():
    model = build_model(ModelConfig())
    batch = torch.randn(8, FEATURE_VECTOR_SIZE)
    logits = model(batch)
    assert logits.shape == (8, NUM_CLASSES)


def test_model_forward_eval_mode_single_sample():
    model = build_model(ModelConfig()).eval()
    with torch.inference_mode():
        logits = model(torch.randn(1, FEATURE_VECTOR_SIZE))
    assert logits.shape == (1, NUM_CLASSES)


def test_model_rejects_empty_hidden_dims():
    with pytest.raises(ValueError):
        LandmarkMLP(hidden_dims=())


def test_unknown_model_name_raises():
    with pytest.raises(UnknownModelError):
        build_model(ModelConfig(name="does-not-exist"))


def test_parameter_count_is_reasonable():
    model = build_model(ModelConfig())
    parameters = count_parameters(model)
    assert 50_000 < parameters < 5_000_000


def test_training_step_reduces_loss_on_toy_data():
    """A linearly separable toy problem must be learned quickly."""
    torch.manual_seed(0)
    model = build_model(ModelConfig(hidden_dims=(64, 64)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    criterion = torch.nn.CrossEntropyLoss()

    features = torch.randn(256, FEATURE_VECTOR_SIZE)
    labels = (features[:, 0] > 0).long()

    first_loss = None
    last_loss = None
    model.train()
    for _ in range(60):
        optimizer.zero_grad()
        loss = criterion(model(features), labels)
        loss.backward()
        optimizer.step()
        first_loss = loss.item() if first_loss is None else first_loss
        last_loss = loss.item()
    assert last_loss < first_loss * 0.5
