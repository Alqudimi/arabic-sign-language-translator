"""Model registry and architectures for landmark classification.

New architectures plug in via the registry - the trainer, persistence layer
and inference code all stay architecture-agnostic.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn

from arsl.config import ModelConfig
from arsl.constants import NUM_CLASSES
from arsl.data.features import FEATURE_VECTOR_SIZE
from arsl.exceptions import UnknownModelError

_ACTIVATIONS: dict[str, Callable[[], nn.Module]] = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "tanh": nn.Tanh,
}


class MLPBlock(nn.Module):
    """Linear -> normalisation -> activation -> dropout."""

    def __init__(
        self, in_features: int, out_features: int, activation: str, dropout: float
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, out_features),
            nn.BatchNorm1d(out_features),
            _ACTIVATIONS[activation](),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LandmarkMLP(nn.Module):
    """Feed-forward classifier over normalised hand-landmark features.

    Residual connections around hidden blocks keep gradients healthy on the
    small feature vectors while remaining a few hundred KB in size - ideal
    for real-time CPU inference and ONNX export.
    """

    def __init__(
        self,
        in_features: int = FEATURE_VECTOR_SIZE,
        num_classes: int = NUM_CLASSES,
        hidden_dims: tuple[int, ...] = (256, 512, 512, 256),
        dropout: float = 0.15,
        activation: str = "silu",
    ) -> None:
        super().__init__()
        if not hidden_dims:
            raise ValueError("hidden_dims must contain at least one layer")
        self.input = nn.Linear(in_features, hidden_dims[0])
        self.input_norm = nn.BatchNorm1d(hidden_dims[0])
        self.input_act = _ACTIVATIONS[activation]()

        blocks = []
        dims = (hidden_dims[0], *hidden_dims)
        for i in range(1, len(dims)):
            blocks.append(MLPBlock(dims[i - 1], dims[i], activation, dropout))
        self.blocks = nn.ModuleList(blocks)

        self.classifier = nn.Linear(hidden_dims[-1], num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.input_act(self.input_norm(self.input(x)))
        for block in self.blocks:
            block_out = block(hidden)
            # Residual connection only when the width is unchanged; width
            # transitions are plain feed-forward.
            hidden = hidden + block_out if block_out.shape == hidden.shape else block_out
        return self.classifier(hidden)


def build_model(config: ModelConfig, num_classes: int = NUM_CLASSES) -> nn.Module:
    """Instantiate a model from the registry by name.

    Raises:
        UnknownModelError: If ``config.name`` is not registered.
    """
    if config.name != "mlp":
        raise UnknownModelError(
            f"Unknown model '{config.name}'. Registered models: {', '.join(MODEL_REGISTRY)}"
        )
    return LandmarkMLP(
        num_classes=num_classes,
        hidden_dims=tuple(config.hidden_dims),
        dropout=config.dropout,
        activation=config.activation,
    )


#: Names accepted by :func:`build_model`.
MODEL_REGISTRY: tuple[str, ...] = ("mlp",)


@torch.no_grad()
def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
