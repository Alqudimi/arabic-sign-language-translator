"""Training loop with early stopping, LR schedule and metric tracking."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from arsl.config import TrainingConfig
from arsl.logging_utils import get_logger
from arsl.modeling.models import count_parameters

logger = get_logger(__name__)


@dataclass(slots=True)
class EpochMetrics:
    """Aggregated metrics for one epoch."""

    loss: float = 0.0
    accuracy: float = 0.0

    def better_than(self, other: EpochMetrics) -> bool:
        return self.accuracy > other.accuracy


@dataclass(slots=True)
class TrainingRun:
    """Outcome of a finished training run."""

    best_epoch: int = 0
    best_val_accuracy: float = 0.0
    best_val_loss: float = float("inf")
    history: list[dict[str, float]] = field(default_factory=list)
    seconds: float = 0.0
    parameters: int = 0


class Trainer:
    """Supervised trainer for landmark classifiers.

    Handles: AdamW + cosine schedule, label smoothing, early stopping on
    validation accuracy, best-state checkpointing, and a compact history log.
    """

    def __init__(self, model: nn.Module, config: TrainingConfig) -> None:
        self._model = model
        self._config = config
        self._optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.optimizer.learning_rate,
            weight_decay=config.optimizer.weight_decay,
        )
        self._criterion = nn.CrossEntropyLoss(label_smoothing=config.optimizer.label_smoothing)
        self._scheduler: torch.optim.lr_scheduler.LRScheduler | None = None

    def _init_scheduler(self, steps_per_epoch: int) -> None:
        self._scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self._optimizer,
            T_0=max(1, steps_per_epoch * self._config.optimizer.early_stopping_patience // 2),
        )

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        checkpoint_path: Path | None = None,
    ) -> TrainingRun:
        """Train the model, restoring the best validation state at the end."""
        run = TrainingRun(parameters=count_parameters(self._model))
        best_state = None
        epochs_without_improvement = 0
        started = time.time()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model.to(device)
        self._init_scheduler(len(train_loader))

        for epoch in range(1, self._config.optimizer.epochs + 1):
            train_metrics = self._run_epoch(train_loader, device, train=True)
            val_metrics = self._run_epoch(val_loader, device, train=False)
            if self._scheduler is not None:
                self._scheduler.step()

            run.history.append(
                {
                    "epoch": float(epoch),
                    "train_loss": train_metrics.loss,
                    "train_accuracy": train_metrics.accuracy,
                    "val_loss": val_metrics.loss,
                    "val_accuracy": val_metrics.accuracy,
                }
            )
            improved = val_metrics.accuracy > run.best_val_accuracy
            if improved:
                run.best_val_accuracy = val_metrics.accuracy
                run.best_val_loss = val_metrics.loss
                run.best_epoch = epoch
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in self._model.state_dict().items()
                }
                if checkpoint_path is not None:
                    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(best_state, checkpoint_path)
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            patience = self._config.optimizer.early_stopping_patience
            if epoch % 10 == 0 or improved or epochs_without_improvement >= patience:
                logger.info(
                    "epoch %3d | train loss %.4f acc %.4f | val loss %.4f acc %.4f%s",
                    epoch,
                    train_metrics.loss,
                    train_metrics.accuracy,
                    val_metrics.loss,
                    val_metrics.accuracy,
                    " *" if improved else "",
                )

            if epochs_without_improvement >= self._config.optimizer.early_stopping_patience:
                logger.info("Early stopping at epoch %d (best %d, val acc %.4f)",
                            epoch, run.best_epoch, run.best_val_accuracy)
                break

        if best_state is not None:
            self._model.load_state_dict(best_state)
        run.seconds = time.time() - started
        logger.info(
            "Training done in %.0fs | best val acc %.4f @ epoch %d | %d params",
            run.seconds,
            run.best_val_accuracy,
            run.best_epoch,
            run.parameters,
        )
        return run

    def _run_epoch(
        self, loader: DataLoader, device: torch.device, train: bool
    ) -> EpochMetrics:
        self._model.train(train)
        losses: list[float] = []
        correct = 0
        total = 0
        for features, labels in loader:
            features = features.to(device)
            labels = labels.to(device)
            with torch.set_grad_enabled(train):
                logits = self._model(features)
                loss = self._criterion(logits, labels)
            if train:
                self._optimizer.zero_grad()
                loss.backward()
                self._optimizer.step()
            losses.append(float(loss.item()))
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += labels.numel()
        return EpochMetrics(
            loss=float(np.mean(losses)) if losses else 0.0,
            accuracy=correct / max(total, 1),
        )


@torch.no_grad()
def predict_logits(model: nn.Module, features: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    """Run batched inference, returning logits as a numpy array."""
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    outputs = []
    for start in range(0, len(features), batch_size):
        batch = torch.as_tensor(
            features[start : start + batch_size], dtype=torch.float32, device=device
        )
        outputs.append(model(batch).cpu().numpy())
    return np.concatenate(outputs) if outputs else np.empty((0, 0))
