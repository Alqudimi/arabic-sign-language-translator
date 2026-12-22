"""Benchmark: seconds per epoch for the campaign MLP on the real dataset."""

from __future__ import annotations

import time
from dataclasses import replace

import pyarrow.parquet as pq

from arsl.config import CampaignConfig, OptimizerConfig
from arsl.constants import ENSEMBLE_DIR
from arsl.modeling.campaign import train_ensemble_member


def main() -> None:
    table = pq.read_table("data/processed/unified_landmarks.parquet")
    config = CampaignConfig()
    training = replace(
        config.training,
        optimizer=OptimizerConfig(epochs=3, early_stopping_patience=3),
    )
    started = time.time()
    train_ensemble_member(
        member_dir=ENSEMBLE_DIR / "bench",
        seed=1,
        training=training,
        table=table,
    )
    elapsed = time.time() - started
    print(f"3 epochs in {elapsed:.0f}s -> {elapsed / 3:.1f}s per epoch (incl. setup)")


if __name__ == "__main__":
    main()
