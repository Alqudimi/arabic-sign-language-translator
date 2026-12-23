"""Evaluate the union ensemble (v2 members + v3 members) on the verified split."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq

from arsl.config import CampaignConfig
from arsl.constants import ENSEMBLE_MEMBER_DIRNAME
from arsl.modeling.campaign import evaluate_ensemble

VERIFIED = Path("data/processed/verified_landmarks.parquet")


def main() -> None:
    table = pq.read_table(VERIFIED)
    config = CampaignConfig()
    member_dirs = [
        Path(f"models/{variant}/{ENSEMBLE_MEMBER_DIRNAME.format(seed)}")
        for variant in ("ensemble_v2", "ensemble_v3")
        for seed in config.seeds
    ]
    member_dirs = [path for path in member_dirs if (path / "model.pt").is_file()]

    summary = evaluate_ensemble(
        member_dirs=member_dirs,
        table=table,
        training=config.training,
        tta=config.tta,
    )
    print(json.dumps({
        "members": summary["num_members"],
        "plain": summary["overall_plain"]["accuracy"],
        "tta": summary["overall_tta"]["accuracy"],
        "calibrated": summary["overall_calibrated"]["accuracy"],
        "min_class_recall": summary["min_class_recall"],
        "below99": summary["classes_below_99_recall"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
