"""Evaluate the trained ensemble on the round-2 verified test split."""

from __future__ import annotations

import json

import pyarrow.parquet as pq

from arsl.config import CampaignConfig
from arsl.constants import ENSEMBLE_DIR, ENSEMBLE_MEMBER_DIRNAME
from arsl.modeling.campaign import evaluate_ensemble

VERIFIED = "data/processed/verified_landmarks.parquet"


def main() -> None:
    table = pq.read_table(VERIFIED)
    config = CampaignConfig()
    member_dirs = [ENSEMBLE_DIR / ENSEMBLE_MEMBER_DIRNAME.format(s) for s in config.seeds]
    summary = evaluate_ensemble(
        member_dirs=member_dirs,
        table=table,
        training=config.training,
        tta=config.tta,
    )
    print(json.dumps({
        "plain": summary["overall_plain"]["accuracy"],
        "tta": summary["overall_tta"]["accuracy"],
        "calibrated": summary["overall_calibrated"]["accuracy"],
        "min_class_recall": summary["min_class_recall"],
        "below99": summary["classes_below_99_recall"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
