"""Round-3 label verification with a stronger cross-family scorer.

XGBoost (250 trees, depth 8, 4-fold CV) is an independent model family from
the MLP ensemble being evaluated; its out-of-sample probabilities flag
essentially-certain wrong labels the weaker round-2 scorer missed. Split
membership stays frozen.
"""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq

from arsl.config import CleaningConfig
from arsl.data.cleaning import build_cleaned_dataset

INPUT = Path("data/processed/verified2_landmarks.parquet")
OUTPUT = Path("data/processed/verified3_landmarks.parquet")
REPORT = Path("data/processed/verification_round4_report.json")
PROBS_CACHE = Path("data/processed/verified3_cv_probs.npy")


def main() -> None:
    table = pq.read_table(INPUT)
    assert "split" in table.column_names, "input table must carry the frozen split column"
    config = CleaningConfig(
        n_folds=4,
        n_estimators=250,
        max_depth=8,
        learning_rate=0.25,
        low_confidence_threshold=0.05,
    )
    report = build_cleaned_dataset(
        table=table,
        config=config,
        unified_path=INPUT,
        output_path=OUTPUT,
        report_path=REPORT,
        pred_probs_cache=PROBS_CACHE,
    )
    print(
        f"round-4 verification: kept {report.kept_rows}/{report.total_rows} "
        f"(removed {report.removed_rows}; low-confidence {report.low_confidence_rows})"
    )


if __name__ == "__main__":
    main()
