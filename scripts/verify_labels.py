"""Round-2 label verification: assign persistent splits, then prune
essentially-certain wrong labels from the already-cleaned table.

Keeps every survivor's split membership unchanged, so the trained ensemble
stays leak-free on the verified test rows without retraining.
"""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq

from arsl.config import CleaningConfig, SplitConfig
from arsl.constants import PROCESSED_DATA_DIR
from arsl.data.cleaning import build_cleaned_dataset
from arsl.modeling.datasets import assign_split_column

CLEANED = Path("data/processed/cleaned_landmarks.parquet")
VERIFIED = Path("data/processed/verified_landmarks.parquet")
REPORT = Path("data/processed/verification_report.json")
PROBS_CACHE = Path("data/processed/verified_cv_probs.npy")


def main() -> None:
    table = pq.read_table(CLEANED)
    if "split" not in table.column_names:
        table = assign_split_column(table, SplitConfig())
        pq.write_table(table, CLEANED)
        print(f"split column assigned on {CLEANED} (membership unchanged)")
    else:
        print("split column already present")

    config = CleaningConfig(
        n_folds=5,
        n_estimators=200,
        max_depth=7,
        learning_rate=0.25,
        low_confidence_threshold=0.05,
    )
    report = build_cleaned_dataset(
        table=table,
        config=config,
        unified_path=CLEANED,
        output_path=VERIFIED,
        report_path=REPORT,
        pred_probs_cache=PROBS_CACHE,
    )
    print(
        f"verified: kept {report.kept_rows}/{report.total_rows} "
        f"(removed {report.removed_rows}; low-confidence {report.low_confidence_rows})"
    )


if __name__ == "__main__":
    main()
