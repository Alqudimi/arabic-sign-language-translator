"""Command-line interface: one entry point, focused subcommands.

Examples::

    arsl check-env
    arsl download --source all
    arsl extract --source all --workers 2
    arsl build-dataset
    arsl train
    arsl evaluate
    arsl demo --source webcam
    arsl publish-hf
    arsl publish-gh
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from arsl.constants import (
    MODEL_BUNDLE_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
)
from arsl.logging_utils import get_logger

logger = get_logger("cli")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="arsl",
        description="Real-time Arabic Sign Language to Arabic text translation.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("check-env", help="Validate API credentials (never prints them).")

    download = subparsers.add_parser("download", help="Download raw datasets.")
    download.add_argument("--source", default="all", help="Source id or 'all'.")
    download.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)

    extract = subparsers.add_parser("extract", help="Extract MediaPipe landmarks.")
    extract.add_argument("--source", default="all", help="Source id or 'all'.")
    extract.add_argument("--workers", type=int, default=2)
    extract.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    extract.add_argument("--output-dir", type=Path, default=PROCESSED_DATA_DIR / "landmarks")

    subparsers.add_parser("build-dataset", help="Unify per-source landmarks into one dataset.")

    clean = subparsers.add_parser(
        "clean-data", help="Remove label noise (confident learning + shape conflicts)."
    )
    clean.add_argument(
        "--keep-report", action="store_true",
        help="Only print the existing cleaning report; no re-run.",
    )

    campaign = subparsers.add_parser(
        "campaign", help="Run the improvement campaign (clean -> ensemble -> publish)."
    )
    campaign.add_argument(
        "--dataset",
        choices=["verified4", "verified2", "verified", "cleaned", "unified"],
        default="verified4",
        help="Dataset variant to train on (default: verified4).",
    )
    campaign.add_argument(
        "--ensemble-dir", type=Path, default=None,
        help="Directory for ensemble members (default: per-variant directory).",
    )
    campaign.add_argument(
        "--no-publish", action="store_true",
        help="Disable milestone publishing to Hugging Face.",
    )
    campaign.add_argument(
        "--seeds", type=str, default=None,
        help="Comma-separated ensemble member seeds.",
    )

    train = subparsers.add_parser("train", help="Train the landmark classifier.")
    train.add_argument("--bundle-dir", type=Path, default=MODEL_BUNDLE_DIR)

    evaluate = subparsers.add_parser("evaluate", help="Evaluate the trained model.")
    evaluate.add_argument("--bundle-dir", type=Path, default=MODEL_BUNDLE_DIR)
    evaluate.add_argument("--split", choices=["val", "test"], default="test")

    demo = subparsers.add_parser("demo", help="Run real-time translation.")
    demo.add_argument("--source", default="0", help="Camera index or video/image file.")
    demo.add_argument("--output", type=Path, default=None)
    demo.add_argument("--max-frames", type=int, default=None)
    demo.add_argument("--onnx", action="store_true", help="Use the ONNX graph.")

    publish_hf = subparsers.add_parser(
        "publish-hf", help="Publish dataset + model to Hugging Face."
    )
    publish_hf.add_argument("--model-only", action="store_true")
    publish_hf.add_argument("--dataset-only", action="store_true")

    subparsers.add_parser("publish-gh", help="Publish the code repository to GitHub.")

    return parser.parse_args(argv)


def _resolve_sources(source: str) -> list[str]:
    from arsl.data.sources import all_sources

    if source == "all":
        return [manifest.source_id for manifest in all_sources()]
    return [item.strip() for item in source.split(",") if item.strip()]


def _command_check_env() -> int:
    from arsl.env import credential_status

    status = credential_status()
    for name, available in status.items():
        logger.info("credential %-12s : %s", name, "OK" if available else "MISSING")
    if not all(status.values()):
        logger.warning("Some credentials are missing - remote operations will fail.")
        return 1
    logger.info("All credentials available.")
    return 0


def _command_download(args: argparse.Namespace) -> int:
    from arsl.data.downloaders import download_source
    from arsl.data.sources import get_source

    for source_id in _resolve_sources(args.source):
        manifest = get_source(source_id)
        logger.info("Downloading %s (%s)...", manifest.name, source_id)
        download_source(manifest, args.raw_dir)
    return 0


def _command_extract(args: argparse.Namespace) -> int:
    from arsl.config import ExtractionConfig
    from arsl.constants import DATA_DIR
    from arsl.data.ingest import build_payload_provider
    from arsl.data.landmarks import run_extraction

    config = ExtractionConfig(workers=args.workers)
    model_path = DATA_DIR / "assets" / "hand_landmarker.task"
    for source_id in _resolve_sources(args.source):
        _, payloads = build_payload_provider(source_id, args.raw_dir)
        run_extraction(
            payloads=payloads,
            output_dir=args.output_dir,
            model_path=model_path,
            config=config,
            source=source_id,
        )
    return 0


def _command_build_dataset() -> int:
    from arsl.data.unify import build_unified_dataset

    source_parquets = sorted((PROCESSED_DATA_DIR / "landmarks").glob("*.parquet"))
    path = build_unified_dataset(source_parquets)
    logger.info("Unified dataset ready at %s", path)
    return 0


def _command_clean_data(args: argparse.Namespace) -> int:
    import json

    from arsl.constants import CLEANING_REPORT_PATH
    from arsl.data.cleaning import build_cleaned_dataset

    if args.keep_report:
        logger.info("%s", CLEANING_REPORT_PATH.read_text(encoding="utf-8"))
        return 0
    report = build_cleaned_dataset()
    logger.info(
        "Cleaning report: kept=%d removed=%d (report: %s)",
        report.kept_rows, report.removed_rows, CLEANING_REPORT_PATH,
    )
    print(json.dumps({
        "kept_rows": report.kept_rows,
        "removed_rows": report.removed_rows,
        "label_issue_rows": report.label_issue_rows,
        "conflict_rows": report.conflict_rows,
    }, indent=2))
    return 0


def _command_campaign(args: argparse.Namespace) -> int:
    import json

    from arsl.config import CampaignConfig
    from arsl.modeling.campaign import run_campaign

    seeds = tuple(int(s) for s in args.seeds.split(",")) if args.seeds else None
    config = CampaignConfig(
        seeds=seeds or CampaignConfig().seeds,
        dataset=args.dataset,
        ensemble_dir=args.ensemble_dir or CampaignConfig().ensemble_dir,
        publish_milestones=not args.no_publish,
    )
    summary = run_campaign(config)
    print(json.dumps(
        {
            "test_accuracy": summary["overall_calibrated"]["accuracy"],
            "min_class_recall": summary["min_class_recall"],
            "classes_below_99_recall": summary["classes_below_99_recall"],
        },
        ensure_ascii=False,
        indent=2,
    ))
    return 0


def _command_train(args: argparse.Namespace) -> int:
    from arsl.modeling.train_pipeline import train_model

    train_model(bundle_dir=args.bundle_dir)
    return 0


def _command_evaluate(args: argparse.Namespace) -> int:
    from arsl.modeling.train_pipeline import evaluate_model

    evaluate_model(bundle_dir=args.bundle_dir, split=args.split)
    return 0


def _command_demo(args: argparse.Namespace) -> int:
    from arsl.config import SmoothingConfig
    from arsl.constants import MODEL_BUNDLE_DIR
    from arsl.inference.predictor import load_predictor
    from arsl.inference.realtime import run_realtime_translation

    predictor = load_predictor(MODEL_BUNDLE_DIR, prefer_onnx=args.onnx)
    source = int(args.source) if args.source.isdigit() else args.source
    summary = run_realtime_translation(
        predictor=predictor,
        smoothing_config=SmoothingConfig(),
        source=source,
        output_video=args.output,
        max_frames=args.max_frames,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _command_publish_hf(args: argparse.Namespace) -> int:
    from arsl.publishing.hf_publisher import publish_all

    publish_all(model=not args.dataset_only, dataset=not args.model_only)
    return 0


def _command_publish_gh(args: argparse.Namespace) -> int:  # uniform handler signature
    from arsl.publishing.github_publisher import publish_repository

    publish_repository()
    return 0


_COMMANDS = {
    "check-env": _command_check_env,
    "download": _command_download,
    "extract": _command_extract,
    "build-dataset": _command_build_dataset,
    "clean-data": _command_clean_data,
    "campaign": _command_campaign,
    "train": _command_train,
    "evaluate": _command_evaluate,
    "demo": _command_demo,
    "publish-hf": _command_publish_hf,
    "publish-gh": _command_publish_gh,
}


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = _parse_args(argv)
    handler = _COMMANDS[args.command]
    try:
        return handler(args)
    except KeyboardInterrupt:
        logger.info("Interrupted.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
