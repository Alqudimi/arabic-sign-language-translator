"""Hugging Face model/dataset cards generated from real artefact data.

Cards are rebuilt at publish time from ``metrics.json``, the campaign
``summary.json``, the label schema and the source manifests, so the published
numbers always match the artefacts. Historical v1 numbers are kept as a
fallback only while no campaign summary exists.
"""

from __future__ import annotations

import json
from pathlib import Path

from arsl.constants import (
    AUTHOR_EMAIL,
    AUTHOR_NAME,
    CAMPAIGN_DIR,
    CANONICAL_CLASS_ORDER,
    CANONICAL_LABELS,
    CLEANED_LANDMARKS_PATH,
    GITHUB_USERNAME,
    HF_DATASET_REPO_NAME,
    LICENSE_NAME,
    LICENSE_URL,
    MODEL_BUNDLE_DIR,
    PROJECT_URL,
    UNIFIED_LANDMARKS_PATH,
    VERIFIED2_LANDMARKS_PATH,
    VERIFIED4_LANDMARKS_PATH,
    VERIFIED_LANDMARKS_PATH,
)
from arsl.data.sources import all_sources

_FRONT_MATTER_TEMPLATE = """---
license: {license}
language:
  - ar
  - en
library_name: {library}
tags:
  - arabic-sign-language
  - mediapipe
  - landmarks
  - accessibility
  - real-time-translation
datasets:
  - {dataset_id}
metrics:
  - accuracy
  - f1
---"""

#: v1 fallback per-source numbers (pre-campaign benchmark).
_V1_PER_SOURCE: list[tuple[str, int, float]] = [
    ("ASLAD-190K (largest source)", 18_258, 0.9941),
    ("ArSL21L", 1_365, 0.9619),
    ("AASL", 775, 0.9600),
    ("ArASL (64x64 grayscale)", 5_396, 0.9453),
    ("Merged benchmark (headline)", 25_794, 0.9812),
]


def _read_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _metrics_section(metrics: dict) -> str:
    overall = metrics.get("overall", {})
    rows = [
        "| Metric | Value |",
        "| --- | --- |",
        f"| Accuracy | {overall.get('accuracy', 0):.4f} |",
        f"| Macro precision | {overall.get('macro_precision', 0):.4f} |",
        f"| Macro recall | {overall.get('macro_recall', 0):.4f} |",
        f"| Macro F1 | {overall.get('macro_f1', 0):.4f} |",
    ]
    return "\n".join(rows)


def _per_class_table(metrics: dict) -> str:
    rows = ["| Letter | Class | Precision | Recall | F1 |", "| --- | --- | --- | --- | --- |"]
    for entry in metrics.get("per_class", []):
        rows.append(
            f"| {entry['arabic']} | {entry['english']} "
            f"| {entry['precision']:.3f} | {entry['recall']:.3f} | {entry['f1']:.3f} |"
        )
    return "\n".join(rows)


def _per_source_table() -> str:
    """Measured per-source test accuracy of the published ensemble."""
    summary = _read_json(CAMPAIGN_DIR / "summary.json") or {}
    per_source = summary.get("per_source") or {}
    if per_source:
        rows = ["| Evaluated on | Test rows | Accuracy |", "| --- | ---: | ---: |"]
        order = ["aslad", "arsl21l", "aasl", "arasl"]
        names = {
            "aslad": "ASLAD-190K (largest source)",
            "arsl21l": "ArSL21L",
            "aasl": "AASL",
            "arasl": "ArASL (64x64 grayscale)",
        }
        for source in order + [s for s in per_source if s not in order]:
            entry = per_source.get(source)
            if entry:
                rows.append(
                    f"| {names.get(source, source)} | {entry['rows']:,} | {entry['accuracy']:.2%} |"
                )
        total_rows = sum(entry["rows"] for entry in per_source.values())
        total_accuracy = (
            sum(entry["rows"] * entry["accuracy"] for entry in per_source.values()) / total_rows
        )
        rows.append(
            f"| **Merged benchmark (headline)** | **{total_rows:,}** "
            f"| **{total_accuracy:.2%}** |"
        )
        return "\n".join(rows)
    return "\n".join(
        ["| Evaluated on | Test rows | Accuracy |", "| --- | ---: | ---: |"]
        + [
            f"| {name} | {rows:,} | {accuracy:.2%} |"
            if name != "Merged benchmark (headline)"
            else f"| **{name}** | **{rows:,}** | **{accuracy:.2%}** |"
            for name, rows, accuracy in _V1_PER_SOURCE
        ]
    )


def _ensemble_line() -> str:
    """Headline description of the published ensemble."""
    summary = _read_json(CAMPAIGN_DIR / "summary.json") or {}
    members = summary.get("num_members")
    if members:
        return (
            f"an **ensemble of {members} independently trained MLPs** (softmax "
            "averaged) plus deterministic test-time augmentation"
        )
    return (
        "an **ensemble of 3 independently trained MLPs** (softmax averaged) "
        "plus test-time augmentation"
    )


def _min_recall_line() -> str:
    """One-line per-class guarantee status from the live summary."""
    summary = _read_json(CAMPAIGN_DIR / "summary.json") or {}
    if not summary:
        return ""
    recall = summary.get("min_class_recall")
    if recall is None:
        return ""
    classes = summary.get("classes_below_99_recall") or []
    status = "achieved" if not classes else "pending"
    return (
        f"\n**Minimum per-class recall: {recall:.2%}** ({status} - "
        f"{len(classes)} of {len(CANONICAL_CLASS_ORDER)} classes below 99%)\n"
    )


def _ablation_table() -> str:
    """Measured ablation ladder, extended by the campaign when available."""
    rows = [
        "| Configuration | Test accuracy |",
        "| --- | --- |",
        "| Single MLP (v1, 636K params) | 98.12% |",
        "| 3-seed MLP ensemble + TTA (v1 campaign) | 98.12% |",
    ]
    summary = _read_json(CAMPAIGN_DIR / "summary.json") or {}
    if summary.get("overall_plain"):
        rows.append(
            f"| {summary.get('num_members', 'N')}-seed ensemble (plain) "
            f"on cleaned data | {summary['overall_plain']['accuracy']:.2%} |"
        )
    if summary.get("overall_tta"):
        rows.append(
            f"| **{summary.get('num_members', 'N')}-seed ensemble + TTA on "
            f"cleaned data (final)** | **{summary['overall_tta']['accuracy']:.2%}** |"
        )
    return "\n".join(rows)


def build_model_card(username: str) -> str:
    """Markdown card for the model repository."""
    metrics = _read_json(MODEL_BUNDLE_DIR / "metrics.json") or {}
    history = _read_json(MODEL_BUNDLE_DIR / "training_history.json") or []
    best_epoch = max((h.get("epoch", 0) for h in history), default=0)
    summary = _read_json(CAMPAIGN_DIR / "summary.json") or {}
    parameters = 636_192

    sources_table = ["| Dataset | Images | License | Source |", "| --- | --- | --- | --- |"]
    for manifest in all_sources():
        sources_table.append(
            f"| {manifest.name} | {manifest.expected_images:,} "
            f"| {manifest.license_name} | {manifest.homepage} |"
        )

    dataset_note = (
        "cleaned landmark dataset (label noise removed via confident learning; "
        "see the dataset card)"
        if summary
        else "unified landmark dataset (4 sources)"
    )

    return f"""{_FRONT_MATTER_TEMPLATE.format(
        license="mit",
        library="pytorch",
        dataset_id=f"{username}/{HF_DATASET_REPO_NAME}",
    )}

# Arabic Sign Language → Arabic Real-Time Translator

A real-time Arabic Sign Language (ArSL) fingerspelling-to-text model built on
**MediaPipe hand landmarks** and a lightweight PyTorch classifier. It converts
webcam/video frames of Arabic alphabet hand signs into Arabic letters in real
time on CPU-class hardware.

## Publisher

- **Author:** {AUTHOR_NAME}
- **Email:** {AUTHOR_EMAIL}
- **GitHub:** [{GITHUB_USERNAME}](https://github.com/{GITHUB_USERNAME})
- **Project:** {PROJECT_URL}
- **License:** [{LICENSE_NAME}]({LICENSE_URL})

## How it works

1. **Landmarks (MediaPipe):** each frame is processed by the MediaPipe
   HandLandmarker (21 3-D landmarks per hand) with a robust preprocessing
   cascade (replicate padding + bilateral filtering) that rescues tight hand
   crops and noisy low-resolution images (96-99% detection across sources).
2. **Features:** landmarks are made translation/scale invariant, mirrored to
   a canonical right-hand frame, and assembled into a fixed 128-dim vector.
3. **Classifier:** a residual MLP (~636K parameters) predicts one of 32
   Arabic alphabet signs. The published model is {_ensemble_line()}; a
   single-model ONNX graph is included for fast/portable inference.
4. **Real-time:** predictions are temporally smoothed (majority vote) so the
   on-screen text stays stable.

## Results

Evaluated on a stratified, never-seen test split of the {dataset_note}:

{_metrics_section(metrics)}
{_min_recall_line()}
**Per-source test accuracy (ensemble + TTA):**

{_per_source_table()}

**Measured ablation ladder:**

{_ablation_table()}

Best epoch: {int(best_epoch)} | Parameters per member: {parameters:,}

<details>
<summary>Per-class metrics</summary>

{_per_class_table(metrics)}

</details>

## Training data

{chr(10).join(sources_table)}

The training dataset is published at
`{username}/{HF_DATASET_REPO_NAME}`.

## Usage

Single-model fast path (ONNX, no PyTorch needed):

```python
from arsl.inference.predictor import load_predictor

predictor = load_predictor(prefer_onnx=True)
prediction = predictor.predict_from_image(frame_bgr)
print(prediction.letter_ar, prediction.confidence)
```

Multi-seed ensemble path (highest accuracy):

```python
from arsl.modeling.ensemble import MultiSeedMLPEnsemble
from pathlib import Path

ensemble = MultiSeedMLPEnsemble([
    Path("models/ensemble_v2/seed101"),
    Path("models/ensemble_v2/seed202"),
    Path("models/ensemble_v2/seed303"),
])
```

Real-time translation from a webcam (see the GitHub repo):

```bash
uv sync --all-extras && uv run arsl demo --source 0 --onnx
```

## Limitations

- Covers the 32 Arabic alphabet (fingerspelling) signs - not full word or
  sentence-level sign language yet (word-level data such as KArSL is the
  natural next step; the architecture already supports sequence models).
- Model inputs are hand landmarks only; signs that differ only by hand
  location relative to the body are inherently ambiguous for this feature
  set.
- Real-world accuracy depends on camera quality, lighting and framing; the
  preprocessing cascade was tuned for both clean webcam images and tight,
  low-resolution hand crops.
"""


def _current_published_parquet() -> Path | None:
    """The parquet the dataset publisher currently ships, if any."""
    ordered = (
        VERIFIED4_LANDMARKS_PATH,
        VERIFIED2_LANDMARKS_PATH,
        VERIFIED_LANDMARKS_PATH,
        CLEANED_LANDMARKS_PATH,
    )
    for candidate in ordered:
        if candidate.is_file():
            return candidate
    return UNIFIED_LANDMARKS_PATH if UNIFIED_LANDMARKS_PATH.is_file() else None


def _round_table(title: str, report: dict, note: str) -> str:
    """One markdown table describing a cleaning / verification round."""
    return f"""
### {title}

{note}

| Quantity | Value |
| --- | ---: |
| Input rows | {report['total_rows']:,} |
| Kept | {report['kept_rows']:,} |
| Removed | {report['removed_rows']:,} |
| - confident-learning label issues | {report['label_issue_rows']:,} |
| - near-duplicate conflicts | {report['conflict_rows']:,} |
| - essentially-certain wrong labels | {report.get('low_confidence_rows', 0):,} |
"""


def _cleaning_section(published: Path | None) -> str:
    """Audit-trail section for the cleaning rounds behind the published layer."""
    if published is None:
        return ""
    base = published.parent
    reports: list[tuple[str, dict]] = []
    cleaning = _read_json(base / "cleaning_report.json")
    if cleaning:
        reports.append(("Round 1 - confident-learning cleaning", cleaning))
    early_verification = _read_json(base / "verification_report.json")
    if early_verification:
        reports.append(("Round 2 - label verification", early_verification))
    for index in range(3, 9):
        report = _read_json(base / f"verification_round{index}_report.json")
        if report:
            reports.append((f"Round {index} - label verification", report))
    if not reports:
        return ""
    parts = ["\n## Label-noise cleaning and verification\n"]
    notes = {
        1: "Confident learning (Northcutt et al., 2021) over 5-fold "
           "cross-validated XGBoost out-of-sample probabilities plus "
           "near-duplicate conflict detection (cKDTree):",
        2: "Rows whose out-of-sample probability of their own label fell "
           "below 0.05 (essentially-certain wrong labels) were removed. "
           "Split membership is stored as a column and never re-assigned, "
           "so later evaluations stay leak-free without retraining:",
    }
    for title, report in reports:
        index = int(title.split(" ")[1])
        note = notes.get(
            index,
            "The same independent-family cross-validated scorer re-verified "
            "the surviving layer with the 0.05 out-of-sample rule:",
        )
        parts.append(_round_table(title, report, note))
    parts.append(
        "\nRemovals are audited per class, per source and with probabilistic "
        "examples in the report files. Every row keeps its provenance columns.\n"
    )
    return "".join(parts)


def build_dataset_card() -> str:
    """Markdown card for the landmark dataset repository."""
    rows = ["| Class | Arabic | English |", "| --- | --- | --- |"]
    for folder in CANONICAL_CLASS_ORDER:
        arabic, english = CANONICAL_LABELS[folder]
        rows.append(f"| `{folder}` | {arabic} | {english} |")

    sources_table = [
        "| Dataset | Provider | Images | License | Citation |",
        "| --- | --- | --- | --- | --- |",
    ]
    for manifest in all_sources():
        sources_table.append(
            f"| {manifest.name} | {manifest.provider} | {manifest.expected_images:,} "
            f"| {manifest.license_name} | {manifest.citation} |"
        )

    published = _current_published_parquet()
    size_note = (
        f"{published.stat().st_size / 1e6:.1f} MB (parquet)" if published else "n/a"
    )
    cleaning_section = _cleaning_section(published)

    return f"""{_FRONT_MATTER_TEMPLATE.format(
        license="cc-by-sa-4.0",
        library="mediapipe",
        dataset_id="",
    )}

# Arabic Sign Language Landmarks Dataset (unified{", cleaned" if published else ""})

Unified hand-landmark dataset for Arabic sign-language fingerspelling
recognition: **4 public Arabic SL alphabet datasets merged**, with
MediaPipe hand landmarks (2 hands x 21 x (x, y, z) + handedness + scores)
extracted from every image with a robust preprocessing cascade.

- **Size:** {size_note}
- **Classes:** 32 Arabic alphabet signs
- **Schema:** image_id, source, label, width, height, ok, strategy,
  n_hands, landmarks (126 floats), scores (2), handedness, class_id,
  label_ar, label_en

## Publisher

- **Author:** {AUTHOR_NAME}
- **Email:** {AUTHOR_EMAIL}
- **Project:** {PROJECT_URL}

## Class schema

{chr(10).join(rows)}

## Source datasets & licenses

{chr(10).join(sources_table)}

The unified dataset is a derivative work of the sources above; each row
retains its provenance in the `source` column. Respect the original
licenses (CC BY 4.0 / CC BY-SA 4.0) and cite the source papers when using
this data.
{cleaning_section}
## How it was built

```bash
arsl download --source all
arsl extract --source all --workers 2
arsl build-dataset
arsl clean-data
```

Extraction pipeline: `arsl.data.landmarks` (MediaPipe HandLandmarker,
IMAGE mode, confidence 0.1, cascade of raw / replicate-padded /
bilateral-denoised variants, 2 worker processes). Cleaning pipeline:
`arsl.data.cleaning`.
"""
