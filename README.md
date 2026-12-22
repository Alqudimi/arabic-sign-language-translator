<div dir="rtl">

# مترجم لغة الإشارة العربية في الوقت الفعلي | Arabic Sign Language → Arabic

**ترجمة فورية من لغة الإشارة العربية (أحرف الأبجدية) إلى نص عربي**، مبنية على استخراج إحداثيات اليد بـ **MediaPipe** وتصنيفها بشبكة عصبية عميقة خفيفة وسريعة — تعمل على معالج عادي بدون GPU.

مُطوِّر: **Abdulaziz Mohammed Alqudimi** — abodx1234freey@gmail.com

</div>

> **الروابط | Links**
> - Landmark dataset (258K rows): https://huggingface.co/datasets/eng7mi/arabic-sign-language-landmarks-dataset
> - Trained model: https://huggingface.co/eng7mi/arabic-sign-language-translator
> - Source code: https://github.com/Alqudimi/arabic-sign-language-translator

---

## How it works | كيف يعمل

```
Webcam frame
    │
    ▼
┌──────────────────────────┐   MediaPipe HandLandmarker
│ Hand landmark detection  │   21 3-D landmarks per hand
│ (with a robust cascade:  │   raw → replicate-pad →
│  bilateral denoising)    │   bilateral-denoise → upscale
└────────────┬─────────────┘
             ▼
┌──────────────────────────┐   translation / scale invariant,
│ Feature normalisation    │   mirrored to a canonical frame
│ (128-dim vector)         │   (left and right hands unify)
└────────────┬─────────────┘
             ▼
┌──────────────────────────┐   residual MLP (PyTorch / ONNX)
│ Classifier               │   32 Arabic alphabet signs
└────────────┬─────────────┘
             ▼
┌──────────────────────────┐   majority vote over a sliding
│ Temporal smoothing       │   window → stable on-screen text
└────────────┬─────────────┘
             ▼
     Arabic letter + confidence
```

لماذا الإحداثيات (landmarks) بدلًا من الصور مباشرة؟ لأن النموذج يتدرب على **هندسة اليد فقط** (63 نقطة مُطبَّعة) فيصغر حجمه ألف مرة، ويسرع الاستدلال حتى يعمل فعلًا في الوقت الفعلي على معالجات عادية، ويصبح أكثر مقاومة لاختلاف الإضاءة والخلفيات وألوان البشرة.

## Results | النتائج

Evaluated on a stratified, never-seen test split of the unified 4-source
landmark dataset (257,879 images, 32 classes, seed 42):

| Metric | Value |
| --- | --- |
| **Overall test accuracy (3-seed ensemble + TTA)** | **98.12%** |
| Macro F1 | 98.14% |
| Per-class recall | min 96.6% / mean 98.1% / max 99.6% |
| ASLAD-190K subset accuracy | **99.41%** |
| Parameters per member | 2.45M |
| Inference speed (ONNX, CPU) | < 1 ms per frame |

Per-source test accuracy: ASLAD **99.41%** · ArSL21L 96.19% · AASL 96.00% ·
ArASL 94.53%. The merged-benchmark ceiling below 99% is dominated by ArASL
(64x64 grayscale crops → intrinsically noisy landmarks); every attempted
lever is documented as an ablation in the model card (XGBoost voting,
geometric feature enrichment, multi-seed ensembling, TTA).

## Training data | بيانات التدريب

أربعة داتاسيتات عامة موحَّدة في مخطط واحد (32 فئة، نفس التسميات)، بإجمالي **~266,000 صورة** من أكثر من **290 لغوِمًا**:

| Dataset | Images | Signers | License | Reference |
| --- | ---: | ---: | --- | --- |
| ArASL (ArSL2018) | 54,049 | 40 | CC BY 4.0 | [Latif et al., 2019](https://doi.org/10.1016/j.dib.2019.103777) |
| ArSL21L | 14,202 | 50 | research use | [Shih et al., 2022](https://huggingface.co/datasets/arbml/ArSL21L) |
| AASL (RGB-ArSL) | 7,857 | 200+ | CC BY-SA 4.0 | [Al-Barham et al., 2023](https://arxiv.org/abs/2301.11932) |
| ASLAD-190K | 190,000 | 2 | CC BY-SA 4.0 | [Boulesnane et al., 2024](https://data.mendeley.com/datasets/2fgpn5dwgc/2) |

الطبقة الموحّدة (landmarks) منشورة على Hugging Face — انظر الروابط أدناه.

## Installation | التثبيت

المتطلبات: Python 3.11–3.12 و [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/Alqudimi/arabic-sign-language-translator.git
cd arabic-sign-language-translator
uv sync --all-extras
```

انسخ `.env.example` إلى `.env` وضع مفاتيحك الخاصة (Hugging Face / GitHub / Kaggle) إن أردت إعادة بناء البيانات أو النشر — **لا ترفع ملف `.env` أبدًا**.

## Usage | الاستخدام

```bash
# 1) Download the source datasets (~9 GB)
arsl download --source all

# 2) Extract MediaPipe hand landmarks (parallel, checkpointed)
arsl extract --source all --workers 2

# 3) Merge everything into one unified dataset
arsl build-dataset

# 4) Train the classifier
arsl train

# 5) Evaluate on the held-out test split
arsl evaluate

# 6) Real-time translation from the webcam
arsl demo --source 0 --onnx
```

سطر واحد للتشغيل الكامل عبر `make`: `make download extract build-dataset train`.

**ترجمة فيديو بدل الكاميرا:** `arsl demo --source video.mp4 --output annotated.mp4`

<div dir="rtl">

## بنية المشروع

</div>

```
src/arsl/
├── constants.py        # class schema (32 signs), paths, publisher identity
├── config.py           # typed, frozen, YAML-serialisable configuration
├── env.py              # secure credential loading (never logged)
├── runtime.py          # headless-system library preloading
├── data/
│   ├── sources.py      # dataset registry (provenance, licenses, citations)
│   ├── downloaders.py  # Kaggle / Hugging Face streaming downloads
│   ├── ingest.py       # per-source physical layout -> payload stream
│   ├── landmarks.py    # MediaPipe extraction + preprocessing cascade
│   ├── features.py     # normalisation, mirroring, augmentation
│   └── unify.py        # canonical class schema + unified dataset build
├── modeling/
│   ├── datasets.py     # torch datasets + stratified splits
│   ├── models.py       # model registry (MLP today, more tomorrow)
│   ├── training.py     # trainer: early stopping, schedules, history
│   ├── evaluation.py   # metrics, per-class report, confusion figure
│   ├── persistence.py  # bundle save/load + ONNX export
│   └── train_pipeline.py  # end-to-end orchestration
├── inference/
│   ├── predictor.py    # frame -> Arabic letter (Torch or ONNX)
│   ├── smoothing.py    # temporal stabilisation
│   └── realtime.py     # webcam/video loop with overlay rendering
├── publishing/
│   ├── secret_scanner.py  # blocks any upload containing credentials
│   ├── cards.py        # Hugging Face model/dataset cards (live metrics)
│   ├── hf_publisher.py # dataset + model repositories
│   └── github_publisher.py  # repo + tree/commit publishing via API
└── cli.py              # `arsl` command-line interface
```

## Extending | التوسعة

- **Add a dataset:** register a manifest in `data/sources.py` + a layout in
  `data/ingest.py`. Nothing else changes.
- **Add a model:** implement it in `modeling/models.py`, register in
  `MODEL_REGISTRY`, pass `--model` config. Trainer and exporter stay generic.
- **Add a language:** the class schema in `constants.py` is data-driven.
- **Sequence models (words/sentences):** `modeling/datasets.py` exposes the
  raw landmark table; sequence datasets plug in beside the current split.

## Publications | المنشورات

- Model & dataset on Hugging Face: linked at the top of this file.
- Source code: this repository.

## License | الرخصة

- Code: **MIT** (see [LICENSE](LICENSE)).
- Landmark dataset: derivative of the four sources above; each row keeps its
  provenance (`source` column). Respect the original CC BY / CC BY-SA
  licenses and cite the source papers.
- MediaPipe models: Apache 2.0 (Google).

## Citation | الاقتباس

```bibtex
@software{alqudimi_arsl_translator,
  author  = {Abdulaziz Mohammed Alqudimi},
  title   = {Arabic Sign Language Translator},
  year    = {2026},
  url     = {https://github.com/Alqudimi/arabic-sign-language-translator},
}
```

Please also cite the four source datasets listed above.

<div dir="rtl">

## المساهمة والصيانة

الكود مكتوب بمعايير Clean Code كاملة: أنواع صريحة (type hints)، دوال قصيرة مفردة المسؤولية، فئات بيانات مُجمَّدة للتهيئة، معالجة أخطاء مفهومة عبر شجرة استثناءات مخصصة، اختبارات وحدة لكل وحدة حرجة (`make test`)، وفحص lint صارم (`make lint`) يعمل في CI تلقائيًا عند كل push. البنية طبقية (data / modeling / inference / publishing) بحيث يمكن تعديل أي طبقة دون لمس البقية.

</div>
