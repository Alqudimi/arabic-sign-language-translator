"""Project-wide constants: publisher identity, repository names and directory layout.

This module is intentionally dependency-free (stdlib only) so that any part of
the package can import it without side effects.
"""

from __future__ import annotations

from pathlib import Path

# --- Publisher / author identity -------------------------------------------------
AUTHOR_NAME = "Abdulaziz Mohammed Alqudimi"
AUTHOR_EMAIL = "abodx1234freey@gmail.com"
GITHUB_USERNAME = "Alqudimi"
GITHUB_REPO_NAME = "arabic-sign-language-translator"

# Hugging Face identity is resolved at runtime from the token (see arsl.env),
# because the Hub username is a property of the provided credential, not code.
HF_MODEL_REPO_NAME = "arabic-sign-language-translator"
HF_DATASET_REPO_NAME = "arabic-sign-language-landmarks-dataset"

PROJECT_URL = f"https://github.com/{GITHUB_USERNAME}/{GITHUB_REPO_NAME}"
LICENSE_NAME = "MIT"
LICENSE_URL = "https://opensource.org/licenses/MIT"

# --- Directory layout -------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

UNIFIED_LANDMARKS_PATH = PROCESSED_DATA_DIR / "unified_landmarks.parquet"
CLEANED_LANDMARKS_PATH = PROCESSED_DATA_DIR / "cleaned_landmarks.parquet"
VERIFIED_LANDMARKS_PATH = PROCESSED_DATA_DIR / "verified_landmarks.parquet"
VERIFIED2_LANDMARKS_PATH = PROCESSED_DATA_DIR / "verified2_landmarks.parquet"
VERIFIED4_LANDMARKS_PATH = PROCESSED_DATA_DIR / "verified4_landmarks.parquet"
CLEANING_REPORT_PATH = PROCESSED_DATA_DIR / "cleaning_report.json"
LABEL_MAPPING_PATH = PROCESSED_DATA_DIR / "label_mappings.json"
MODEL_BUNDLE_DIR = MODELS_DIR / "bundle"
ENSEMBLE_DIR = MODELS_DIR / "ensemble_v2"
CAMPAIGN_DIR = OUTPUTS_DIR / "campaign"
CAMPAIGN_JOURNAL_PATH = CAMPAIGN_DIR / "campaign_journal.json"
ONNX_MODEL_PATH = MODEL_BUNDLE_DIR / "model.onnx"

# --- Landmark geometry ------------------------------------------------------------
NUM_HAND_LANDMARKS = 21
LANDMARK_COORDINATES = 3
# Wrist landmark index and the middle-finger MCP joint used as the scale anchor.
WRIST_INDEX = 0
HAND_SCALE_ANCHOR_INDEX = 9

# --- Ensemble ----------------------------------------------------------------------
#: Directory name of a single seed's model bundle inside ``ENSEMBLE_DIR``.
ENSEMBLE_MEMBER_DIRNAME = "seed{}"

# --- Canonical class schema (32 Arabic sign-language alphabet signs) ---------------
#: source folder name -> (arabic letter, english transliteration).
#: Mapping verified against Table 1 of the ArASL paper (Latif et al., 2019,
#: Data in Brief) by exact per-class image counts.
CANONICAL_LABELS: dict[str, tuple[str, str]] = {
    "ain": ("ع", "Ain"),
    "al": ("ال", "Al"),
    "aleff": ("ا", "Alif"),
    "bb": ("ب", "Ba"),
    "dal": ("د", "Dal"),
    "dha": ("ظ", "Za"),
    "dhad": ("ض", "Dad"),
    "fa": ("ف", "Fa"),
    "gaaf": ("ق", "Qaf"),
    "ghain": ("غ", "Ghain"),
    "ha": ("ه", "Ha"),
    "haa": ("ح", "Ha (heavy)"),
    "jeem": ("ج", "Jeem"),
    "kaaf": ("ك", "Kaf"),
    "khaa": ("خ", "Kha"),
    "la": ("لا", "La (lam-alef)"),
    "laam": ("ل", "Lam"),
    "meem": ("م", "Meem"),
    "nun": ("ن", "Nun"),
    "ra": ("ر", "Ra"),
    "saad": ("ص", "Sad"),
    "seen": ("س", "Seen"),
    "sheen": ("ش", "Sheen"),
    "ta": ("ط", "Ta"),
    "taa": ("ت", "Ta (soft)"),
    "thaa": ("ث", "Tha"),
    "thal": ("ذ", "Thal"),
    "toot": ("ة", "Ta marbuta"),
    "waw": ("و", "Waw"),
    "ya": ("ي", "Ya"),
    "yaa": ("ى", "Ya (alef maqsura)"),
    "zay": ("ز", "Zay"),
}

#: Canonical class ids are indices into this tuple (stable ordering).
CANONICAL_CLASS_ORDER: tuple[str, ...] = tuple(sorted(CANONICAL_LABELS))
NUM_CLASSES = len(CANONICAL_CLASS_ORDER)
UNKNOWN_LABEL = "<unknown>"
