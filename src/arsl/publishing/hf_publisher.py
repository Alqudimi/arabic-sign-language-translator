"""Publish the landmark dataset and the trained model to Hugging Face.

Creates (or reuses) repositories under the authenticated account and
uploads the artefacts plus rich metadata cards. Milestone publishing
("first by first", so nothing is ever lost) is exposed through three
focused entry points: :func:`publish_dataset_only`,
:func:`publish_member` and :func:`publish_model_only`.

All tokens come from the environment - nothing is persisted in the
artefacts themselves.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from huggingface_hub import HfApi

from arsl.constants import (
    AUTHOR_EMAIL,
    AUTHOR_NAME,
    CLEANED_LANDMARKS_PATH,
    ENSEMBLE_MEMBER_DIRNAME,
    HF_DATASET_REPO_NAME,
    HF_MODEL_REPO_NAME,
    LICENSE_NAME,
    MODEL_BUNDLE_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_URL,
    UNIFIED_LANDMARKS_PATH,
    VERIFIED2_LANDMARKS_PATH,
    VERIFIED4_LANDMARKS_PATH,
    VERIFIED_LANDMARKS_PATH,
)
from arsl.env import get_credential
from arsl.exceptions import PublishError
from arsl.logging_utils import get_logger
from arsl.publishing.cards import build_dataset_card, build_model_card
from arsl.publishing.secret_scanner import assert_tree_is_clean

logger = get_logger(__name__)


def hf_username(api: HfApi) -> str:
    """Username behind the current credential (also validates the token)."""
    info = api.whoami()
    return str(info.get("name"))


def _create_repo(api: HfApi, repo_id: str, repo_type: str) -> None:
    api.create_repo(repo_id=repo_id, repo_type=repo_type, exist_ok=True, private=False)
    logger.info("Repository ready: %s (%s)", repo_id, repo_type)


def _current_dataset_parquet() -> Path:
    """The strongest published dataset variant (deepest verification first)."""
    ordered = (
        VERIFIED4_LANDMARKS_PATH,
        VERIFIED2_LANDMARKS_PATH,
        VERIFIED_LANDMARKS_PATH,
        CLEANED_LANDMARKS_PATH,
        UNIFIED_LANDMARKS_PATH,
    )
    for candidate in ordered:
        if candidate.is_file():
            return candidate
    raise PublishError(
        "No dataset parquet in " + ", ".join(str(path) for path in ordered)
    )


def publish_dataset(api: HfApi, username: str) -> str:
    """Upload the unified landmark dataset (parquet + card).

    The cleaned parquet replaces the unified one once cleaning has run, so
    the Hub always mirrors the strongest published dataset variant.
    """
    repo_id = f"{username}/{HF_DATASET_REPO_NAME}"
    _create_repo(api, repo_id, "dataset")

    upload_dir = PROCESSED_DATA_DIR / "hf_dataset"
    target_parquet = upload_dir / "data" / "train.parquet"
    target_parquet.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(_current_dataset_parquet(), target_parquet)

    assert_tree_is_clean(upload_dir)
    (upload_dir / "README.md").write_text(build_dataset_card(), encoding="utf-8")
    api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(upload_dir),
        commit_message="Publish unified Arabic sign-language landmark dataset",
    )
    url = f"https://huggingface.co/datasets/{repo_id}"
    logger.info("Dataset published: %s", url)
    return url


def publish_model(api: HfApi, username: str) -> str:
    """Upload the trained model bundle (weights + ONNX + card)."""
    if not (MODEL_BUNDLE_DIR / "model.pt").is_file():
        raise PublishError(f"No trained model bundle at {MODEL_BUNDLE_DIR}")
    repo_id = f"{username}/{HF_MODEL_REPO_NAME}"
    _create_repo(api, repo_id, "model")

    assert_tree_is_clean(MODEL_BUNDLE_DIR)
    (MODEL_BUNDLE_DIR / "README.md").write_text(build_model_card(username), encoding="utf-8")
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(MODEL_BUNDLE_DIR),
        commit_message="Publish Arabic sign-language landmark classifier",
    )
    url = f"https://huggingface.co/{repo_id}"
    logger.info("Model published: %s", url)
    return url


def publish_member(member_dir: Path, seed: int) -> str:
    """Upload one ensemble member under ``ensemble_members/seed<N>/``.

    Called right after each member finishes training so partial campaign
    progress is backed up on the Hub immediately.
    """
    if not (member_dir / "model.pt").is_file():
        raise PublishError(f"No member bundle at {member_dir}")
    token = get_credential("huggingface")
    api = HfApi(token=token)
    username = hf_username(api)
    repo_id = f"{username}/{HF_MODEL_REPO_NAME}"
    _create_repo(api, repo_id, "model")

    assert_tree_is_clean(member_dir)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(member_dir),
        path_in_repo=f"ensemble_members/{ENSEMBLE_MEMBER_DIRNAME.format(seed)}",
        commit_message=f"Publish ensemble member seed={seed}",
    )
    url = f"https://huggingface.co/{repo_id}/tree/main/ensemble_members"
    logger.info("Member seed=%d published: %s", seed, url)
    return url


def _api_with_username() -> tuple[HfApi, str]:
    """Authenticated client plus the username behind the credential."""
    token = get_credential("huggingface")
    api = HfApi(token=token)
    return api, hf_username(api)


def publish_dataset_only() -> str:
    """Milestone helper: publish only the dataset."""
    api, username = _api_with_username()
    logger.info("Publishing dataset to Hugging Face as %s", username)
    return publish_dataset(api, username)


def publish_model_only() -> str:
    """Milestone helper: publish only the model bundle."""
    api, username = _api_with_username()
    logger.info("Publishing model to Hugging Face as %s", username)
    return publish_model(api, username)


def publish_all(model: bool = True, dataset: bool = True) -> dict[str, str]:
    """Publish dataset and/or model; returns their URLs."""
    api, username = _api_with_username()
    logger.info("Publishing to Hugging Face as %s", username)
    urls: dict[str, str] = {}
    if dataset:
        urls["dataset"] = publish_dataset(api, username)
    if model:
        urls["model"] = publish_model(api, username)
    return urls


#: Exported for the model card / citations.
AUTHOR_LINE = f"{AUTHOR_NAME} <{AUTHOR_EMAIL}>"
LICENSE_LINE = LICENSE_NAME
PROJECT_LINE = PROJECT_URL
