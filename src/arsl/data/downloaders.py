"""Streaming downloads for the registered datasets.

Kaggle datasets arrive as a single zip (Bearer-token authenticated,
streamed to disk). Hugging Face datasets arrive as parquet shards via
``huggingface_hub``. Nothing is extracted here - the layout is walked
later by :mod:`arsl.data.ingest`.
"""

from __future__ import annotations

import time
from pathlib import Path

from arsl.data.sources import SourceManifest
from arsl.env import get_credential
from arsl.exceptions import DownloadError
from arsl.logging_utils import get_logger

logger = get_logger(__name__)

#: Progress report interval for streaming downloads (bytes).
_PROGRESS_STEP = 100 * 1024 * 1024


def _stream_to_file(url: str, destination: Path, headers: dict[str, str]) -> Path:
    """Download ``url`` to ``destination`` with resume-unaware streaming."""
    import requests

    if destination.is_file() and destination.stat().st_size > 0:
        logger.info("Already downloaded: %s", destination)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with requests.get(
            url, headers=headers, stream=True, timeout=(15, 120), allow_redirects=True
        ) as response:
            response.raise_for_status()
            temporary = destination.with_suffix(destination.suffix + ".part")
            downloaded = 0
            next_report = _PROGRESS_STEP
            started = time.time()
            with temporary.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    handle.write(chunk)
                    downloaded += len(chunk)
                    if downloaded >= next_report:
                        rate = downloaded / 1e6 / max(time.time() - started, 0.1)
                        logger.info(
                            "  %s: %.0f MB (%.1f MB/s)",
                            destination.name, downloaded / 1e6, rate,
                        )
                        next_report += _PROGRESS_STEP
            temporary.replace(destination)
    except requests.RequestException as error:
        raise DownloadError(f"Download failed for {url}: {error}") from error
    if destination.stat().st_size == 0:
        raise DownloadError(f"Downloaded file is empty: {destination}")
    logger.info("Downloaded %s (%.1f MB)", destination, destination.stat().st_size / 1e6)
    return destination


def _download_kaggle(manifest: SourceManifest, raw_dir: Path) -> Path:
    """Stream the dataset zip from the Kaggle API."""
    token = get_credential("kaggle")
    url = f"https://www.kaggle.com/api/v1/datasets/download/{manifest.reference}"
    destination = raw_dir / manifest.source_id / f"{manifest.source_id}.zip"
    return _stream_to_file(url, destination, {"Authorization": f"Bearer {token}"})


def _download_huggingface(manifest: SourceManifest, raw_dir: Path) -> Path:
    """Download every data file of a Hugging Face dataset repository."""
    from huggingface_hub import list_repo_files

    token = get_credential("huggingface")
    files = [
        name
        for name in list_repo_files(manifest.reference, repo_type="dataset", token=token)
        if name.startswith("data/") and name.endswith(".parquet")
    ]
    if not files:
        raise DownloadError(f"No parquet files in {manifest.reference}")
    last_path: Path | None = None
    for file_name in files:
        last_path = _download_hf_file(manifest.reference, file_name, raw_dir, token)
    assert last_path is not None
    return last_path


def _download_hf_file(
    repo_id: str, file_name: str, raw_dir: Path, token: str
) -> Path:
    """Fetch one repository file into ``raw_dir/<source>/<repo path>``."""
    from huggingface_hub import hf_hub_download

    local = hf_hub_download(
        repo_id=repo_id,
        filename=file_name,
        repo_type="dataset",
        token=token,
    )
    destination = raw_dir / repo_id.split("/")[-1] / file_name
    if destination.is_file() and destination.stat().st_size == local.stat().st_size:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(Path(local).read_bytes())
    return destination


def download_source(manifest: SourceManifest, raw_dir: Path) -> Path:
    """Download one dataset archive into ``raw_dir``.

    Args:
        manifest: The source to fetch.
        raw_dir: Root directory holding ``<source_id>/`` subdirectories.

    Returns:
        Path of the main downloaded artifact.

    Raises:
        DownloadError: If the provider is unsupported or the fetch fails.
    """
    logger.info("Downloading %s (%s) ...", manifest.name, manifest.source_id)
    if manifest.provider == "kaggle":
        return _download_kaggle(manifest, raw_dir)
    if manifest.provider == "huggingface":
        return _download_huggingface(manifest, raw_dir)
    raise DownloadError(f"Unsupported provider '{manifest.provider}'")
