"""Secret-scanning guard executed before any upload.

Blocking is better than being sorry: every credential currently loaded in the
process is searched for in every file about to leave the machine, and a set
of generic token patterns is matched as a second net.
"""

from __future__ import annotations

import re
from pathlib import Path

from arsl.env import get_credential
from arsl.exceptions import SecretLeakError
from arsl.logging_utils import get_logger

logger = get_logger(__name__)

_GENERIC_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("huggingface", re.compile(r"hf_[A-Za-z0-9]{30,}")),
    ("github-classic", re.compile(r"ghp_[A-Za-z0-9]{36}")),
    ("github-oauth", re.compile(r"gho_[A-Za-z0-9]{36}")),
    ("github-fine", re.compile(r"github_pat_[A-Za-z0-9_]{20,}")),
    ("kaggle-json", re.compile(r"\{['\"]username['\"]\s*:")),
    ("aws", re.compile(r"AKIA[0-9A-Z]{16}")),
)


def scan_text(text: str, source: str) -> list[str]:
    """Return a list of human-readable findings inside ``text``."""
    findings: list[str] = []
    for pattern_name, pattern in _GENERIC_SECRET_PATTERNS:
        if pattern.search(text):
            findings.append(f"generic pattern '{pattern_name}' matched in {source}")
    return findings


def scan_file(path: Path) -> list[str]:
    """Scan one file for secrets (binary-safe)."""
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError as error:
        return [f"unreadable file {path}: {error}"]
    findings = scan_text(text, str(path))
    for logical_name in ("huggingface", "github", "kaggle"):
        try:
            credential = get_credential(logical_name)
        except Exception:
            continue
        if credential and credential in text:
            findings.append(f"live {logical_name} credential embedded in {path}")
    return findings


def scan_tree(root: Path, respect_gitignore: bool = True) -> list[str]:
    """Scan every file under ``root``; return findings (empty = safe)."""
    findings: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if respect_gitignore and _is_ignored(path, root):
            continue
        findings.extend(scan_file(path))
        if len(findings) > 20:
            break
    return findings


def assert_tree_is_clean(root: Path, respect_gitignore: bool = True) -> None:
    """Raise :class:`SecretLeakError` if any secret is about to be published.

    Raises:
        SecretLeakError: When at least one finding is present.
    """
    findings = scan_tree(root, respect_gitignore=respect_gitignore)
    if findings:
        for finding in findings:
            logger.error("SECRET SCAN: %s", finding)
        raise SecretLeakError(
            f"Upload blocked: {len(findings)} secret(s) detected. Fix and retry."
        )
    logger.info("Secret scan clean for %s", root)


def _is_ignored(path: Path, root: Path) -> bool:
    """Minimal gitignore-style filter for the publishing path."""
    ignored_parts = {
        ".git", ".venv", "venv", "__pycache__", "data", "models",
        "outputs", ".pytest_cache", ".ruff_cache", "node_modules",
        ".env", ".mypy_cache",
    }
    ignored_names = {".env"}
    if path.name in ignored_names:
        return True
    return any(part in ignored_parts for part in path.relative_to(root).parts)
