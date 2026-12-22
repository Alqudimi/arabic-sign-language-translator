"""Secure credential loading.

Tokens are read from (in order of precedence):
1. The process environment (CI, `export VAR=...`).
2. A file pointed to by ``ARSL_ENV_FILE``.
3. ``<project root>/.env`` (the standard location, git-ignored).
4. ``<project root>/../upload/.env`` (sandbox convention for uploaded files).

Loaded values are injected into ``os.environ`` so that downstream libraries
(Hugging Face Hub, etc.) pick them up automatically. Credentials are never
logged, printed or persisted anywhere by this module.
"""

from __future__ import annotations

import os
from pathlib import Path

from arsl.constants import PROJECT_ROOT
from arsl.exceptions import MissingCredentialError

#: Logical credential name -> accepted environment variable names.
_CREDENTIAL_ALIASES: dict[str, tuple[str, ...]] = {
    "huggingface": ("HUGGINGFACE_TOKEN", "HHUGGINGFACE_TOKEN", "HF_TOKEN"),
    "github": ("GITHUB_TOKEN", "GH_TOKEN"),
    "kaggle": ("KAGGLE_TOKEN", "KAGGLE_KEY"),
}

_ENV_FILE_CANDIDATES: tuple[Path, ...] = (
    PROJECT_ROOT / ".env",
    PROJECT_ROOT.parent / "upload" / ".env",
)


def _parse_env_file(path: Path) -> dict[str, str]:
    """Parse a minimal ``.env`` file (KEY=VALUE lines, comments with '#')."""
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def _env_file_path() -> Path | None:
    """Return the first existing .env file, honouring ``ARSL_ENV_FILE``."""
    override = os.environ.get("ARSL_ENV_FILE")
    candidates = [Path(override)] if override else []
    candidates.extend(_ENV_FILE_CANDIDATES)
    return next((path for path in candidates if path.is_file()), None)


def load_env_file() -> dict[str, str]:
    """Load the first available .env file into ``os.environ`` (setdefault).

    Returns the parsed key/value mapping. Real secrets are never returned to
    callers - callers use :func:`get_credential` instead.
    """
    path = _env_file_path()
    if path is None:
        return {}
    parsed = _parse_env_file(path)
    for key, value in parsed.items():
        os.environ.setdefault(key, value)
    return {"__env_file__": str(path), "__keys__": ", ".join(sorted(parsed))}


def get_credential(name: str) -> str:
    """Return the credential registered under ``name``.

    ``name`` is one of the logical names in :data:`_CREDENTIAL_ALIASES`
    ("huggingface", "github", "kaggle").

    Raises:
        MissingCredentialError: If no alias is set in the environment.
    """
    load_env_file()
    for variable in _CREDENTIAL_ALIASES.get(name, (name,)):
        value = os.environ.get(variable)
        if value:
            return value
    aliases = " or ".join(_CREDENTIAL_ALIASES.get(name, (name,)))
    raise MissingCredentialError(
        f"Credential '{name}' not found. Set {aliases} in the environment "
        f"or in a .env file."
    )


def credential_status() -> dict[str, bool]:
    """Report which logical credentials are available (values are never shown)."""
    load_env_file()
    return {
        name: any(os.environ.get(var) for var in aliases)
        for name, aliases in _CREDENTIAL_ALIASES.items()
    }
