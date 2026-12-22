"""Custom exception hierarchy for the arsl package.

Keeping failures explicit and specific makes error handling at call sites
self-documenting: every raise in the codebase uses one of these types.
"""

from __future__ import annotations


class ArslError(Exception):
    """Base class for all package errors."""


class MissingCredentialError(ArslError):
    """A required credential (token) was not found in the environment."""


class DownloadError(ArslError):
    """A dataset download failed or produced an unexpected payload."""


class ExtractionError(ArslError):
    """Hand-landmark extraction encountered an unrecoverable problem."""


class DataError(ArslError):
    """A dataset violates its contract (nulls, degenerate geometry, bad schema)."""


class UnknownSourceError(ArslError):
    """A data source id is not present in the source registry."""


class UnknownModelError(ArslError):
    """A model name is not present in the model registry."""


class BundleError(ArslError):
    """A model bundle is missing, malformed or incompatible."""


class PublishError(ArslError):
    """Uploading to a remote platform failed."""


class SecretLeakError(ArslError):
    """A file scheduled for upload contains a credential and was blocked."""
