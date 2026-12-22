"""Consistent, colourful logging across the whole project.

Usage::

    from arsl.logging_utils import get_logger

    logger = get_logger(__name__)
    logger.info("message")
"""

from __future__ import annotations

import logging
import sys

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%H:%M:%S"


def _configure_root() -> None:
    root = logging.getLogger("arsl")
    if root.handlers:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    root.propagate = False


def get_logger(name: str) -> logging.Logger:
    """Return a logger under the shared project namespace."""
    _configure_root()
    if not name.startswith("arsl"):
        name = f"arsl.{name}"
    return logging.getLogger(name)
