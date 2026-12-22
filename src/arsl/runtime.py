"""Runtime environment fixes for headless systems.

MediaPipe's native library links against ``libGLESv2``/``libEGL`` (GPU
dispatch libraries). On headless servers those are often missing. The clean
system-level fix is::

    sudo apt-get install -y libgles2 libegl1

When installing packages is not possible, the required libraries can be
bundled locally and pre-loaded into the process with ``ctypes`` *before*
MediaPipe is imported - the dynamic linker then finds the SONAMEs already
resident, and ``LD_LIBRARY_PATH`` tricks are unnecessary.

Bundles are looked up, in order:
1. ``$ARSL_GLES_LIBS`` directory
2. ``<project>/data/assets/gles-libs``
3. ``~/.local/lib/arsl/gles-libs``

Expected files (libglvnd): ``libGLdispatch.so.0``, ``libGLESv2.so.2``,
``libEGL.so.1``, ``libGL.so.1``, ``libGLX.so.0``, ``libOpenGL.so.0``.
Only the ones MediaPipe actually needs (GLESv2, EGL, GLdispatch) are
required - missing files are simply skipped.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

from arsl.constants import PROJECT_ROOT
from arsl.logging_utils import get_logger

logger = get_logger(__name__)

#: SONAME -> fallback file name inside a bundle directory.
_REQUIRED_LIBRARIES: tuple[tuple[str, str], ...] = (
    ("libGLdispatch.so.0", "libGLdispatch.so.0.0.0"),
    ("libGLESv2.so.2", "libGLESv2.so.2.1.0"),
    ("libEGL.so.1", "libEGL.so.1.1.0"),
    ("libGL.so.1", "libGL.so.1.7.0"),
    ("libGLX.so.0", "libGLX.so.0.0.0"),
    ("libOpenGL.so.0", "libOpenGL.so.0.0.0"),
)

_LOADED = False


def _bundle_directories() -> list[Path]:
    candidates = [
        Path(os.environ["ARSL_GLES_LIBS"]) if os.environ.get("ARSL_GLES_LIBS") else None,
        PROJECT_ROOT / "data" / "assets" / "gles-libs",
        Path.home() / ".local" / "lib" / "arsl" / "gles-libs",
    ]
    return [path for path in candidates if path is not None]


def _try_preload(soname: str, fallback: str, bundle: Path) -> bool:
    for candidate in (bundle / soname, bundle / fallback):
        if candidate.is_file():
            ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
            logger.debug("Pre-loaded %s from %s", soname, bundle)
            return True
    return False


def ensure_runtime_libraries() -> None:
    """Pre-load GPU dispatch libraries if needed (idempotent, no-op on desktops).

    Safe to call anywhere: on systems that already provide the libraries,
    nothing happens beyond a fast availability probe.
    """
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    for bundle in _bundle_directories():
        for soname, fallback in _REQUIRED_LIBRARIES:
            _try_preload(soname, fallback, bundle)
