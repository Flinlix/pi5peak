"""Where the pi5peak checkout is: the daemon binary and the voice catalog live in it."""

from __future__ import annotations

import os
from pathlib import Path


def home() -> Path | None:
    """The repository root: ``$PI5PEAK_HOME``, else the checkout this package sits in (an
    in-repository or editable install), else None."""
    env = os.environ.get("PI5PEAK_HOME")
    if env:
        return Path(env).expanduser().resolve()
    here = Path(__file__).resolve().parents[3]   # pipeline/python/pi5peak/_paths.py -> the root
    if (here / "pipeline" / "Makefile").is_file():
        return here
    return None


def _needed(what: str) -> Path:
    root = home()
    if root is None:
        raise FileNotFoundError(f"cannot find the {what}: this package is not inside a pi5peak checkout; "
                                "set PI5PEAK_HOME to the repository, or pass the path explicitly")
    return root


def default_binary() -> Path:
    """The daemon, ``pipeline/build/pi5peak`` of the checkout."""
    return _needed("pi5peak binary") / "pipeline" / "build" / "pi5peak"


def default_voice_dir() -> Path:
    """The voice catalog, ``engines/tts/models/voices`` of the checkout."""
    return _needed("voice catalog") / "engines" / "tts" / "models" / "voices"
