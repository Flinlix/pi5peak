"""The Phonon voice catalog (``voices.jsonl`` and one ``.safetensors`` file per voice)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import TypedDict

from ._paths import default_voice_dir

LANGUAGES = ("de", "en", "fr", "es", "pt")
"""The languages the assistant speaks: one Phonon model each (``engines/tts/models/<language>``)."""


class Voice(TypedDict, total=False):
    """A catalog entry, a dict with these keys (from ``voices.jsonl``, except the last two):

    - ``name``: ``"Jette"``
    - ``voice_id``: the name of its file (16 letters and digits)
    - ``filename``: its file as the catalog names it, ``"voices/VOICE_ID.safetensors"``
    - ``language``: ``"de"``, ``"en"``, ...
    - ``locale``: ``"de-de"``, ``"en-us"``, ...
    - ``gender``: ``"female"``, ``"male"`` or None
    - ``age``: ``"Young"``, ``"Adult"``, ... or None
    - ``description``: how it sounds
    - ``path``: the ``.safetensors`` file (added here)
    - ``available``: whether that file is downloaded (added here)
    """

    name: str
    voice_id: str
    filename: str
    language: str
    locale: str
    gender: str | None
    age: str | None
    description: str
    path: str
    available: bool


# a voice id becomes a file name: nothing that could leave the catalog's folder
_VOICE_ID = re.compile(r"[A-Za-z0-9_-]+")


class _UnknownVoice(KeyError):
    """A KeyError whose text is its message (a KeyError's str() is the repr of its key)."""

    def __str__(self) -> str:
        return str(self.args[0])


def _folder(voice_dir: str | os.PathLike[str] | None) -> Path:
    """The catalog's folder as an absolute path: a voice's path is sent to the daemon, which runs
    in another working directory than the caller."""
    return Path(os.path.abspath(voice_dir)) if voice_dir is not None else default_voice_dir()


def list_voices(voice_dir: str | os.PathLike[str] | None = None, *, language: str | None = None,
                gender: str | None = None, available_only: bool = True) -> list[Voice]:
    """The catalog's voices, in its order.

    Args:
        voice_dir: the folder with ``voices.jsonl``; default: the checkout's ``engines/tts/models/voices``.
        language: only this language (``"de"``, ``"en"``, ...).
        gender: only this gender (``"female"``, ``"male"``).
        available_only: only voices whose file is downloaded (``engines/tts/scripts/fetch-voices.sh``
            downloads them all).

    Raises:
        ValueError: an entry's voice id is not a plain file name (letters, digits, ``_``, ``-``).
    """
    folder = _folder(voice_dir)
    out: list[Voice] = []
    with open(folder / "voices.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            v: Voice = json.loads(line)
            if not isinstance(v.get("voice_id"), str) or not _VOICE_ID.fullmatch(v["voice_id"]):
                raise ValueError(f"{folder}/voices.jsonl: the voice id {v.get('voice_id')!r} is not a plain file name")
            v["path"] = str(folder / (v["voice_id"] + ".safetensors"))
            v["available"] = os.path.isfile(v["path"])
            if language and v.get("language") != language:
                continue
            if gender and v.get("gender") != gender:
                continue
            if available_only and not v["available"]:
                continue
            out.append(v)
    return out


def find_voice(voice: str, voice_dir: str | os.PathLike[str] | None = None) -> Voice:
    """A catalog entry by name (any case), voice id or ``.safetensors`` path.

    Raises:
        FileNotFoundError: the voice file is missing (with the command that downloads it).
        KeyError: no voice of the catalog has this name or id (its str() is the message).
        ValueError: a voice id of the catalog is not a plain file name.
    """
    if voice.endswith(".safetensors") or os.sep in voice:
        path = os.path.abspath(voice)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"no voice file {path}")
        vid = os.path.basename(path)[: -len(".safetensors")]
        if os.path.isfile(os.path.join(os.path.dirname(path), "voices.jsonl")):
            for v in list_voices(os.path.dirname(path), available_only=False):
                if v["voice_id"] == vid:
                    return v
        return {"name": vid, "voice_id": vid, "path": path, "available": True}
    folder = _folder(voice_dir)
    for v in list_voices(folder, available_only=False):
        if voice.lower() in (v["name"].lower(), v["voice_id"].lower()):
            if not v["available"]:
                raise FileNotFoundError(f"voice {v['name']} is not downloaded: run engines/tts/scripts/fetch-voices.sh {v['voice_id']}")
            return v
    raise _UnknownVoice(f"no voice named {voice!r} in {folder}/voices.jsonl")
