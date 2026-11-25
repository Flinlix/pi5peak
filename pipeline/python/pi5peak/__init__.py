"""pi5peak: a push-to-talk voice assistant on a Raspberry Pi 5 (STT, LLM and TTS in one C++
daemon), driven from Python with the standard library only.

    import time

    from pi5peak import Pi5peak

    v = Pi5peak({"system_prompt": "Du bist ein freundlicher Sprachassistent.",
                 "voice": "Jette",
                 "playback": {"device": "plughw:CARD=ArrayUAC10,DEV=0"},
                 "capture": {"device": "plughw:CARD=ArrayUAC10,DEV=0", "channels": 6, "speech_channel": 0},
                 "button": {"chip": "/dev/gpiochip0", "line": 17}})

    @v.tool
    def get_time() -> str:
        "Gibt die aktuelle Uhrzeit zurück."
        return time.strftime("%H:%M")

    v.on("sentence", lambda e: print(e["text"]))
    v.open()
    v.wait()
"""

from importlib.metadata import PackageNotFoundError, version

from ._client import Event, Handler, Pi5peak
from ._paths import home
from ._tools import ToolSpec, tool_spec
from ._voices import LANGUAGES, Voice, find_voice, list_voices

try:
    __version__ = version("pi5peak")
except PackageNotFoundError:  # used from the checkout without being installed
    __version__ = "unknown"

__all__ = ["LANGUAGES", "Event", "Handler", "Pi5peak", "ToolSpec", "Voice", "find_voice", "home", "list_voices", "tool_spec", "__version__"]
