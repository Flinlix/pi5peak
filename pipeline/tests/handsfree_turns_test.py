#!/usr/bin/env python3
"""How hands-free turns begin and end (decisions 0031 and 0042), through the adapter, without devices:

- a press leaves 8 s to begin to speak, also with a wake word set (a press needs none) and after a
  short click (the sound of the tap); the 8 s without speech end the turn as no speech;
- a press in the pause after the speech does not forget that speech: the pause ends the turn;
- a switch from push-to-talk to hands-free in a gap between two words does not end the turn;
- a turn that reaches the transcriber's 60 s ends, although its speech has no pause;
- large blocks of audio (1 s) lose nothing of the speech's beginning;
- a transcript that stays the same in bursts of noise ends the turn after vad_unchanged_ms (by
  default vad_end_ms).

    python3 tests/handsfree_turns_test.py [CASE...]
"""
import array
import os
import random
import sys
import threading
import time
import wave
from collections.abc import Callable
from typing import Any

PIPE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PIPE, "python"))
from daemon_exit import close, failed  # noqa: E402
from pi5peak import Pi5peak  # noqa: E402

Event = dict[str, Any]
BLOCK = 2560   # 80 ms of int16


def pcm(name: str) -> bytes:
    with wave.open(os.path.join(PIPE, "bench", "audio", name)) as w:
        return w.readframes(w.getnframes())


def speech_only(data: bytes) -> bytes:
    """A recording without its quiet beginning and end (below 1 % of full scale)."""
    x = array.array("h", data)
    loud = [i for i, s in enumerate(x) if abs(s) > 328]
    return x[loud[0]:loud[-1] + 1].tobytes()


QUESTION = pcm("q13.wav")   # "Was ist die Hauptstadt von Australien?"


class Assistant:
    def __init__(self, **config: Any) -> None:
        self.events: list[tuple[float, Event]] = []
        self.new = threading.Condition()
        self.v = Pi5peak({"system_prompt": "Du bist ein freundlicher Sprachassistent. Antworte kurz auf Deutsch.",
                          "max_reply_tokens": 30, **config}, log=lambda s: None)
        self.v.on("*", self._event)
        self.v.open()
        self.t = time.monotonic()

    def _event(self, e: Event) -> None:
        with self.new:
            if e["type"] != "audio_out":
                self.events.append((time.monotonic(), e))
            self.new.notify_all()

    def of(self, kind: str) -> list[tuple[float, Event]]:
        with self.new:
            return [(t, e) for t, e in self.events if e["type"] == kind]

    def stream(self, data: bytes, block: int = BLOCK, speed: float = 1.0) -> None:
        """Blocks of audio in real time (or faster)."""
        self.t = max(self.t, time.monotonic() - 0.05)
        for i in range(0, len(data), block):
            part = data[i:i + block]
            if block > BLOCK:   # a large block comes when its audio has ended, as from a device
                self.t += len(part) / 32000 / speed
                time.sleep(max(0.0, self.t - time.monotonic()))
                self.v.send_audio(part)
            else:
                self.v.send_audio(part)
                self.t += len(part) / 32000 / speed
                time.sleep(max(0.0, self.t - time.monotonic()))

    def quiet(self, seconds: float) -> None:
        self.stream(bytes(int(seconds * 16000) * 2))

    def quiet_until_turn(self, timeout: float) -> Event | None:
        """Silence until a turn ends; its event."""
        n, end = len(self.of("turn")), time.monotonic() + timeout
        while len(self.of("turn")) == n and time.monotonic() < end:
            self.quiet(0.08)
        turns = self.of("turn")
        return turns[n][1] if len(turns) > n else None

    def hands_free(self) -> None:
        self.v.set_mode("vad")
        self.quiet(0.8)   # the noise floor


def answered(turn: Event | None) -> str:
    """Why the turn is no answer to the whole question, or ""."""
    if turn is None:
        return "no turn ended"
    if not turn["transcript"].lower().startswith("was ist") or "Australien" not in turn["transcript"]:
        return f"the transcript is {turn['transcript']!r} ({turn['stop']})"
    return "" if turn["reply"] else f"no answer ({turn['stop']})"


def press_then_wait() -> str:
    a = Assistant(wake_word="Lucy")
    try:
        a.hands_free()
        a.v.press()
        a.quiet(4.0)
        if a.of("turn") or a.of("release"):
            return f"the turn ended during the 4 s: {[e['stop'] for _, e in a.of('turn')]}"
        a.stream(QUESTION)
        return answered(a.quiet_until_turn(30))
    finally:
        close(a.v)


def press_with_a_click() -> str:
    a = Assistant()
    try:
        a.hands_free()
        a.v.press()
        a.quiet(0.24)
        click = array.array("h", (12000 if i // 8 % 2 else -12000 for i in range(16000 * 40 // 1000)))
        a.stream(click.tobytes() + bytes(BLOCK - len(click) * 2))   # 40 ms
        a.quiet(3.0)
        if a.of("turn") or a.of("release"):
            return f"the turn ended after the click: {[e['stop'] for _, e in a.of('turn')]}"
        a.stream(QUESTION)
        turn = a.quiet_until_turn(30)
        return "no turn ended" if turn is None else "" if "Australien" in turn["transcript"] and turn["reply"] else f"{turn['transcript']!r} ({turn['stop']})"
    finally:
        close(a.v)


def press_without_speech() -> str:
    a = Assistant()
    try:
        a.hands_free()
        t = time.monotonic()
        a.v.press()
        turn = a.quiet_until_turn(15)
        if turn is None or not a.of("release"):
            return "no turn ended"
        took = a.of("release")[0][0] - t
        if turn["stop"] != "no_speech":
            return f"its stop is {turn['stop']!r}"
        return "" if 7.5 <= took <= 9.0 else f"it ended after {took:.1f} s, not 8"
    finally:
        close(a.v)


def press_in_the_pause() -> str:
    """Also without partials, where only the energy can end the turn."""
    for partial_ms in (300, 0):
        a = Assistant(wake_word="Lucy", partial_ms=partial_ms)
        try:
            a.hands_free()
            a.stream(speech_only(QUESTION))
            a.quiet(0.24)
            t = time.monotonic()
            a.v.press()
            why = answered(a.quiet_until_turn(30))
            if why:
                return f"partial_ms {partial_ms}: {why}"
            if (took := a.of("release")[0][0] - t) > 1.5:
                return f"partial_ms {partial_ms}: the turn ended {took:.1f} s after the press"
        finally:
            close(a.v)
    return ""


def mode_in_a_gap() -> str:
    a = Assistant()
    try:
        a.hands_free()
        a.quiet(2.0)
        a.v.set_mode("push_to_talk")
        a.v.press()
        cut = 32000   # 1 s: the question goes on after the gap
        a.stream(QUESTION[:cut])
        a.v.set_mode("vad")
        a.quiet(0.16)
        a.stream(QUESTION[cut:])
        turn = a.quiet_until_turn(30)
        return "no turn ended" if turn is None else "" if "Australien" in turn["transcript"] else f"the transcript is {turn['transcript']!r}"
    finally:
        close(a.v)


def past_60_s() -> str:
    # without partials: with them, speech whose transcript stays the same for vad_end_ms ends the turn (0031)
    a = Assistant(partial_ms=0)
    try:
        a.hands_free()
        talk = b"".join(speech_only(pcm(f"q{n:02d}.wav")) for n in range(1, 15))
        talk *= 66 * 32000 // len(talk) + 1
        a.stream(talk[:66 * 32000], speed=3.0)
        end = time.monotonic() + 20
        while not a.of("release") and time.monotonic() < end:
            a.stream(talk[:32000])   # the speech goes on, without a pause
        if not a.of("release"):
            return "the turn was not released in 20 s after its 60 s"
        end = time.monotonic() + 120   # (the final of 60 s and the reply take long in tools/checks/sanitize.py's build)
        while not a.of("turn") and time.monotonic() < end:
            time.sleep(0.1)
        turns = [e for _, e in a.of("turn")]
        if not turns:
            return "the turn did not end"
        if not any("60 s" in e["message"] for _, e in a.of("error")):
            return "no error says that the audio past 60 s was dropped"
        return "" if turns[-1]["audio_s"] > 59 else f"the turns' audio: {[e['audio_s'] for e in turns]} s (a pause ended one before its 60 s)"
    finally:
        close(a.v)


def large_blocks() -> str:
    a = Assistant()
    try:
        a.v.set_mode("vad")
        # the speech begins 0.1 s into a block, so most of the block is speech
        a.stream(bytes(3 * 32000 + 3200) + speech_only(QUESTION) + bytes(3 * 32000), block=32000)
        end = time.monotonic() + 30
        while not a.of("turn") and time.monotonic() < end:
            a.stream(bytes(32000), block=32000)
        turns = a.of("turn")
        return answered(turns[0][1] if turns else None)
    finally:
        close(a.v)


def unchanged_setting() -> str:
    # bursts of noise without words (200 ms loud, 200 ms quiet: the pause detector hears speech in
    # each burst, so no pause ends the turn) end it when the transcript has stayed the same for
    # vad_unchanged_ms; by default that is vad_end_ms (600 ms) (decision 0044)
    rng = random.Random(7)
    noise = array.array("h", (max(-32768, min(32767, int(rng.gauss(0, 3000 if (i // 3200) % 2 == 0 else 200))))
                              for i in range(16000 * 12)))
    unchanged = {}
    for setting in (0, 2000):
        a = Assistant(**({"vad_unchanged_ms": setting} if setting else {}))
        try:
            a.hands_free()
            k, end = 0, time.monotonic() + 15
            while not a.of("turn") and time.monotonic() < end:
                a.stream(noise[k:k + 1280].tobytes())
                k = (k + 1280) % (len(noise) - 1280)
            turns = [e for _, e in a.of("turn")]
            if not turns or turns[0]["stop"] != "no_speech":
                return f"vad_unchanged_ms {setting}: the turns {[(e['stop'], e['transcript']) for e in turns]}, not one without speech"
            unchanged[setting] = turns[0]["speech_end_ms"]
        finally:
            close(a.v)
    ok = 600 <= unchanged[0] < 1000 and 2000 <= unchanged[2000] < 2400
    return "" if ok else f"the transcript stayed the same for {unchanged} ms when the turns ended, not 0.6 to 1 s and 2 to 2.4 s"


CASES: list[tuple[str, Callable[[], str]]] = [
    ("press, 4 s of silence, then the question (with a wake word)", press_then_wait),
    ("press, a click, 3 s of silence, then the question", press_with_a_click),
    ("press without speech: ends after 8 s", press_without_speech),
    ("press in the pause after the speech", press_in_the_pause),
    ("hands-free switched on in a gap between words", mode_in_a_gap),
    ("speech past 60 s without a pause", past_60_s),
    ("blocks of 1 s", large_blocks),
    ("bursts of noise: vad_unchanged_ms ends the turn", unchanged_setting),
]


def main() -> int:
    fails = ran = 0
    for name, case in CASES:
        if sys.argv[1:] and not any(w in name for w in sys.argv[1:]):
            continue
        ran += 1
        before = len(failed)
        why = case() or ("the daemon's exit status is not 0" if len(failed) > before else "")
        fails += bool(why)
        print(("FAIL " if why else "ok   ") + name + (f": {why}" if why else ""), flush=True)
    print("PASS" if ran and not fails else f"{fails} FAILED")
    return 0 if ran and not fails else 1


if __name__ == "__main__":
    sys.exit(main())
