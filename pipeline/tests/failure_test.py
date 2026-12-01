#!/usr/bin/env python3
"""Failures on demand (make failures): one call after another is made to fail in build/pi5peak_fail
(tests/fail_wrap.cpp), in the speech recognition, the LLM, the speech output and the sound device; then a tool
that fails or hangs, and a client that goes away. No devices are needed (the sound device is ALSA's "null").

After each failure: it did happen, an error event named it, the turn ended, a voice change is
done without another press, the next question gets its transcript, an answer and speech, and the
turns that ended are 1, 2, 3, ... once each. After a reply that failed, the turn ends only once its speech
is played (hands-free, the microphone would hear it), and a press ends it at once. Every
case runs, also after one failed. Not covered: a button whose chip goes away, and failures
while the engines load.

    python3 tests/failure_test.py [CASE...]    # needs the models, a few minutes; by hand and before a release
"""
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import wave
from collections.abc import Callable
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
PIPE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PIPE, "python"))
from pi5peak import Pi5peak  # noqa: E402

BINARY = os.path.join(PIPE, "build", "pi5peak_fail")
SYSTEM = "Du bist ein freundlicher Sprachassistent. Antworte kurz auf Deutsch."
CAPITAL, TIME, LONG = "q13.wav", "q04.wav", "q01.wav"   # the capital of Australia; what time it is; any other question
TURN_S, VOICE_S = 60.0, 15.0
Event = dict[str, Any]


class Daemon:
    """A daemon with its events, its failure file and the questions asked in real time."""

    def __init__(self, folder: str, config: dict[str, Any] | None = None, **options: Any) -> None:
        self.file = os.path.join(folder, "fail")
        os.environ["PI5PEAK_FAIL_FILE"] = self.file   # the daemon inherits it
        self.events: list[Event] = []
        self.new = threading.Condition()
        self.v = Pi5peak({"system_prompt": SYSTEM, "max_reply_tokens": 60, **(config or {})}, binary=BINARY, log=lambda s: None, **options)
        self.v.on("*", self._event)

    def _event(self, e: Event) -> None:
        with self.new:
            self.events.append(e)
            self.new.notify_all()

    def wait(self, kind: str, since: int, timeout: float) -> Event | None:
        """The first event of this type after the first `since` events, or None after the timeout."""
        def found() -> Event | None:
            return next((e for e in self.events[since:] if e["type"] == kind), None)
        with self.new:
            self.new.wait_for(lambda: found() is not None, timeout)
            return found()

    def errors(self, since: int) -> list[str]:
        return [e["message"] for e in self.events[since:] if e["type"] == "error"]

    def arm(self, point: str, n: int) -> None:
        if os.path.exists(self.file + ".hit"):
            os.remove(self.file + ".hit")
        with open(self.file + ".new", "w") as f:
            f.write(f"{point} {n}\n")
        os.replace(self.file + ".new", self.file)   # whole at once: the daemon may look at any time

    def hit(self, timeout: float = 5.0) -> bool:
        end = time.monotonic() + timeout
        while not os.path.exists(self.file + ".hit") and time.monotonic() < end:
            time.sleep(0.05)
        return os.path.exists(self.file + ".hit")

    def speak(self, name: str) -> None:
        with wave.open(os.path.join(PIPE, "bench", "audio", name)) as w:
            pcm = w.readframes(w.getnframes())
        self.v.press()
        t, block = time.monotonic(), 2560   # 80 ms
        for i in range(0, len(pcm), block):
            self.v.send_audio(pcm[i:i + block])
            time.sleep(max(0.0, t + (i + block) / 32000 - time.monotonic()))
        self.v.release()

    def ask(self, name: str) -> tuple[Event | None, int]:
        since = len(self.events)
        self.speak(name)
        return self.wait("turn", since, TURN_S), since


def recovers(d: Daemon, problems: list[str], sound: bool = True) -> None:
    """A voice change without a press, then a question with its answer and no error."""
    since = len(d.events)
    d.v.set_voice("Jette")
    if d.wait("voice", since, VOICE_S) is None:
        problems.append(f"a voice change is not done within {VOICE_S:g} s without another press")
    turn, since = d.ask(CAPITAL)
    if turn is None:
        problems.append("the next question's turn does not end")
        return
    if "Australien" not in turn["transcript"]:
        problems.append(f"the next question's transcript is {turn['transcript']!r}")
    if turn["stop"] not in ("end", "token_limit") or not turn["reply"].strip():
        problems.append(f"the next question's reply is {turn['reply']!r} ({turn['stop']})")
    if sound and not any(e["type"] == "audio_out" for e in d.events[since:]):
        problems.append("the next reply has no speech")
    if errors := d.errors(since):
        problems.append(f"errors at the next question: {errors}")
    numbers = [e["turn"] for e in d.events if e["type"] == "turn"]
    if numbers != list(range(1, len(numbers) + 1)):
        problems.append(f"the turns that ended are {numbers}")


# case -> (point, which call, how it is reached)
POINTS = {
    "stt: the stream at the press": ("stt.stream", 1, "ask"),
    "stt: a partial": ("stt.step", 3, "ask"),
    "stt: the final": ("stt.finish", 1, "ask"),
    "llm: prefill while the user speaks": ("llm.user_partial", 1, "ask"),
    "llm: a draft while the user speaks": ("llm.speculate", 1, "ask"),
    "llm: before the reply": ("llm.reply", 1, "ask"),
    "llm: after the reply's first piece": ("llm.piece", 1, "ask"),
    "llm: in mid-reply, as the speech began": ("llm.piece", 9, "ask"),
    "llm: the work after a reply": ("llm.idle", 1, "ask"),
    "llm: cutting an interrupted reply": ("llm.truncate", 1, "interrupt"),
    "llm: a new conversation": ("llm.begin", 1, "begin"),
    "llm: an added system message": ("llm.inject", 1, "inject"),
    "tts: the start of a growing sentence": ("tts.start_partial", 1, "ask"),
    "tts: a sentence extended": ("tts.extend", 1, "ask"),
    "tts: the first frame": ("tts.next", 1, "ask"),
    "tts: a later frame": ("tts.next", 8, "ask"),
    "tts: the start of a whole sentence": ("tts.start", 1, "whole"),
    "tts: a voice change": ("tts.set_voice", 1, "voice"),
}


def point_case(d: Daemon, point: str, n: int, how: str) -> list[str]:
    problems: list[str] = []
    since = len(d.events)
    if how == "interrupt":   # the failing call comes with a press while the reply plays
        d.speak(LONG)
        if d.wait("audio_out", since, TURN_S) is None:
            return ["no reply to interrupt"]
        time.sleep(1)
        d.arm(point, n)
        since = len(d.events)
        d.speak(CAPITAL)
        # two turns end: the one interrupted and the one that interrupted it
        end = time.monotonic() + TURN_S
        while sum(e["type"] == "turn" for e in d.events[since:]) < 2 and time.monotonic() < end:
            time.sleep(0.05)
        if (turns := sum(e["type"] == "turn" for e in d.events[since:])) < 2:
            problems.append(f"{turns} of 2 turns end")
    else:
        d.arm(point, n)
        if how in ("ask", "whole"):
            if d.ask(LONG)[0] is None:
                problems.append("the turn does not end")
        elif how == "begin":
            d.v.new_conversation(SYSTEM)
        elif how == "inject":
            d.v.inject("Heute scheint die Sonne.")
        elif how == "voice":
            d.v.set_voice("Henrik")
    if not d.hit():
        return problems + ["the failure was not reached, so nothing was tested"]
    end = time.monotonic() + 5
    while not any(f"made to fail: {point}" in m for m in d.errors(since)) and time.monotonic() < end:
        time.sleep(0.05)
    if not any(f"made to fail: {point}" in m for m in d.errors(since)):
        problems.append(f"no error names it; errors: {d.errors(since)}")
    if point in ("stt.stream", "stt.finish"):   # no transcript, but not for want of speech
        stops = [e["stop"] for e in d.events[since:] if e["type"] == "turn"]
        if stops != ["error"]:
            problems.append(f"the turn's stop is {stops}, not error")
    recovers(d, problems)
    return problems


def microphone_case(folder: str) -> list[str]:
    """The microphone fails in a hands-free turn: no silence can end it any more."""
    problems: list[str] = []
    d = Daemon(folder, {"capture": {"device": "null"}, "mode": "vad"})
    d.v.open()
    try:
        time.sleep(0.5)
        since = len(d.events)
        d.v.press()
        time.sleep(0.5)
        d.arm("alsa.read", 1)
        if d.wait("turn", since, 5) is None:   # (its 8 s without speech would end it, too)
            problems.append("the open turn does not end")
        if not d.hit():
            return ["the failure was not reached, so nothing was tested"]
        if not any("capture on null failed" in m for m in d.errors(since)):
            problems.append(f"no error names it; errors: {d.errors(since)}")
        since = len(d.events)
        d.v.press()
        time.sleep(0.3)
        d.v.release()
        if d.wait("turn", since, 5) is None:
            problems.append("a later turn does not end at its release")
    finally:
        d.v.close()
    return problems


def failed_reply_case(d: Daemon, press: bool) -> list[str]:
    """The LLM fails in mid-reply: the turn ends when its speech is played, or at once at a press."""
    problems: list[str] = []
    since = len(d.events)
    d.arm("llm.piece", 9)
    times: dict[str, float] = {}
    samples = [0]

    def on_audio(e: Event) -> None:
        times.setdefault("audio", time.monotonic())
        samples[0] += len(e["pcm"]) * 3 // 8
    d.v.on("audio_out", on_audio)
    d.v.on("turn", lambda e: times.setdefault("turn", time.monotonic()))
    d.speak(LONG)
    if d.wait("error", since, TURN_S) is None or not d.hit():
        return ["the failure was not reached, so nothing was tested"]
    if press:
        # the speech has begun and is not over: the press must end the turn, not the end of its audio
        if d.wait("audio_out", since, 10) is None:
            return ["no speech to interrupt, so nothing was tested"]
        time.sleep(0.2)
        if "turn" in times:
            return ["the turn had ended before the press, so nothing was tested"]
        t = time.monotonic()
        d.v.press()
        if d.wait("turn", since, 10) is None or times["turn"] - t > 0.5:
            problems.append(f"the turn ended {times.get('turn', t + 10) - t:.2f} s after the press")
        d.v.release()
        if (turn := d.wait("turn", since, 1)) is None or not turn["interrupted"]:
            problems.append("the turn is not marked as interrupted")
        with d.new:
            if not d.new.wait_for(lambda: sum(e["type"] == "turn" for e in d.events[since:]) >= 2, 10):
                problems.append("the turn of the press does not end")
    else:
        turn = d.wait("turn", since, TURN_S)
        if turn is None:
            return ["the turn does not end"]
        if turn["stop"] != "error" or turn["interrupted"]:
            problems.append(f"the turn's stop is {turn['stop']!r}, interrupted {turn['interrupted']}")
        # the audio plays in real time from its first block on; the block itself may be up to 0.3 s late
        if not samples[0]:
            return ["no speech, so nothing was tested"]
        played, took = samples[0] / 24000, times["turn"] - times["audio"]
        if took < played - 0.3:
            problems.append(f"the turn ended {took:.2f} s after its first audio, which lasts {played:.2f} s")
    recovers(d, problems)
    return problems


def client_reads_nothing_case(folder: str) -> list[str]:
    """A client that sends but reads nothing: the daemon ends after 30 s, instead of waiting for it for good."""
    path = os.path.join(folder, "sock")
    p = subprocess.Popen([BINARY, "serve", "--socket", path], cwd=PIPE)
    try:
        end = time.monotonic() + 10
        while not os.path.exists(path) and time.monotonic() < end:
            time.sleep(0.05)
        s = socket.socket(socket.AF_UNIX)
        s.connect(path)
        s.sendall(b'{"type": "config"}\n')
        f = s.makefile("rb")
        while b'"ready"' not in f.readline():
            pass
        # each line gets an error, which is not read: soon the daemon waits in a send
        s.settimeout(1.0)
        t = time.monotonic()
        try:
            while time.monotonic() - t < 60:
                try:
                    s.sendall(b'{"type": "nothing"}\n' * 100)
                except TimeoutError:
                    if p.poll() is not None:
                        break
        except OSError:   # it has ended the connection
            pass
        try:
            p.wait(5)
        except subprocess.TimeoutExpired:
            return ["the daemon still runs after 60 s"]
        took = time.monotonic() - t
        return [] if 25 < took < 45 and p.returncode == 0 else [f"it ended after {took:.0f} s with status {p.returncode}"]
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()


def tool_case(d: Daemon, answer: list[Any], mode: str) -> list[str]:
    answer[0] = mode
    problems: list[str] = []
    d.v.new_conversation()   # the tool question is the first one, as the model calls the tool most surely then
    turn, since = d.ask(TIME)
    answer[0] = "ok"
    if turn is None:
        return ["the turn does not end"]
    if not any(e["type"] == "tool_call" for e in d.events[since:]):
        return ["the model called no tool, so nothing was tested"]
    if turn["stop"] not in ("end", "token_limit") or not turn["reply"].strip():
        problems.append(f"the reply is {turn['reply']!r} ({turn['stop']})")
    recovers(d, problems)
    return problems


def main() -> int:
    wanted = sys.argv[1:]
    if not os.path.isfile(BINARY):
        print(f"no {BINARY}: run make failures")
        return 1
    failed, ran = 0, 0

    def report(name: str, problems: list[str]) -> None:
        nonlocal failed, ran
        ran += 1
        failed += bool(problems)
        print(("FAIL " if problems else "ok   ") + name + "".join(f"\n       {p}" for p in problems), flush=True)

    def chosen(name: str) -> bool:
        return not wanted or any(w in name for w in wanted)

    with tempfile.TemporaryDirectory(prefix="pi5peak-fail-") as folder:
        d: Daemon | None = None
        whole: bool | None = None
        for name, (point, n, how) in POINTS.items():
            if not chosen(name):
                continue
            try:
                # a whole sentence at once: without the early start
                if d is None or whole != (how == "whole") or not d.v.voice:
                    if d:
                        d.v.close()
                    whole = how == "whole"
                    d = Daemon(folder, {"incremental_words": 0} if whole else None)
                    d.v.open()
                problems = point_case(d, point, n, how)
            except Exception as e:   # e.g. the daemon ended: a new one for the next case
                problems = [f"{type(e).__name__}: {e}"]
            report(name, problems)
            if problems and d:   # whatever it left behind is not the next case's problem
                d.v.close()
                d = None
        if d:
            d.v.close()

        def attempt(name: str, case: Callable[[], list[str]]) -> None:
            """One of the cases below: an exception is its problem, and the next one still runs."""
            if not chosen(name):
                return
            try:
                problems = case()
            except Exception as e:
                problems = [f"{type(e).__name__}: {e}"]
            report(name, problems)

        def failed_reply(press: bool) -> list[str]:
            d = Daemon(folder)
            try:
                d.v.open()
                return failed_reply_case(d, press)
            finally:
                d.v.close()
        attempt("failed reply: its speech is played first", lambda: failed_reply(False))
        attempt("failed reply: a press ends it at once", lambda: failed_reply(True))

        if any(chosen(n) for n in ("tool: raises", "tool: takes too long")):
            answer: list[Any] = ["ok"]
            d = Daemon(folder, {"system_prompt": SYSTEM + " Nutze die verfügbaren Werkzeuge, wenn sie helfen."}, tool_policy="registry", tool_timeout_s=2.0)

            def get_time() -> str:
                "Gibt die aktuelle Uhrzeit zurück."
                if answer[0] == "raise":
                    raise OSError("made to fail: tool")
                if answer[0] == "hang":
                    time.sleep(6)
                return "14:32"
            d.v.tool(get_time)
            d.v.open()
            for name, mode in (("tool: raises", "raise"), ("tool: takes too long", "hang")):
                attempt(name, lambda mode=mode: tool_case(d, answer, mode))   # type: ignore[misc]
            d.v.close()

        attempt("microphone: fails in a hands-free turn", lambda: microphone_case(folder))

        def sound_device() -> list[str]:
            problems: list[str] = []
            d = Daemon(folder, {"playback": {"device": "null"}})
            try:
                d.v.open()
                since = len(d.events)
                d.speak(LONG)
                if d.wait("sentence", since, TURN_S) is None:
                    problems.append("no reply")
                d.arm("alsa.write", 5)
                if d.wait("turn", since, TURN_S) is None:
                    problems.append("the turn does not end")
                if not d.hit():
                    problems.append("the failure was not reached, so nothing was tested")
                if not any("playback on null failed" in m for m in d.errors(since)):
                    problems.append(f"no error names it; errors: {d.errors(since)}")
                recovers(d, problems, sound=False)   # playback stays off, as documented, but the turns go on
                return problems
            finally:
                d.v.close()
        attempt("sound device: fails while a reply plays", sound_device)

        def client_gone() -> list[str]:
            problems: list[str] = []
            d = Daemon(folder)
            try:
                d.v.open()
                since = len(d.events)
                d.speak(LONG)
                if d.wait("audio_out", since, TURN_S) is None:
                    problems.append("no reply")
                assert d.v._sock and d.v._proc
                d.v._sock.shutdown(2)   # as when the client's process ends
                try:
                    if (code := d.v._proc.wait(10)) != 0:
                        problems.append(f"the daemon ended with status {code}")
                except Exception:
                    problems.append("the daemon still runs after 10 s")
                d.v.close()
                d.v.open()
                recovers(d, problems)
                return problems
            finally:
                d.v.close()
        attempt("client: goes away in a reply", client_gone)
        attempt("client: reads nothing", lambda: client_reads_nothing_case(folder))
    print(f"{ran} cases, " + (f"{failed} FAILED" if failed else "all passed"))
    return 1 if failed or not ran else 0


if __name__ == "__main__":
    sys.exit(main())
