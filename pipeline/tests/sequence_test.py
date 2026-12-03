#!/usr/bin/env python3
"""Random sequences of actions on the daemon, through the adapter and as raw messages, without devices.

A sequence presses and releases (also twice, or without the other), sends speech, silence and noise faster
than real time, switches the mode, the wake word and the voice (also its language), begins conversations, adds
system messages, and sends messages that must be refused. Whatever came before:

- the daemon runs, and every refused message, and nothing else, gets an error that names its request;
- the turns end once each, in order: their numbers are 1, 2, 3, ... without a gap; with the button
  alone, there is one for each press that was followed by a release;
- at the end, a spoken question gets its transcript, an answer and speech, with no underrun. (The actions
  before it send audio faster than real time, so their turns may have underruns.)

A sequence is made from its seed alone, but when its actions meet the work of the daemon differs from
run to run. A sequence that failed is kept in tests/found_sequences/, and every run begins with all of those.

    python3 tests/sequence_test.py                            # those kept and a few fixed ones (make test)
    python3 tests/sequence_test.py --seconds N [--seed N]     # then new ones for N seconds, by hand
    python3 tests/sequence_test.py FILE...                    # only these sequences
"""
import argparse
import array
import glob
import json
import os
import random
import sys
import threading
import time
import wave
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
PIPE = os.path.dirname(HERE)
FOUND = os.path.join(HERE, "found_sequences")
sys.path.insert(0, os.path.join(PIPE, "python"))
from pi5peak import Pi5peak  # noqa: E402

SYSTEM = "Du bist ein freundlicher Sprachassistent. Antworte kurz auf Deutsch."
FIXED = [1, 2, 10, 11]   # the seeds of make test: the first two with the button alone, the first two with the hands-free mode
TURN_S = 60.0
Action = list[Any]
Event = dict[str, Any]

# raw lines, each with the request its error must name ("" if its type cannot be read)
BAD = [
    ("{", ""), ("[]", ""), ("nonsense", ""), ('{"type": 5}', ""), ('{"a": 1}', ""), ("[" * 500, ""), ('"\\ud800"', ""), ("\x00", ""),
    ('{"type": "nothing"}', "nothing"), ('{"type": "press", "x": 1}', "press"), ('{"type": "audio", "pcm": 5}', "audio"),
    ('{"type": "mode", "mode": "loud"}', "mode"), ('{"type": "wake_word", "wake_word": " , ?"}', "wake_word"),
    ('{"type": "voice"}', "voice"), ('{"type": "voice", "voice": "x", "language": "xx"}', "voice"),
    ('{"type": "begin", "tools": [{"name": ""}]}', "begin"), ('{"type": "begin", "system_promt": "x"}', "begin"),
    ('{"type": "tool_result", "id": "no such id", "result": 1}', "tool_result"), ('{"type": "tool_result", "id": "x"}', "tool_result"),
    ('{"type": "config", "mode": "vad"}', "config"), ('{"type": "inject", "text": {}}', "inject"),
]


def pcm(name: str) -> bytes:
    with wave.open(os.path.join(PIPE, "bench", "audio", name)) as w:
        return w.readframes(w.getnframes())


def make(seed: int) -> list[Action]:
    r = random.Random(seed)
    button_only = r.random() < 0.4
    out: list[Action] = []
    for _ in range(r.randrange(8, 25)):
        kind = r.choices(("press", "release", "speech", "silence", "noise", "wait", "bad", "voice", "begin", "inject", "wake", "mode"),
                         (20, 20, 16, 6, 3, 12, 8, 4, 4, 4, 0 if button_only else 4, 0 if button_only else 6))[0]
        if kind == "speech":
            out.append([kind, r.choice((1, 4, 13)), round(r.random(), 2), r.choice((0.3, 1.0, 2.5))])   # question, from, seconds
        elif kind in ("silence", "noise"):
            out.append([kind, r.choice((0.02, 0.7, 1.5))])
        elif kind == "wait":
            out.append([kind, r.choice((0.0, 0.01, 0.1, 0.4, 1.0, 2.5))])
        elif kind == "bad":
            out.append([kind, r.randrange(len(BAD))])
        elif kind == "voice":
            out.append([kind, r.choice(("Jette", "Henrik", "Henrik", "Zoey"))])   # Zoey: English, another model
        elif kind == "inject":
            out.append([kind, r.choice(("Heute scheint die Sonne.", "", "x" * 2000))])
        elif kind == "wake":
            out.append([kind, r.choice(("", "Computer", "Mond, Australien"))])
        elif kind == "mode":
            out.append([kind, r.choice(("vad", "vad", "push_to_talk"))])
        else:
            out.append([kind])
    return out


class Run:
    """One sequence on a daemon of its own."""

    def __init__(self) -> None:
        self.events: list[Event] = []
        self.new = threading.Condition()
        self.v = Pi5peak({"system_prompt": SYSTEM, "max_reply_tokens": 40}, log=lambda s: None)
        self.v.on("*", self._event)

    def _event(self, e: Event) -> None:
        with self.new:
            self.events.append(e)
            self.new.notify_all()

    def of(self, kind: str) -> list[Event]:
        with self.new:
            return [e for e in self.events if e["type"] == kind]

    def raw(self, line: str) -> None:
        sock = self.v._sock
        assert sock
        with self.v._wlock:   # whole lines, also beside an answer the adapter may send
            sock.sendall(line.encode("utf-8", "surrogatepass") + b"\n")

    def act(self, a: Action) -> None:
        v, kind = self.v, a[0]
        if kind == "press":
            v.press()
        elif kind == "release":
            v.release()
        elif kind == "speech":
            data = pcm(f"q{a[1]:02d}.wav")
            start = int(len(data) * a[2]) // 2 * 2
            data = data[start:start + int(a[3] * 32000)]
            for i in range(0, len(data), 2560):
                v.send_audio(data[i:i + 2560])
        elif kind == "silence":
            v.send_audio(bytes(int(a[1] * 16000) * 2))
        elif kind == "noise":
            r = random.Random(0)
            v.send_audio(array.array("h", (r.randrange(-900, 900) for _ in range(int(a[1] * 16000)))).tobytes())
        elif kind == "wait":
            time.sleep(a[1])
        elif kind == "bad":
            self.raw(BAD[a[1]][0])
        elif kind == "voice":
            v.set_voice(a[1])
        elif kind == "begin":
            v.new_conversation()
        elif kind == "inject":
            v.inject(a[1])
        elif kind == "wake":
            v.set_wake_word(a[1])
        elif kind == "mode":
            v.set_mode(a[1])
        else:
            raise ValueError(f"no action {kind!r}")

    def sequence(self, actions: list[Action]) -> list[str]:
        problems: list[str] = []
        held, pairs = False, 0
        button_only = not any(a[0] == "mode" for a in actions)
        for a in actions:
            self.act(a)
            if a[0] == "press":
                held = True
            elif a[0] == "release" and held:
                held, pairs = False, pairs + 1
        # back to the button, released: the open turn ends, whoever began it
        self.v.set_mode("push_to_talk")
        self.v.release()
        pairs += held
        self.v.set_wake_word("")
        self.v.set_voice("Jette")
        self.v.new_conversation()   # the question is the first one again, so its answer is known
        with self.new:   # all of the above is taken in order, so the last voice event comes after it
            self.new.wait_for(lambda: any(e["type"] == "voice" and e.get("name") == "Jette" for e in self.events[-200:]), 5)
        time.sleep(0.5)
        with self.new:
            n = len(self.events)
        data = pcm("q13.wav")
        self.v.press()
        t = time.monotonic()
        for i in range(0, len(data), 2560):
            self.v.send_audio(data[i:i + 2560])
            time.sleep(max(0.0, t + (i + 2560) / 32000 - time.monotonic()))
        self.v.release()

        def answered() -> Event | None:
            # an earlier turn may hold a part of the same question: its reply is interrupted by this press
            return next((e for e in self.events[n:] if e["type"] == "turn" and "Australien" in e["transcript"]
                         and e["stop"] != "interrupted" and not e["interrupted"]), None)
        with self.new:
            self.new.wait_for(lambda: answered() is not None, TURN_S)
            last = answered()
            after = self.events[n:]
        if last is None:
            problems.append(f"the question at the end is not answered in {TURN_S:g} s; turns since: "
                            f"{[(e['turn'], e['transcript'][:40], e['stop']) for e in after if e['type'] == 'turn']}")
        else:
            if last["stop"] not in ("end", "token_limit") or "Canberra" not in last["reply"]:
                problems.append(f"its answer is {last['reply']!r} ({last['stop']})")
            if not any(e["type"] == "audio_out" for e in after):
                problems.append("its answer has no speech")
            # tools/checks/sanitize.py's build makes speech about half as fast as it plays, so it always has some
            if last["underruns"] and os.environ.get("PI5PEAK_OTHER_BUILD") != "1":
                problems.append(f"its answer has {last['underruns']} underruns")
        numbers = [e["turn"] for e in self.of("turn")]
        if numbers != list(range(1, len(numbers) + 1)):
            problems.append(f"the turns that ended are {numbers}")
        if last is not None and button_only and len(numbers) != pairs + 1:
            problems.append(f"{len(numbers)} turns ended, for {pairs + 1} presses with a release")
        got = sorted(e.get("request") or "" for e in self.of("error"))
        want = sorted(BAD[a[1]][1] for a in actions if a[0] == "bad")
        if got != want:
            problems.append(f"errors for {got}, refused messages {want}: {[e['message'][:100] for e in self.of('error')]}")
        proc = self.v._proc
        if proc is None or proc.poll() is not None:
            problems.append(f"the daemon ended ({proc and proc.returncode})")
        return problems


def run(actions: list[Action]) -> list[str]:
    r = Run()
    try:
        r.v.open()
        problems = r.sequence(actions)
        proc = r.v._proc
        t = time.monotonic()
        r.v.close()
        if time.monotonic() - t > 5:
            problems.append(f"close() took {time.monotonic() - t:.1f} s")
        if proc is not None and proc.returncode != 0:
            problems.append(f"the daemon ended with status {proc.returncode}")
        return problems
    except Exception as e:   # e.g. the daemon ended in the sequence
        code = r.v._proc.poll() if r.v._proc else None
        r.v.close()
        return [f"{type(e).__name__}: {e} (the daemon's status: {code})"]


def main() -> int:
    ap = argparse.ArgumentParser(description="random sequences of actions on the daemon")
    ap.add_argument("--seconds", type=float, default=0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("files", nargs="*")
    args = ap.parse_args()
    fails = ran = 0

    def one(name: str, actions: list[Action], keep: bool) -> None:
        nonlocal fails, ran
        ran += 1
        problems = run(actions)
        if problems:
            fails += 1
            print(f"FAIL {name}: " + "\n     ".join(problems), flush=True)
            if keep:
                os.makedirs(FOUND, exist_ok=True)
                path = os.path.join(FOUND, name.replace(" ", "_") + ".json")
                with open(path, "w", encoding="utf-8") as f:
                    json.dump({"problems": problems, "actions": actions}, f, indent=1)
                    f.write("\n")
                print(f"     kept in {os.path.relpath(path, PIPE)}", flush=True)

    for path in args.files or sorted(glob.glob(os.path.join(FOUND, "*.json"))):
        with open(path, encoding="utf-8") as f:
            one(os.path.basename(path), json.load(f)["actions"], False)
    if not args.files:
        for seed in FIXED:
            one(f"seed {seed}", make(seed), False)
        if args.seconds:
            first = random.SystemRandom().randrange(10**6, 10**8) if args.seed is None else args.seed
            print(f"new sequences from seed {first}", flush=True)
            end = time.monotonic() + args.seconds
            while time.monotonic() < end:
                one(f"seed {first}", make(first), True)
                first += 1
    print(f"{ran} sequences, " + (f"{fails} FAILED" if fails else "all passed"))
    return 1 if fails or not ran else 0


if __name__ == "__main__":
    sys.exit(main())
