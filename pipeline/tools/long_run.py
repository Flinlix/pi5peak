#!/usr/bin/env python3
"""Long conversation: memory and TTFA over many turns, through the adapter (no devices).

The 15 benchmark questions are spoken in a loop in real time (button held, released 300 ms
after the speech). Every third turn is interrupted: the next question starts 1.5 s after the
reply became audible. With get_time / get_date as tools (registry) and the tools prompt, so
tool turns happen. The LLM context (4096 tokens, eviction from 3072) fills about every 25-35
turns, so a run of 200 turns goes through eviction many times. After every turn: the daemon's
RSS, peak RSS (VmHWM), swap, and the system's MemAvailable.

    python3 tools/long_run.py [turns] [out.tsv]      # default 200, results/long_run.tsv
"""

import os
import sys
import threading
import time
import wave
from typing import Any

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python")
)
from pi5peak import Event, Pi5peak  # noqa: E402 (after the path to the checkout's package)

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
OUT = (
    sys.argv[2] if len(sys.argv) > 2 else os.path.join(root, "results", "long_run.tsv")
)
SYSTEM = (
    open(os.path.join(root, "bench", "tools_system.txt"), encoding="utf-8")
    .read()
    .strip()
)
wavs = sorted(
    f
    for f in os.listdir(os.path.join(root, "bench", "audio"))
    if f.startswith("q") and f.endswith(".wav")
)
pcms: list[bytes] = []
for f in wavs:
    with wave.open(os.path.join(root, "bench", "audio", f)) as w:
        pcms.append(
            w.readframes(w.getnframes())
        )  # each file ends in the 300 ms of silence before the release


def status(pid: int) -> dict[str, float]:
    d: dict[str, float] = {}
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            k, _, v = line.partition(":")
            if k in ("VmRSS", "VmHWM", "VmSwap"):
                d[k] = int(v.split()[0]) / 1024
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                d["MemAvailable"] = int(line.split()[1]) / 1024
    return d


v = Pi5peak({"system_prompt": SYSTEM}, tool_policy="registry")


@v.tool
def get_time() -> str:
    "Gibt die aktuelle Uhrzeit zurück (Stunden:Minuten)."
    return time.strftime("%H:%M")


@v.tool
def get_date() -> str:
    "Gibt das heutige Datum zurück."
    return time.strftime("%d.%m.%Y")


turns: list[tuple[Event, dict[str, float]]] = []
errors: list[str] = []
cond, audible_ev = threading.Condition(), threading.Event()


def daemon_pid() -> int:
    # the adapter does not publish its daemon's pid; this measurement tool reads it (the memory
    # in /proc is the daemon's, not this process's)
    assert v._proc is not None
    return v._proc.pid


def on_turn(e: Event) -> None:
    s = status(daemon_pid())
    with cond:
        turns.append((e, s))
        cond.notify_all()


v.on("turn", on_turn)
v.on("audio_out", lambda e: audible_ev.set())


def on_error(e: Event) -> None:
    errors.append(e["message"])
    print("ERROR:", e["message"], flush=True)


v.on("error", on_error)
v.open()
pid = daemon_pid()
s0 = status(pid)
print(
    f"loaded: RSS {s0['VmRSS']:.0f} MiB, available {s0['MemAvailable']:.0f} MiB",
    flush=True,
)
out = open(OUT, "w", encoding="utf-8")
out.write(
    "turn\tq\tinterrupted_by_us\tinterrupted\tstop\ttool_calls\taudible_ms\tstt_ms\trss_mb\thwm_mb\tswap_mb\tavail_mb\ttranscript\treply\theard\n"
)
t_start = time.time()
written = 0


def flush_turns() -> None:
    global written
    while written < len(turns):
        e, s = turns[written]
        k = written
        ms = e["ms_from_release"]
        out.write(
            f"{k + 1}\t{wavs[k % len(wavs)]}\t{int(k % 3 == 2)}\t{int(e['interrupted'])}\t{e['stop']}\t{e['tool_calls']}\t"
            f"{ms['audible']:.0f}\t{ms['stt']:.0f}\t{s['VmRSS']:.1f}\t{s['VmHWM']:.1f}\t{s.get('VmSwap', 0):.1f}\t{s['MemAvailable']:.0f}\t"
            f"{e['transcript']}\t{e['reply'].replace(chr(10), ' ')}\t{e['heard'].replace(chr(10), ' ') if e['interrupted'] else ''}\n"
        )
        out.flush()
        if (k + 1) % 10 == 0:
            print(
                f"turn {k + 1}: RSS {s['VmRSS']:.0f} MiB, peak {s['VmHWM']:.0f} MiB, audible {ms['audible']:.0f} ms, "
                f"{(time.time() - t_start) / 60:.1f} min",
                flush=True,
            )
        written += 1


for i in range(N):
    pcm = pcms[i % len(pcms)]
    v.press()
    t1 = time.time()
    for j in range(0, len(pcm), 2560):  # 80 ms blocks in real time
        v.send_audio(pcm[j : j + 2560])
        time.sleep(max(0, t1 + (j + 2560) / 32000 - time.time()))
    audible_ev.clear()  # the turn before ended (or was dropped by the press): audio now is this reply's
    v.release()
    if i % 3 == 2 and i < N - 1 and audible_ev.wait(20):
        time.sleep(
            1.5
        )  # barge-in: the next question 1.5 s after the reply became audible
    else:

        def arrived(i: int = i) -> bool:
            return len(turns) > i

        with cond:  # this turn's own event (an interrupted turn's event comes after the next press)
            if not cond.wait_for(arrived, 120):
                print(f"turn {i + 1}: no turn event within 120 s", flush=True)
        time.sleep(1.0)
    flush_turns()
deadline = time.time() + 60
while len(turns) < N and time.time() < deadline:
    time.sleep(0.2)
flush_turns()
s1 = status(pid)
v.close()

aud = sorted(
    e["ms_from_release"]["audible"]
    for e, _ in turns
    if e["ms_from_release"]["audible"] >= 0
)
first, last = [e for e, _ in turns[:30]], [e for e, _ in turns[-30:]]


def med(xs: list[Any]) -> Any:
    return sorted(xs)[len(xs) // 2] if xs else -1


summary = (
    f"SUMMARY turns {len(turns)}/{N}, {(time.time() - t_start) / 60:.1f} min; RSS loaded {s0['VmRSS']:.0f} MiB, "
    f"end {s1['VmRSS']:.0f} MiB, peak (VmHWM) {s1['VmHWM']:.0f} MiB, swap {s1.get('VmSwap', 0):.0f} MiB, "
    f"min MemAvailable {min(s['MemAvailable'] for _, s in turns):.0f} MiB; audible median {med(aud):.0f} ms "
    f"(turns 1-30 {med([e['ms_from_release']['audible'] for e in first]):.0f}, last 30 "
    f"{med([e['ms_from_release']['audible'] for e in last]):.0f}); stops "
    f"{ {s: sum(1 for e, _ in turns if e['stop'] == s) for s in set(e['stop'] for e, _ in turns)} }; "
    f"tool turns {sum(1 for e, _ in turns if e['tool_calls'])}; errors {len(errors)}"
)
out.write(summary + "\n")
out.close()
print(summary, flush=True)
