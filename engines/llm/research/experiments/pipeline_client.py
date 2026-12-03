#!/usr/bin/env python3
"""Simulated voice pipeline against `g4 serve`: STT partials word by word, final after an
endpoint delay, sentences "spoken" by a fake TTS; optional barge-in after the first sentence.
Measures, on the client side, the time from the final transcript to the first sentence."""

import json
import socket
import sys
import time
import statistics

HOST, PORT = "127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 8765
WORD_S, ENDPOINT_S = 0.33, 0.30
questions = [
    line.strip()
    for line in open("bench/conversation.txt")
    if line.strip() and not line.startswith("#")
]
barge_in_turns = {3, 8}  # interrupt after the first sentence in these turns

s = socket.create_connection((HOST, PORT))
s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
f = s.makefile("r")


def send(obj):
    s.sendall((json.dumps(obj) + "\n").encode())


def recv():
    return json.loads(f.readline())


print("server:", recv())
send({"type": "reset"})
while recv()["type"] != "ready":
    pass
ttfs = []
for i, q in enumerate(questions):
    words = q.split(" ")
    for w in range(1, len(words) + 1):
        send({"type": "partial", "text": " ".join(words[:w])})
        time.sleep(WORD_S)
    time.sleep(ENDPOINT_S)
    t0 = time.monotonic()
    send({"type": "final", "text": q})
    first = None
    spoken = ""
    done = None
    while True:
        m = recv()
        if m["type"] == "sentence":
            if first is None:
                first = (time.monotonic() - t0) * 1000
                spoken = m["text"]
                if i in barge_in_turns:
                    send({"type": "interrupt", "spoken": spoken})
            elif i not in barge_in_turns:
                spoken += " " + m["text"]
        elif m["type"] == "done":
            done = m
            break
        elif m["type"] == "error":
            print("ERROR", m)
            break
    ttfs.append(first if first is not None else float("nan"))
    print(
        f"{i:2d} first sentence {first:6.0f} ms  stop {done['stop']:12s} spec {done['spec_tokens']:2d}  | {spoken[:110]}"
    )
print(
    f"client-side time to first sentence: median {statistics.median(ttfs):.0f} ms, mean {statistics.mean(ttfs):.0f} ms"
)
# after a barge-in the model must only remember what was spoken: ask about it
send({"type": "final", "text": "What was the last thing you said to me?"})
out = ""
while True:
    m = recv()
    if m["type"] == "token":
        out += m["text"]
    if m["type"] == "done":
        break
print("memory check:", out.strip()[:200])
