"""Edge cases against a running `g4 serve` (manual, not in make test): a malformed escape, an
interrupt right after a final, a disconnect mid-reply, a line that is not JSON (an HTTP request),
a line that never ends, and a system prompt too long for the context. Exits 1 on the first broken expectation.

    ./build/g4 serve models/gemma4-e2b.g4w --ctx 512 --kvdir - --listen 127.0.0.1:8799 &
    python3 tests/server_edge.py 8799

A small --ctx keeps the too-long system prompt fast (it fails once the context is full)."""

import json
import socket
import sys
import time

port = int(sys.argv[1])


def fail(what):
    print("FAIL", what)
    sys.exit(1)


def conn():
    s = socket.create_connection(("127.0.0.1", port), timeout=120)
    f = s.makefile("r", encoding="utf-8")
    m = json.loads(f.readline())
    if m.get("type") != "ready":
        fail("no ready on connect: %r" % m)
    return s, f


def hang_up(s, f):
    """Close both: the socket stays open while its file object lives."""
    f.close()
    s.close()


def send(s, o):
    s.sendall((o if isinstance(o, str) else json.dumps(o)).encode() + b"\n")


def until_done(f):
    """Messages up to and including done."""
    msgs = []
    while True:
        line = f.readline()
        if not line:
            fail("connection closed before done: %r" % msgs)
        m = json.loads(line)
        msgs.append(m)
        if m["type"] == "done":
            return msgs


s, f = conn()
print("1 connected")
# malformed: an error, no crash
send(s, '{"type":"partial","text":"bad \\uZZZZ escape"}')
m = json.loads(f.readline())
if m["type"] != "error":
    fail("malformed escape: want an error, got %r" % m)
print("1 malformed escape:", m["message"])

# surrogate pair via json.dumps, then an interrupt at once: must cancel that reply
send(s, {"type": "final", "text": "Say hello in German \U0001f600"})
send(s, {"type": "interrupt", "spoken": ""})
t0 = time.time()
done = until_done(f)[-1]
print("2 done after %.2fs" % (time.time() - t0), done)
if done.get("stop") != "interrupted":
    fail("interrupt right after a final: want stop interrupted, got %r" % done)

send(s, {"type": "final", "text": "Count from one to thirty in words."})
for _ in range(5):
    print("3", f.readline().strip()[:80])
hang_up(s, f)  # disconnect mid-reply
time.sleep(1.0)

s, f = conn()
print("4 reconnected")
send(s, {"type": "final", "text": "What is two plus two?"})
msgs = until_done(f)
out = "".join(m["text"] for m in msgs if m["type"] == "token").strip()
print("5", out[:120], msgs[-1]["stop"])
if not out or msgs[-1]["stop"] not in ("end_of_turn", "token_limit"):
    fail("reply after a reconnect: %r" % msgs[-1])

# not this protocol: an error, then the connection is closed
send(s, "POST / HTTP/1.1")
m = json.loads(f.readline())
if m["type"] != "error":
    fail("HTTP line: want an error, got %r" % m)
if f.readline() != "":
    fail("HTTP line: the connection stayed open")
print("6 HTTP line closed the connection:", m["message"])
hang_up(s, f)

# a line that never ends: an error once it passes 1 MiB, then the connection is closed
s, f = conn()
s.sendall(b"{" + b" " * (1 << 20))
m = json.loads(f.readline())
if m["type"] != "error":
    fail("endless line: want an error, got %r" % m)
if f.readline() != "":
    fail("endless line: the connection stayed open")
print("6b endless line closed the connection:", m["message"])
hang_up(s, f)

# a system prompt too long for the context fails; the server must survive the next connection
s, f = conn()
send(s, {"type": "system", "text": "word " * 5000})
m = json.loads(f.readline())
if m["type"] != "error":
    fail("too-long system prompt: want an error, got %r" % m)
print("7 too-long system prompt:", m["message"])
hang_up(s, f)
time.sleep(0.5)
s, f = conn()
send(s, {"type": "system", "text": "Answer briefly."})
m = json.loads(f.readline())
if m["type"] != "ready":
    fail("system after a failed one: want ready, got %r" % m)
send(s, {"type": "final", "text": "Hello!"})
msgs = until_done(f)
if msgs[-1]["stop"] not in ("end_of_turn", "token_limit"):
    fail("reply after a failed system prompt: %r" % msgs[-1])
print("8 the server survived a failed system prompt")
hang_up(s, f)
print("PASS")
