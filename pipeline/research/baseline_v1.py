#!/usr/bin/env python3
"""Baseline v1: the fair comparison. The same kinds of engines as baseline v0 (onnx-asr, llama.cpp,
xn-ptts), each tuned on the benchmark and given the whole CPU, one after another: the speech
recognizer transcribes after the release, the language model answers that transcript (the same
QAT Q4_0 weights pi5peak runs, with Gemma 4's MTP drafter, prompt caching across turns), and the
speech synthesizer starts the first sentence. TTFA_v1 = STT + LLM first sentence + TTS first chunk.

    python3 research/baseline_v1.py stt                       # every STT setting; the best one's transcripts
    python3 research/baseline_v1.py llm NAME [server args]    # one llama-server setting over the conversation
    python3 research/baseline_v1.py tts NAME                  # every TTS setting on the first sentences of run NAME
    python3 research/baseline_v1.py combine NAME              # the best of each stage

Results go to results/2026-11-26-baseline-v1/. Prerequisites: engines/stt/research/setup-reference.sh (onnx-asr),
engines/llm/research/setup-reference.sh (llama.cpp), engines/tts/research/setup-reference.sh (xn-ptts), and the
models (engines/llm/models/gemma-4-E2B-it-Q4_0.gguf and mtp-gemma-4-E2B-it-Q4_0.gguf, engines/tts/models/de with
model.q8.gguf and model.q4k.gguf: research/fetch_baseline_models.sh). Run one at a time, with the
governor at performance and nothing else running."""

import glob
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request

root = os.path.dirname(os.path.abspath(__file__)) + "/.."
inf = os.path.abspath(root + "/..")
out_dir = root + "/results/2026-11-26-baseline-v1"
# the benchmark's prompt (pi5peak bench without --tools, src/main.cpp kDefaultSystem)
SYSTEM = (
    "Du bist ein freundlicher Sprachassistent. Antworte kurz, in ganzen Sätzen und auf Deutsch. "
    "Verwende keine Aufzählungen, kein Markdown und keine Emojis."
)
MAX_REPLY = 120   # pi5peak bench: max_reply_tokens 120
wavs = sorted(glob.glob(root + "/bench/audio/q*.wav"))
# the abbreviations of pi5peak's sentence splitter (src/sentences.cpp), German part
ABBREV = {"z.b", "d.h", "u.a", "bzw", "ca", "dr", "prof", "nr", "usw", "etc", "vgl", "evtl", "ggf", "inkl",
          "bspw", "jan", "feb", "mio", "mrd", "str", "tel", "z", "u"}


def sentence_end(s: str) -> int:
    """The end of the first complete sentence of s, or -1: pi5peak's rule (src/sentences.cpp), so
    the baseline hands a sentence to TTS as early as pi5peak does: at . ! ? or a newline after
    some content, not after a digit or a known abbreviation, not inside an ellipsis."""
    content = False
    for i, c in enumerate(s):
        if c.isalnum():
            content = True
            continue
        if not content:
            continue
        if c == "\n":
            return i + 1
        if c in "!?":
            e = i + 1
            while e < len(s) and s[e] in "!?":
                e += 1
            return e
        if c == ".":
            if i > 0 and s[i - 1].isdigit():
                continue
            if i + 1 < len(s) and s[i + 1] == ".":
                continue
            a = i
            while a > 0 and (s[a - 1].isalpha() or s[a - 1] == "."):
                a -= 1
            if s[a:i].lower().rstrip(".") in ABBREV:
                continue
            if i + 1 >= len(s) and i > 0 and s[i - 1].isalpha() and (i < 2 or not s[i - 2].isalnum()):
                return -1   # a one-letter word may begin "d.h.": wait for the next piece
            return i + 1
    return -1


def median(v: list[float]) -> float:
    return statistics.median(v)


def stt() -> None:
    """onnx-asr int8 and fp32 on 2, 3 and 4 threads (each warmed up): the fastest by median."""
    py = f"""
import json, sys, time, os, onnx_asr, soundfile as sf, onnxruntime as rt
os.environ.setdefault("HF_HOME", "{inf}/engines/stt/models/hf")
path = "{inf}/engines/stt/models/hf/hub/models--istupakov--parakeet-tdt-0.6b-v3-onnx/snapshots/8f23f0c03c8761650bdb5b40aaf3e40d2c15f1ce"
q = None if sys.argv[1] == "fp32" else sys.argv[1]
so = rt.SessionOptions(); so.intra_op_num_threads = int(sys.argv[2]); so.inter_op_num_threads = 1
m = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", path, quantization=q, sess_options=so)
for p in sys.argv[3:4] + sys.argv[3:]:   # the first one twice: a warm-up
    a, sr = sf.read(p, dtype="float32")
    t0 = time.perf_counter(); txt = m.recognize(a, sample_rate=sr); dt = time.perf_counter() - t0
    print(json.dumps({{"wav": os.path.basename(p), "text": txt, "ms": dt * 1000}}, ensure_ascii=False), flush=True)
"""
    env = dict(os.environ, HF_HOME=f"{inf}/engines/stt/models/hf")
    best = None
    with open(out_dir + "/stt.tsv", "w", encoding="utf-8") as f:
        f.write("quant\tthreads\tmedian_ms\tmin_ms\tmax_ms\n")
        for quant in ("int8", "fp32"):
            for th in (2, 3, 4):
                out = subprocess.run([f"{inf}/engines/stt/third_party/venv/bin/python", "-c", py, quant, str(th)] + wavs,
                                     capture_output=True, text=True, env=env, check=True).stdout
                rows = [json.loads(x) for x in out.splitlines() if x.startswith("{")][1:]
                ms = [r["ms"] for r in rows]
                f.write(f"{quant}\t{th}\t{median(ms):.0f}\t{min(ms):.0f}\t{max(ms):.0f}\n")
                print(f"stt {quant} {th} threads: median {median(ms):.0f} ms", flush=True)
                if best is None or median(ms) < best[0]:
                    best = (median(ms), quant, th, rows)
    assert best is not None
    with open(out_dir + "/stt_best.json", "w", encoding="utf-8") as f:
        json.dump({"quant": best[1], "threads": best[2], "turns": best[3]}, f, ensure_ascii=False, indent=1)
    print(f"best: {best[1]} on {best[2]} threads, median {best[0]:.0f} ms")


def post(url: str, body: dict) -> bytes:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return r.read()


def llm(name: str, server_args: list[str]) -> None:
    """One llama-server setting over the benchmark conversation (the STT's best transcripts, one
    conversation, the full replies kept in it): time from the request to the end of the first
    sentence (first_sentence_ms), and to the first token."""
    turns = json.load(open(out_dir + "/stt_best.json", encoding="utf-8"))["turns"]
    cpp = f"{inf}/engines/llm/third_party/llama.cpp/build/bin"
    port = 8093
    log = open(f"{out_dir}/llm_{name}.server.log", "w")
    srv = subprocess.Popen([f"{cpp}/llama-server", "-m", f"{inf}/engines/llm/models/gemma-4-E2B-it-Q4_0.gguf", "-c", "4096",
                            "--host", "127.0.0.1", "--port", str(port), "--jinja", "-np", "1",
                            # the full sliding-window cache: without it a turn reads the previous answer again
                            "--swa-full"] + server_args,
                           stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, LD_LIBRARY_PATH=cpp))
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(300):
            try:
                if b"ok" in urllib.request.urlopen(base + "/health", timeout=2).read():
                    break
            except Exception:
                pass
            if srv.poll() is not None:
                sys.exit(f"llama-server ended (code {srv.returncode}); see {log.name}")
            time.sleep(1)
        kw = {"temperature": 0, "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": True}
        post(base + "/v1/chat/completions", dict(kw, messages=[{"role": "user", "content": "Hallo"}], max_tokens=4))   # warm-up
        msgs = [{"role": "system", "content": SYSTEM}]
        # the system prompt is decoded before the first question, as pi5peak's begin() does
        post(base + "/v1/chat/completions", dict(kw, messages=msgs + [{"role": "user", "content": "."}], max_tokens=1))
        rows = []
        for i, t in enumerate(turns):
            msgs.append({"role": "user", "content": t["text"]})
            req = urllib.request.Request(base + "/v1/chat/completions", headers={"Content-Type": "application/json"},
                                         data=json.dumps(dict(kw, messages=msgs, max_tokens=MAX_REPLY, stream=True,
                                                              timings_per_token=False)).encode())
            t0 = time.perf_counter()
            text, first_tok, first_sent, timings = "", -1.0, -1.0, {}
            with urllib.request.urlopen(req, timeout=600) as r:
                for raw in r:
                    line = raw.decode("utf-8").strip()
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    d = json.loads(line[6:])
                    if d.get("timings"):
                        timings = d["timings"]
                    ch = d.get("choices") or [{}]
                    piece = (ch[0].get("delta") or {}).get("content") or ""
                    if piece:
                        now = (time.perf_counter() - t0) * 1000
                        if first_tok < 0:
                            first_tok = now
                        text += piece
                        if first_sent < 0 and sentence_end(text) >= 0:
                            first_sent = now
            if first_sent < 0:
                first_sent = (time.perf_counter() - t0) * 1000   # the whole reply is one sentence
            msgs.append({"role": "assistant", "content": text})
            rows.append({"turn": i + 1, "question": t["text"], "first_token_ms": first_tok, "first_sentence_ms": first_sent,
                         "prompt_n": timings.get("prompt_n"), "cache_n": timings.get("cache_n"),
                         "draft_n": timings.get("draft_n"), "draft_accepted": timings.get("draft_n_accepted"),
                         "reply": text, "first_sentence": text[: max(sentence_end(text), 0)] or text})
            print(f"{name} turn {i + 1}: first sentence {first_sent:.0f} ms ({text[:50]!r})", flush=True)
    finally:
        srv.terminate()
        srv.wait(30)
    fs = [r["first_sentence_ms"] for r in rows]
    json.dump({"name": name, "server_args": server_args, "turns": rows}, open(f"{out_dir}/llm_{name}.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"MEDIAN {name}: first sentence {median(fs):.0f} ms, first token {median([r['first_token_ms'] for r in rows]):.0f} ms")


def tts(name: str) -> None:
    """xn-ptts q8_0 and q4k on 2, 3 and 4 threads, the first sentence of each turn of run NAME:
    its first-chunk time (the CLI's own, the model load not counted)."""
    import re
    rows = json.load(open(f"{out_dir}/llm_{name}.json", encoding="utf-8"))["turns"]
    ptts = f"{inf}/engines/tts/third_party/xn-ptts/target/release/ptts"
    results = {}
    with open(out_dir + "/tts.tsv", "w", encoding="utf-8") as f:
        f.write("quant\tthreads\tmedian_ms\tmin_ms\tmax_ms\n")
        for quant, weights in (("q8_0", "model.q8.gguf"), ("q4k", "model.q4k.gguf")):
            for th in (2, 3, 4):
                ms = []
                for r in rows:
                    p = subprocess.run([ptts, "-m", f"{inf}/engines/tts/models/de", "--weights", weights, "--quant", quant,
                                        "--threads", str(th), "--lang", "de", "-v",
                                        f"{inf}/engines/tts/models/voices/4Mn9VfG2wsLLEzi5.safetensors",
                                        "-o", out_dir + "/tts_tmp.wav", r["first_sentence"]],
                                       capture_output=True, text=True, check=True)
                    m = re.search(r"first[ _]chunk[^0-9]*([0-9.]+)\s*ms", p.stderr + p.stdout, re.I)
                    if not m:
                        sys.exit(f"xn-ptts reported no first-chunk time:\n{p.stderr[-500:]}")
                    ms.append(float(m.group(1)))
                results[(quant, th)] = ms
                f.write(f"{quant}\t{th}\t{median(ms):.0f}\t{min(ms):.0f}\t{max(ms):.0f}\n")
                print(f"tts {quant} {th} threads: median {median(ms):.0f} ms", flush=True)
    os.remove(out_dir + "/tts_tmp.wav")
    best = min(results, key=lambda k: median(results[k]))
    json.dump({"quant": best[0], "threads": best[1], "ms": results[best]}, open(out_dir + "/tts_best.json", "w"), indent=1)
    print(f"best: {best[0]} on {best[1]} threads, median {median(results[best]):.0f} ms")


def combine(name: str) -> None:
    s = json.load(open(out_dir + "/stt_best.json", encoding="utf-8"))
    ll = json.load(open(f"{out_dir}/llm_{name}.json", encoding="utf-8"))
    t = json.load(open(out_dir + "/tts_best.json"))
    with open(out_dir + "/baseline_v1.tsv", "w", encoding="utf-8") as f:
        f.write(f"# STT onnx-asr {s['quant']} {s['threads']} threads; LLM llama-server {' '.join(ll['server_args'])}; "
                f"TTS xn-ptts {t['quant']} {t['threads']} threads\n")
        f.write("turn\tstt_ms\tllm_first_sentence_ms\ttts_first_ms\tTTFA_ms\ttranscript\treply\n")
        tot = []
        for st, lr, tm in zip(s["turns"], ll["turns"], t["ms"]):
            ttfa = st["ms"] + lr["first_sentence_ms"] + tm
            tot.append(ttfa)
            f.write(f"{lr['turn']}\t{st['ms']:.0f}\t{lr['first_sentence_ms']:.0f}\t{tm:.0f}\t{ttfa:.0f}\t{st['text']}\t{lr['reply']}\n")
        f.write(f"MEDIAN TTFA_v1 {median(tot):.0f} ms (STT {median([x['ms'] for x in s['turns']]):.0f}, "
                f"LLM first sentence {median([x['first_sentence_ms'] for x in ll['turns']]):.0f}, TTS {median(t['ms']):.0f})\n")
    print(open(out_dir + "/baseline_v1.tsv", encoding="utf-8").read())


if __name__ == "__main__":
    os.makedirs(out_dir, exist_ok=True)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "stt":
        stt()
    elif cmd == "llm" and len(sys.argv) > 2:
        llm(sys.argv[2], sys.argv[3:])
    elif cmd == "tts" and len(sys.argv) > 2:
        tts(sys.argv[2])
    elif cmd == "combine" and len(sys.argv) > 2:
        combine(sys.argv[2])
    else:
        sys.exit(__doc__)
