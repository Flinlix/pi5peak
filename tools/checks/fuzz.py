#!/usr/bin/env python3
"""make fuzz: random broken input for the code that reads outside data (tools/checks/fuzz_inputs.cpp).

For each kind of input (a WAV file, the model files' formats, JSON, text, ...) small valid files are
made, changed at random and read by a build with AddressSanitizer and UndefinedBehaviorSanitizer. Each must be
read or refused with an error. A crash, a sanitizer's report, a leak, an allocation above 512 MB (the
files have a few KB) or 10 s on one file is a failure. Failures with the same report count as one; its
shortest input goes to tools/checks/found_inputs/KIND/, and make test reads all of those on every run.

    python3 tools/checks/fuzz.py [--seconds N] [--seed N] [--models] [KIND...]   # by hand: N seconds a kind (60)
    python3 tools/checks/fuzz.py --replay          # only the seeds and tools/checks/found_inputs (make test)

--models also sends the texts through the tokenizers of the installed models.
"""
import argparse
import collections
import concurrent.futures
import glob
import hashlib
import io
import json
import os
import pickle
import random
import re
import struct
import subprocess
import sys
import tempfile
import time
import types
import zipfile
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "build", "fuzz")
FOUND = os.path.join(ROOT, "tools", "checks", "found_inputs")
SOURCES = ["tools/checks/fuzz_inputs.cpp", *(f"engines/common/src/{n}.cpp" for n in ("json", "threadpool")),
           *(f"engines/stt/src/{n}.cpp" for n in ("audio", "ckpt", "kernels", "model")),
           *(f"engines/tts/src/{n}.cpp" for n in ("kernels", "model", "normalize", "safetensors", "tokenizer")),
           *(f"engines/llm/src/{n}.cpp" for n in ("gguf", "tokenizer", "tools", "weightfile")),
           *(f"pipeline/src/{n}.cpp" for n in ("sentences", "wake"))]
FLAGS = ["-O1", "-g", "-std=c++17", "-pthread", "-mcpu=cortex-a76", "-fno-omit-frame-pointer",
         "-fsanitize=address,undefined,float-cast-overflow", "-fno-sanitize-recover=all", f"-I{ROOT}/engines/common/include"]
BATCH = 100   # files one process reads


def build() -> str:
    """The sanitized reader, its objects built again when a source or any header is newer."""
    os.makedirs(OUT, exist_ok=True)
    headers = [f for p in ("engines/stt/src", "engines/tts/src", "engines/llm/src", "engines/common/include/common", "pipeline/src") for e in ("h", "inc") for f in glob.glob(f"{ROOT}/{p}/*.{e}")]
    newest = max(os.path.getmtime(f) for f in [*headers, os.path.abspath(__file__)])

    def compile_one(source: str) -> str:
        src, obj = os.path.join(ROOT, source), os.path.join(OUT, source.replace("/", "_") + ".o")
        if not os.path.isfile(obj) or os.path.getmtime(obj) < max(newest, os.path.getmtime(src)):
            subprocess.run(["g++", *FLAGS, "-c", src, "-o", obj + ".tmp"], check=True)
            os.replace(obj + ".tmp", obj)   # an interrupted build leaves no half object
        return obj
    with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
        objects = list(pool.map(compile_one, SOURCES))
    binary = os.path.join(OUT, "fuzz_inputs")
    if not os.path.isfile(binary) or os.path.getmtime(binary) < max(map(os.path.getmtime, objects)):
        subprocess.run(["g++", *FLAGS, *objects, "-o", binary + ".tmp"], check=True)
        os.replace(binary + ".tmp", binary)
    return binary


# ---------------------------------------------------------------- the valid files

def wav_file(fmt: int, channels: int, bits: int, data: bytes, extensible: bool = False) -> bytes:
    body = struct.pack("<HHIIHH", 0xFFFE if extensible else fmt, channels, 16000, 16000 * channels * bits // 8, channels * bits // 8, bits)
    if extensible:
        body += struct.pack("<HHIH", 22, bits, 0, fmt) + bytes(14)
    chunks = b"fmt " + struct.pack("<I", len(body)) + body + b"LIST" + struct.pack("<I", 3) + b"abc\0" + b"data" + struct.pack("<I", len(data)) + data
    return b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WAVE" + chunks


def ckpt_file() -> bytes:
    """A checkpoint as torch.save writes it (an uncompressed zip with a pickle), without torch."""
    torch, utils = types.ModuleType("torch"), types.ModuleType("torch._utils")

    class FloatStorage:
        pass

    def _rebuild_tensor_v2(*args: Any) -> None:
        pass
    FloatStorage.__module__, FloatStorage.__qualname__ = "torch", "FloatStorage"
    _rebuild_tensor_v2.__module__, _rebuild_tensor_v2.__qualname__ = "torch._utils", "_rebuild_tensor_v2"
    torch.FloatStorage, torch._utils = FloatStorage, utils   # type: ignore[attr-defined]
    utils._rebuild_tensor_v2 = _rebuild_tensor_v2   # type: ignore[attr-defined]

    class Storage:
        pass

    class Tensor:
        def __init__(self, shape: tuple[int, ...], stride: tuple[int, ...]) -> None:
            self.args = (Storage(), 0, shape, stride, False, collections.OrderedDict())

        def __reduce__(self) -> Any:
            return _rebuild_tensor_v2, self.args

    class Pickler(pickle.Pickler):
        def persistent_id(self, obj: Any) -> Any:
            return ("storage", FloatStorage, "0", "cpu", 8) if isinstance(obj, Storage) else None
    pkl, out = io.BytesIO(), io.BytesIO()
    old = {n: sys.modules.get(n) for n in ("torch", "torch._utils")}
    sys.modules.update({"torch": torch, "torch._utils": utils})
    try:
        Pickler(pkl, 2).dump({"a": Tensor((2, 4), (4, 1)), "b": Tensor((4, 2), (1, 4)), "c": Tensor((8, 2), (0, 1)), "n": 70000, "x": [1.5, None, 2**40]})
    finally:
        for n, m in old.items():
            if m is None:
                del sys.modules[n]
            else:
                sys.modules[n] = m
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for name, data in (("archive/data.pkl", pkl.getvalue()), ("archive/data/0", struct.pack("<8f", *range(8)))):
            z.writestr(zipfile.ZipInfo(name), data)   # ZipInfo: a fixed date, the same file every time
    return out.getvalue()


def safetensors_file() -> bytes:
    data = struct.pack("<4f", 1, 2, 3, 4) + bytes(range(6)) + bytes(range(4))
    head = json.dumps({"__metadata__": {"k": "v"}, "a": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]},
                       "b": {"dtype": "F16", "shape": [3], "data_offsets": [16, 22]},
                       "c": {"dtype": "BF16", "shape": [2, 1], "data_offsets": [22, 26]}}).encode()
    return struct.pack("<Q", len(head)) + head + data


def g4w_file() -> bytes:
    head = struct.pack("<III", 0x31573447, 1, 2)
    return (head + struct.pack("<56sQQ4i", b"a", 192, 8, 1, 2, 3, 4) + struct.pack("<56sQQ4i", b"b", 256, 4, 0, 0, 0, 0)
            + bytes(4) + b"abcdefgh" + bytes(56) + b"1234")


def gguf_file() -> bytes:
    def s(t: str) -> bytes:
        return struct.pack("<Q", len(t)) + t.encode()
    kv = [s("s") + struct.pack("<I", 8) + s("text"), s("i") + struct.pack("<IQ", 10, 7), s("f") + struct.pack("<If", 6, 1.5),
          s("as") + struct.pack("<IIQ", 9, 8, 2) + s("x") + s("yz"), s("ai") + struct.pack("<IIQ3i", 9, 5, 3, 1, -2, 3),
          s("af") + struct.pack("<IIQ2d", 9, 12, 2, 0.5, 2.5), s("general.alignment") + struct.pack("<II", 4, 32)]
    tensors = s("t0") + struct.pack("<IQIQ", 1, 4, 0, 0) + s("t1") + struct.pack("<IQQIQ", 2, 32, 1, 8, 32)
    head = struct.pack("<IIQQ", 0x46554747, 3, 2, len(kv)) + b"".join(kv) + tensors
    return head + bytes(-len(head) % 32) + struct.pack("<4f", 1, 2, 3, 4) + bytes(16) + bytes(range(34))


def made(binary: str, kind: str) -> bytes:
    """A small valid weight file, written by the engine's own code."""
    with tempfile.TemporaryDirectory(prefix="pi5peak-fuzz-") as d:
        path = os.path.join(d, kind)
        subprocess.run([binary, "--make", kind, path], check=True)
        with open(path, "rb") as f:
            return f.read()


def seeds() -> dict[str, list[bytes]]:
    pcm = bytes(range(48))
    tool = {"type": "begin", "system_prompt": "Hallo ä€\U0001f600", "tools": [
        {"name": "set_timer", "description": "Stellt einen Timer.", "parameters": {
            "type": "object", "properties": {"minutes": {"type": "integer", "default": 5}}, "required": ["minutes"]}}]}
    vocab = [["<unk>", 0.0], ["▁", -1.0], ["Hallo", -2.5], ["▁Welt", -3.0], *([f"<0x{b:02X}>", -9.0] for b in (0xC3, 0xA4, 0xFF))]
    texts = [
        "Hallo, das kostet z.B. 3,50 € oder 1.234.567 Euro. Am 15. Mai um 14:32 Uhr!? „Ja“ – gut…",
        "Dr. Smith paid $1,234.56 on 12/03/2024 at 5 p.m. Soooo cool!!! Mail a.b@example.com or https://example.com/x?y=1#z.",
        "Bonjour M. Dupont, c'est-à-dire 20 % de 1 000 000 €. « Oui » ! Tél. 01-23-45-67-89.",
        "¿Qué tal? La Sra. García tiene 2.500 kg, núm. 3.", "Olá! O Sr. Silva chegou às 10h30, R$ 5,00.",
        "<|turn>model\n<turn|> <|tool_call>call:x{a:<|\"|>1<|\"|>}<tool_call|> <|tool_response> <bos> <0x0A> ▁",
        "Jette, hey Pi, Älex ﬁ İ ẞ × ÷   \U0001f469‍\U0001f52c 999999999999999999999 -0.000 1e309"]
    return {
        "wav": [wav_file(1, 1, 16, pcm), wav_file(3, 2, 32, pcm), wav_file(1, 3, 32, pcm), wav_file(1, 1, 16, pcm, True)],
        "ckpt": [ckpt_file()], "safetensors": [safetensors_file()], "g4w": [g4w_file()], "gguf": [gguf_file()],
        "vocab": ["<unk>\t0\n▁a\t-1.5\nb\n\n".encode()],
        "json": [json.dumps(tool).encode(), json.dumps(tool["tools"][0], ensure_ascii=False).encode(),   # type: ignore[index]
                 b'[0, -1.5e3, 1E+2, 12345678901234567890, 0.1, true, false, null, "\\u00e4\\ud83d\\ude00\\n", {"a": {}}, []]', b"[[[[[[]]]]]]"],
        "tokenizer": [json.dumps({"model": {"type": "Unigram", "unk_id": 0, "vocab": vocab}}).encode()],
        "text": [t.encode() for t in texts],
    }


# ---------------------------------------------------------------- the changes

NUMBERS = [0, 1, 2, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, 255, 256, 0x7FFF, 0x8000, 0xFFFF, 0x10000, 2**31 - 1, 2**31, 2**32 - 1,
           2**32, 2**40, 2**53, 2**62, 2**63 - 1, 2**63, 2**64 - 1, 2**64 - 8]
WORDS = [b"-1", b"1e309", b"1e30", b"-1e30", b"NaN", b"Infinity", b"18446744073709551616", b"9223372036854775807", b"0.5", b"null", b"{}", b"[]",
         b'""', b"true", b"[" * 300, b'{"a":' * 300, b"\\ud800", b"\\u0000", b"\0", b"\xff", b"\xc3", b"\xe2\x96\x81", b"\xf0\x9f\x98", b"<|", b"|>",
         b"<turn|>", b"<|tool_call>", b"1" * 400, b"." * 50, b"a.b" * 20, b"https://", b"@", b"\n", b" ", b"\xc2\xa0", b"\xcc\x81" * 30, b"\xef\xbb\xbf"]


def change(r: random.Random, seed: bytes, others: list[bytes]) -> bytes:
    b = bytearray(seed)
    for _ in range(r.choice((1, 1, 1, 2, 3, 5, 8))):
        i = r.randrange(len(b) + 1)
        n = min(r.choice((1, 1, 2, 4, 8, 16, 64)), len(b) - i)
        kind = r.randrange(9)
        if kind == 0 and i < len(b):
            b[i] ^= 1 << r.randrange(8)
        elif kind == 1 and i < len(b):
            b[i] = r.choice((0, 1, 0x7F, 0x80, 0xFF, r.randrange(256)))
        elif kind == 2:   # a number of 2, 4 or 8 bytes
            size = r.choice((2, 4, 8))
            b[i:i + size] = (r.choice(NUMBERS) % 2**(8 * size)).to_bytes(size, "little")
        elif kind == 3:
            del b[i:i + n]
        elif kind == 4:
            b[i:i] = b[i:i + n] * r.choice((1, 2, 20))
        elif kind == 5:
            b[i:i] = r.choice(WORDS)
        elif kind == 6:   # a written number by another
            if digits := list(re.finditer(rb"\d+", bytes(b))):
                m = r.choice(digits)
                b[m.start():m.end()] = r.choice((str(r.choice(NUMBERS)).encode(), r.choice(WORDS[:9])))
        elif kind == 7:
            other = r.choice(others)
            b[i:] = other[r.randrange(len(other) + 1):]
        else:
            del b[i:]
        del b[20000:]
    return bytes(b)


# ---------------------------------------------------------------- reading them

class Reader:
    def __init__(self, binary: str, models: bool) -> None:
        self.binary = binary
        self.env = dict(os.environ, UBSAN_OPTIONS="print_stacktrace=1",
                        ASAN_OPTIONS="detect_stack_use_after_return=1:strict_string_checks=1:max_allocation_size_mb=512")
        self.env.pop("PI5PEAK_FUZZ_MODELS", None)
        if models:
            self.env["PI5PEAK_FUZZ_MODELS"] = ROOT

    def read(self, kind: str, files: list[str]) -> tuple[int, str, str]:
        """(how many files were begun, the report; "" if all were read or refused, its short form)"""
        p = subprocess.run([self.binary, kind, *files], env=self.env, capture_output=True)
        out, err = p.stdout.decode(errors="replace"), p.stderr.decode(errors="replace")
        begun = sum(1 for line in out.splitlines() if not line.startswith("done: "))
        if p.returncode == 0:
            return begun, "", ""
        if p.returncode == -14:
            return begun, "took too long (10 s)", f"{kind}: took too long"
        report = err or f"ended with status {p.returncode}"
        what = re.search(r"^(?:SUMMARY: |.*?(runtime error: |ERROR: fuzz_inputs: )).*$", report, re.M)
        # the first place in the project's own code, without its line: an allocation in the library names its caller
        place = re.search(r"#\d+ \S+ in (.*?) (?:/\S*/)?((?:stt|tts|llm|pipeline|tests)/\S+?):\d+", report)
        short = re.sub(r"0x[0-9a-f]+|-?\d[\d.e+]*", "N", what[0] if what else report[:200])
        return begun, report, f"{kind}: {short.split('/')[-1][:120]} | {place[2] + ' ' + place[1][:80] if place else ''}"

    def one(self, kind: str, data: bytes) -> tuple[str, str]:
        with tempfile.TemporaryDirectory(prefix="pi5peak-fuzz-") as d:
            path = os.path.join(d, "input")
            with open(path, "wb") as f:
                f.write(data)
            return self.read(kind, [path])[1:]

    def failures(self, kind: str, inputs: list[bytes]) -> list[tuple[bytes, str, str]]:
        """Each failing input with its report and its short form; the others are read on after it."""
        found = []
        with tempfile.TemporaryDirectory(prefix="pi5peak-fuzz-") as d:
            files = []
            for i, data in enumerate(inputs):
                files.append(os.path.join(d, str(i)))
                with open(files[-1], "wb") as f:
                    f.write(data)
            at = 0
            while at < len(files):
                begun, report, short = self.read(kind, files[at:])
                if not report:
                    break
                if "LeakSanitizer" in report and begun == len(files) - at:   # told at the end: look for its file
                    for data in inputs[at:]:
                        r, s = self.one(kind, data)
                        if r:
                            found.append((data, r, s))
                    break
                if begun == 0:
                    raise SystemExit(f"fuzz_inputs cannot run:\n{report[-2000:]}")
                at += begun
                found.append((inputs[at - 1], report, short))
        return found

    def shorten(self, kind: str, data: bytes, short: str) -> bytes:
        """A shorter input with the same report, as far as 20 s go."""
        end, step = time.monotonic() + 20, max(1, len(data) // 2)
        while time.monotonic() < end:
            i, shorter = 0, False
            while i < len(data) and time.monotonic() < end:
                less = data[:i] + data[i + step:]
                if self.one(kind, less)[1] == short:
                    data, shorter = less, True
                else:
                    i += step
            if step == 1 and not shorter:
                break
            step = max(1, step // 2)
        return data


def fuzz(reader: Reader, kind: str, start: list[bytes], seconds: float, seed: int) -> tuple[int, dict[str, tuple[bytes, str]]]:
    found: dict[str, tuple[bytes, str]] = {}
    end, n = time.monotonic() + seconds, 0
    while time.monotonic() < end and len(found) < 20:
        inputs = []
        for _ in range(BATCH):
            r = random.Random(f"{seed}-{kind}-{n}")
            inputs.append(change(r, r.choice(start), start))
            n += 1
        for data, report, short in reader.failures(kind, inputs):
            if short not in found or len(data) < len(found[short][0]):
                found[short] = (data, report)
    return n, found


def main() -> int:
    ap = argparse.ArgumentParser(description="random broken input for the code that reads outside data")
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--models", action="store_true")
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("kinds", nargs="*")
    args = ap.parse_args()
    binary = build()
    valid = {**seeds(), **{kind: [made(binary, kind)] for kind in ("pkw", "p40w")}}
    kinds = args.kinds or list(valid)
    if unknown := [k for k in kinds if k not in valid]:
        ap.error(f"unknown kind {unknown[0]} ({', '.join(valid)})")
    reader = Reader(binary, args.models)
    fails = 0
    for kind in kinds:   # the seeds must be read, not refused: or the changes would test nothing
        with tempfile.TemporaryDirectory(prefix="pi5peak-fuzz-") as d:
            paths = []
            for i, data in enumerate(valid[kind]):
                paths.append(os.path.join(d, str(i)))
                with open(paths[-1], "wb") as f:
                    f.write(data)
            p = subprocess.run([reader.binary, kind, *paths], env=reader.env, capture_output=True, text=True, errors="replace")
        if p.returncode or f"done: {len(paths)} read, 0 refused" not in p.stdout:
            fails += 1
            print(f"FAIL {kind}: its valid files are not all read: {p.stdout.splitlines()[-1:]}\n{p.stderr[-1500:]}")
        kept = sorted(glob.glob(os.path.join(FOUND, kind, "*")))
        data = [open(f, "rb").read() for f in kept]
        bad = reader.failures(kind, data) if data else []
        for failed, report, _ in bad:
            fails += 1
            print(f"FAIL {os.path.relpath(kept[data.index(failed)], ROOT)}:\n{report[:2500]}")
        if args.replay:
            print(f"{kind}: {len(paths)} valid files read, {len(kept) - len(bad)} of {len(kept)} inputs found earlier pass")
    if args.replay:
        print("PASS fuzz inputs" if not fails else f"{fails} FAILED")
        return 1 if fails else 0
    seed = random.SystemRandom().randrange(10**6) if args.seed is None else args.seed
    print(f"seed {seed}, {args.seconds:g} s a kind", flush=True)
    with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
        for kind, (n, found) in zip(kinds, pool.map(lambda k: fuzz(reader, k, valid[k], args.seconds, seed), kinds)):
            print(f"{kind}: {n} inputs, {len(found)} kinds of failure", flush=True)
            for short, (data, report) in found.items():
                fails += 1
                data = reader.shorten(kind, data, short)
                path = os.path.join(FOUND, kind, hashlib.sha256(data).hexdigest()[:16])
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "wb") as f:
                    f.write(data)
                print(f"  FAIL {short}\n    {len(data)} bytes: {os.path.relpath(path, ROOT)}\n" + "\n".join("      " + x for x in report.splitlines()[:14]), flush=True)
    print("no failures" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
