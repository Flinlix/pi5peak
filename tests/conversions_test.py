#!/usr/bin/env python3
"""make conversions: the weight files made anew from the checkpoints are, byte for byte, the recorded ones
(tests/conversions.sha256). Each is made in build/conversions, next to links to its checkpoint, and
deleted after its check; the installed files are not touched.

    python3 tests/conversions_test.py [--update] [tts-de|tts-en|tts-fr|tts-es|tts-pt|stt|llm]...

Without a name all of them: about 5 GB in build/conversions at the most (the LLM's file alone is 3.3 GB)
and some minutes. make test makes tts-de only. Checkpoints come from fixed revisions (the install
scripts), so another hash means that the conversion changed: after a deliberate change (with its new file
version) write the new hashes with --update. It needs the models and the built engines.
"""
import glob
import hashlib
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "build", "conversions")
HASHES = os.path.join(ROOT, "tests", "conversions.sha256")
VOICE = f"{ROOT}/engines/tts/models/voices/4Mn9VfG2wsLLEzi5.safetensors"
NAMES = [*(f"tts-{x}" for x in ("de", "en", "fr", "es", "pt")), "stt", "llm"]


def link(folder: str, *files: str) -> None:
    for f in files:
        os.symlink(f, os.path.join(folder, os.path.basename(f)))


def convert(name: str, folder: str) -> str:
    """Make the weight file of one model in the folder; its path."""
    env = {**os.environ, "XDG_CACHE_HOME": os.path.join(folder, "cache")}
    if name.startswith("tts-"):
        lang = name[4:]
        link(folder, *(f"{ROOT}/engines/tts/models/{lang}/{f}" for f in ("model.safetensors", "tokenizer.json")))
        command = [f"{ROOT}/engines/tts/build/p40", "say", "--model", folder, "--lang", lang, "--voice", VOICE, "-o", f"{folder}/ok.wav", "Ok."]
        made = "p40-q8-dd0.p40w"
    elif name == "stt":
        link(folder, f"{ROOT}/engines/stt/models/nemo/model_weights.ckpt", *glob.glob(f"{ROOT}/engines/stt/models/nemo/*_tokenizer.vocab"))
        command = [f"{ROOT}/engines/stt/build/pk", "transcribe", "--model", folder, f"{ROOT}/pipeline/bench/audio/q13.wav"]
        made = "pk-i8b256.pkw"
    else:
        models = f"{ROOT}/engines/llm/models"
        made = "gemma4-e2b.g4w"
        command = [f"{ROOT}/engines/llm/build/g4", "convert", f"{models}/gemma-4-E2B-it-Q4_0.gguf", f"{models}/assistant/model.safetensors", f"{folder}/{made}"]
    subprocess.run(command, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return os.path.join(folder, made)


def main() -> int:
    update = "--update" in sys.argv
    names = [a for a in sys.argv[1:] if a != "--update"] or NAMES
    if unknown := [n for n in names if n not in NAMES]:
        print(f"unknown model {unknown[0]} ({', '.join(NAMES)})", file=sys.stderr)
        return 2
    want = {}
    if os.path.isfile(HASHES):
        with open(HASHES, encoding="utf-8") as f:
            want = {name: digest for digest, name in (line.split() for line in f)}
    fails = 0
    for name in names:
        folder = os.path.join(OUT, name)
        shutil.rmtree(folder, ignore_errors=True)   # from a run that was stopped
        os.makedirs(folder)
        try:
            with open(convert(name, folder), "rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
        finally:
            shutil.rmtree(folder)
        if update:
            want[name] = digest
        ok = want.get(name) == digest
        fails += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {'the recorded file' if ok else f'{digest}, recorded {want.get(name)}'}", flush=True)
    if update:
        with open(HASHES, "w", encoding="utf-8") as f:
            f.writelines(f"{want[n]}  {n}\n" for n in NAMES if n in want)
    print("PASS" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
