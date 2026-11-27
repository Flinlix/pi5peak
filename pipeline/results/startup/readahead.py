"""Prototype behind decision 0017: read the engines' weight files ahead, one thread per file.

usage: readahead.py [pread|fadvise]   (started beside the daemon, see coldload.sh)
The STT file whole, the LLM's hot blobs (from the .g4w index: what Session prefaults) and the
TTS file whole, by pread in 4 MB pieces or by POSIX_FADV_WILLNEED.
"""

import os
import struct
import sys
import threading

ROOT = os.path.expanduser("~/inference")
HOT = ("wqkv", "wo", "wgate", "wup", "wdown", "winp_gate", "wproj")


def g4w_hot(path):
    with open(path, "rb") as f:
        _, _, n = struct.unpack("<4sII", f.read(12))
        out = []
        for _ in range(n):
            name, off, size = struct.unpack("<56sQQ", f.read(72))
            f.read(16)
            name = name.rstrip(b"\0").decode()
            if name.split(".")[-1] in HOT or name in ("lm_screen2", "ple_proj") or name.startswith("mtp."):
                out.append((off, size))
    return out


def read(path, ranges, mode):
    fd = os.open(path, os.O_RDONLY)
    for off, size in ranges:
        if mode == "fadvise":
            os.posix_fadvise(fd, off, size, os.POSIX_FADV_WILLNEED)
            continue
        o = off
        while o < off + size:
            got = len(os.pread(fd, min(4 << 20, off + size - o), o))
            o += got if got else size
    os.close(fd)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "pread"
    llm = f"{ROOT}/llm/models/gemma4-e2b.g4w"
    stt = f"{ROOT}/stt/models/nemo/pk-i8b256.pkw"
    tts = f"{ROOT}/tts/models/de/p40-q8-dd0.p40w"
    jobs = [(stt, [(0, os.path.getsize(stt))]), (llm, g4w_hot(llm)), (tts, [(0, os.path.getsize(tts))])]
    threads = [threading.Thread(target=read, args=(p, r, mode)) for p, r in jobs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


if __name__ == "__main__":
    main()
