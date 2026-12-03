# 0017: No readahead of the weight files at start, and no mlock by default on 4 GB

Date: 2026-11-27. Status: rejected (measured).

Two ideas from the owner's GPU stack, measured here.

## Reading the weight files ahead in parallel at start

The GPU stack reads its engines' weight files ahead (one thread per file, `POSIX_FADV_WILLNEED`)
while its containers start, and gains about 2 s on a model switch. Here the engines load one
after another (STT, LLM, TTS; the LLM's hot weights are touched by a background thread, llm
decision 0004), so a file could be read while an engine before it is still being set up.

A cold start (the page cache dropped, `pi5peak bench --max 1`) loads in 23.3 s and reads 2.0 GB
from the SD card (the STT int8 file 776 MB, the LLM's hot weights 1213 MB, the TTS 100 MB): 86
MB/s. The card itself gives 95 MB/s to one reader and 90 MB/s to four in parallel. So the card
is busy about 90 % of a cold start, and reading ahead could save at most about 2 s.

`results/2026-11-27-startup/readahead.py`, started with the daemon: one thread per file reads the STT
file, the LLM's hot blobs (from the `.g4w` index) and the TTS file, by `pread` or by
`POSIX_FADV_WILLNEED` (`results/2026-11-27-startup/coldload_20261127.txt`, alternating):

| | load, cold |
|---|---|
| as it is | 23 295, 23 311, 23 249, 23 378 ms |
| readahead by `pread` | 23 214, 23 318 ms |
| readahead by `POSIX_FADV_WILLNEED` | 23 496, 23 335 ms |

No difference: a cold start is the card's reading time, and parallel reads do not make the card
faster (unlike the GPU stack's NVMe disk at 3.1 GB/s, where the loaders left it idle). A warm
start takes about 0.6 s. A faster cold start needs a faster disk (an NVMe HAT), which is the
owner's hardware decision.

## Locking the LLM's hot weights on a 4 GB Pi

Decision 0007 left open whether `mlock` (the protocol's `mlock`; now also bench `--mlock`) keeps
the first sentence fast on a 4 GB Pi. The same simulation as there: a root process locked
2884 MB so that 3528 MB stayed available (`results/2026-11-27-mlock4g/balloon.c`, `run_mlock.sh`), the web
UI stopped, each run from a dropped page cache, `bench bench/audio/q*.wav`, alternating:

| 3.5 GB available | median time to first audio | mean | underruns | read from the card during the benchmark |
|---|---|---|---|---|
| without (`base_r1`, `_r2`) | 536, 498 ms | 719, 673 ms | 1, 0 | 545, 536 MB |
| `--mlock` (`mlock_r1`, `_r2`; 1135 MB locked) | 492, 498 ms | 687, 687 ms | 0, 0 | 536, 536 MB |

No measurable gain. Both settings read the same from the card during the benchmark: the first
reads of rows the LLM touches sparsely (its per-layer token table and its Q8 head), not hot
weights read again. With the rest of this session's processes gone, 3.5 GB hold the hot set;
`mlock` stays an option for a board that runs more besides (off by default).
