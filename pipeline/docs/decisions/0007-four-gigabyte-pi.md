# 0007: The assistant runs on a 4 GB Pi 5, about 0.3 s slower to the first audio (0.4 s before decision 0014)

Date: 2026-11-25. Status: measured.

Measured with the benchmark questions before decision 0008, whose speech ended about 0.85 s (not
300 ms) before the release; the comparisons here hold, the absolute times are those of 0008.

The board this was built on has 8 GB. To see what a 4 GB Pi 5 does, a root process allocated and
locked 3.2 GB (`mlockall`: neither usable nor swappable) so that 3.6 GB stayed available, what a
freshly booted 4 GB Pi 5 has; the swap was the system's own (2 GB zram, as on any Pi OS). The
kernel's memory cgroup is off on Raspberry Pi OS (`cgroup_disable=memory`), so a cgroup limit was
not possible without a reboot. Everything else of the session kept running in the same 3.6 GB,
so the test is harder than a real 4 GB board.

| | 3.6 GB available | 8 GB (same build, same hour) |
|---|---|---|
| LLM weight conversion (`g4 convert`) | 83 s, peak RSS 2824 MB, output byte-identical | 79 s, peak RSS 3593 MB |
| STT weight file (first run of `pk`) | 43 s, peak RSS 2265 MB | 38 s, peak RSS 2700 MB |
| benchmark, 15 questions (`bench --tools`) | median TTFA **1254 ms**, first sentence 1211 ms | median TTFA **865 ms**, first sentence 835 ms |
| loading the engines (`load`) | 12488 ms (weights read from the SD card) | 9504 ms |
| pages read back from disk during the benchmark | 16 981 | 2 312 |
| speculation hits | 14/15 | 15/15 |

(`results/2026-11-25-bench-v6/bench_v6_mem3600.tsv`, `results/2026-11-25-bench-v6/bench_v6_mem8g.tsv`, `results/2026-11-25-mem3600-conversions/mem3600_conversions.log`.)
Both benchmark runs began with the weights out of memory (the 3.2 GB lock had pushed them out), so
both load times are cold reads; loading takes about 1 s when the weights are in memory.

The LLM's weights are memory-mapped (those of the STT and TTS are read into memory; corrected on
1 December 2026), so nothing fails when they do not all fit: the kernel drops pages
and reads them again from the SD card when they are needed. The engines' own memory is about
0.9 GB, with the weights of the STT (0.74 GB) and the TTS (0.1 GB); the rest is the LLM's mapped
weights (3.1 GB), of which the hot part stays. With 3.6 GB the LLM's pages are read again during replies, which costs the first
sentence about 0.4 s; the speech engines and the turn logic are unaffected.

Consequences: install.sh warns below 7 GB but goes on; the README says that 4 GB works and 8 GB
gives the measured times. Not done: locking the LLM's hot weights in memory (`mlock`) on a 4 GB
board, which could keep the first sentence fast at the cost of the page cache for the rest.

## Measured again (2026-11-26, after decision 0014)

The same method (a root process locked 3666 MB so that 3583 MB stayed available), `bench
bench/audio/q*.wav` without tools, then the lock released and the same benchmark at once on 8 GB
(`results/2026-11-26-incremental/final_de_mem3600.tsv`, `final_de_mem8g.tsv`; both began with the weights
partly out of memory):

| | 3.6 GB available | 8 GB |
|---|---|---|
| median time to first audio | **752 ms** | **424 ms** |
| mean, longest | 730 ms, 1919 ms | 522 ms, 1179 ms |
| pages read back from disk during the benchmark | 12 544 | 241 |
| loading the engines | 12197 ms | 8493 ms |
| speculation hits, underruns | 4/15, 0 | 6/15, 0 |

The first audio comes about 0.33 s later on 4 GB (0.4 s before decision 0014); the speech still
never ran dry. The README and the documentation say about 0.3 s.

