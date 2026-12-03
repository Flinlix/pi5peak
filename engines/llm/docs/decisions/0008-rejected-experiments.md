# 0008. Experiments measured and dropped

Date: 2026-11-24

| Experiment | Measured | Why dropped |
|---|---|---|
| Software prefetch in the GEMV (256 B to 8 KiB ahead) | 1 thread: 13.6 GB/s without, 11.9 GB/s at 1 KiB, 11.7 GB/s at 8 KiB | The hardware prefetcher does better |
| 4 decode threads for everything | 104 ms against 93.8 ms (3 threads, GEMV on 2) | DRAM bandwidth drops with more streaming threads (14.0 / 13.0 / 12.5 GB/s at 1 / 2 / 4 threads) |
| 1-bit LM-head screen | top-1 recall 0.988 at K=256 | Would change greedy output |
| Dense drafter LM head (as llama.cpp) | acceptance 0.55 against 0.52, draft step 7.2 ms against 1.9 ms | Not worth 4x the draft time |
| Drafter at `pos0+k` for the k-th draft | 149/435 against 148/447 accepted | No difference; the reference uses pos0 |
| Tree drafts (drafter's top-2 at the first position) | the second choice covers only 11% of first-position misses | Verifying one more token costs about 10%, so the gain is nil |
| Fixed draft lengths without the confidence stop (kmax 6, pmin 0) | mean TTFS 1202 ms against 862 ms | Wasted verify compute |
| Q4_K_M weights instead of the QAT Q4_0 | llama.cpp (0001): pp32 51 against 63.8 (Q4_0, 4 threads), tg 6.07 against 6.28 to 7.05 (Q4_0, 1 to 4 threads) | Larger and slower to prefill; the QAT Q4_0 is also the better 4-bit model |
| Q4 with 8-bit block scales per row (4.25 instead of 4.5 bits/weight; simulated with `G4_SIM_SCALE8` in a research build, `make RESEARCH=1`) | perplexity 47.02 against 47.24 (+0.47%), GPL-3 text, 2044 tokens, exact Q8 head | About 4% faster decode would buy a measurably worse model than the QAT Q4_0 it was trained for |
| Verify attention by chunk (2026-11-26): a work item is one chunk of K/V positions, done for every verify row in turn, so the chunk comes from DRAM once (bit for bit as before) | 3 threads at position 1000 / 1700: 2 rows 112.9 / 114.8 ms against 110.5 / 113.0, 3 rows 122.0 / 124.4 against 114.7 / 118.8, 4 rows 134.7 / 138.9 against 133.7 / 142.2 | 4 to 7 chunks per layer leave threads idle; the row-and-chunk split balances better than the cache saves |
