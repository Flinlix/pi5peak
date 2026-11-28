# 0030. Measured and dropped (2026-11-28): head-split attention, prefaulting the drafter and the embedding, phase fusion, boundary prefetch

Date: 2026-11-28. Status: rejected (each exact, none faster outside the spread).

All measured with `build/fwd_bench` at position 2400 with the pipeline's threads, the builds
alternating in one lock, the medians of each run (9 or 15 forwards a run); the machine was shared
with other work, so only differences outside the runs' range count.

- **One spread row's sliding chunks cut by heads.** With one row on 3 threads a sliding window's
  3 chunks (for example 159, 256 and 97 positions) leave one thread with 256 positions; cut into
  4 + 4 heads (`attn_chunk<4>` computes bitwise per head what `attn_chunk<8>` does) the plan of
  decision 0025 can balance them. Four runs each: 1 row 102.1 ms [101.7, 103.6] before, 102.0
  [100.6, 108.6] after; 2 rows 111.4 [110.6, 116.3] and 112.1 [111.9, 112.8]. The halves convert
  every K and V row twice, which eats the balance.
- **The drafter's layers and token table and the embedding prefaulted** (audit item: the hot list
  misses `mtp.0` to `mtp.3`, `mtp.embed` and `tok_embd`). `tests/faults.cpp` counts the faults per
  reply over `bench/conversation.txt`, the first question 2 s after the warm wait. With the weights
  in the page cache: reply 1 2004 minor faults before, 124 and 125 after; replies 2 to 14 about
  5000 in all before, 1700 after; but no time is saved (first text of reply 1: 131 and 134 ms
  before, 146 and 143 after; reply 1 whole: 919 and 945 ms before, 974 and 1001 after; the later
  replies alike). Minor faults cost microseconds. From a
  cold page cache (after a boot, or the 4 GB board once its cache was reclaimed) these faults read
  the SD card; that case was not measured, since dropping the page cache would disturb the other
  work on this Pi. The change is small (the drafter's 80 MB in the hot list, the embedding's
  428 MB touched after it, unlocked and not waited for) if that case matters.
- **Fewer barriers and smaller serial parts** (audit item 6): no barrier between the attention and
  the quantization of its output (the same thread has the row), none between the k/v store and the
  q rope, none at the end of a layer when the next keeps its rows; the FFN's hidden activation
  quantized by each GEMV thread in its own rows; the rope tables and the PLE norms computed by all
  threads instead of the calling thread. Six runs each: 1 row 100.8 ms [99.9, 104.3] before,
  100.3 [100.1, 101.0] after; the first pass (12 tokens, 5 with logits, 4 threads) 190.2 [188.7,
  207.3] and 198.9 [190.0, 208.4]. The barriers and serial parts are not where the time is.
- **Prefetching the start of the next matrix** (audit item 6a): each GEMV thread, after its slice
  of one matrix, issues `prfm pldl2keep` for the first 16 or 64 KB of its slice of the next. Three
  runs (64 KB): 1 row 101.9 and 101.6 ms, 2 rows 110.7 and 111.2, 4 rows 143.0 and 143.2; two runs
  (16 KB): 100.6 and 101.0, 110.9 and 111.3, 141.5 and 141.5. No gain.
