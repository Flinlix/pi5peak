# 0025. Attention: whole rows for every thread alike, the rest's chunks to the least loaded thread

Date: 2026-11-28. Status: accepted (measured; exact).

The attention of a forward has two ways to share its rows among the threads (decision 0006).
With at least as many rows as threads, each thread took whole rows, round-robin; with fewer,
the rows' 256-position chunks were dealt round-robin over all threads and merged after a barrier.
Two cases were unbalanced:

- **4 rows on 3 threads** (every verify with 3 drafts) took the whole-row path: thread 0 had two
  rows, the others one. The same for 5 rows on 3 threads (2, 2, 1) and for the first pass with
  stale drafts on 4 threads (5 rows: 2, 1, 1, 1).
- **The chunks of a sliding window** are 3 of unequal length (for example 159, 256 and 97
  positions at position 2400), and the round-robin gave thread k chunk k of every row: with 2 rows
  on 3 threads one thread had both 256-position chunks.

Now the first `nt - nt % nth` rows go whole, the same number to every thread, and the chunks of
the other rows (fewer than `nth`) are planned by length: the longest first (then by position and
row), each to the least loaded thread. Every thread makes the same plan from the same numbers, so
nothing is shared. A chunk computes the same however it is assigned, and the merge takes the chunks
in position order as before, so the result is bitwise the same. Row `nw + i` is merged by thread
`i % nth`, the thread that has that row in the other phases.

Measured with `research/microbench/fwd_bench.cpp` (`build/fwd_bench`): the cache filled to position 2400, the
pipeline's threads (3 for a verify, GEMVs on 2 or 3; 4 for the first pass), each shape 9 times in
a run, the median of a run; three runs of each build alternating, one lock (median of the three
and their range):

| shape | before | after |
|---|---|---|
| 1 row | 100.2 ms [100.0, 102.3] | 101.4 ms [100.0, 102.5] |
| 2 rows | 113.4 ms [112.1, 114.2] | **109.9 ms** [109.2, 110.7] |
| 3 rows | 123.9 ms [123.8, 124.5] | 124.6 ms [124.3, 124.8] |
| 4 rows | 152.5 ms [151.5, 156.5] | **142.7 ms** [141.6, 143.8] |
| 5 rows | 172.4 ms [171.3, 176.3] | **167.5 ms** [167.0, 170.0] |
| first pass, 12 tokens, 5 with logits, 4 threads | 203.7 ms [193.0, 210.9] | **190.6 ms** [189.1, 195.4] |
| first pass, 12 tokens, 8 with logits, 4 threads | 222.7 ms [221.2, 239.8] | 222.3 ms [219.4, 227.7] |

1 and 3 rows and 8 rows on 4 threads were balanced before and are unchanged (within the range).
Exactness: the candidates and the final hidden states of every timed forward above (`fwd_bench
--dump`, 15 runs of each shape) are byte for byte those of the build before; `g4 bench
bench/conversation.txt --live 300 --eager --stt-late` leaves the same cache and replies, with stale
drafts, with `--no-stale` and with `--no-mtp` (checked together with decision 0026; the bench's
positions stay below 640), and `tests/session_test.cpp` passes.
