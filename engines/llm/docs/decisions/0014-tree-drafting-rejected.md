# 0014. Tree drafting rejected: its extra verify rows cost more than they gain

Date: 2026-11-26. Status: rejected (measured).

The first sentence after the release is about 78 % of the pipeline's time to first audio, 14
tokens at about 68 ms each (pipeline decision 0011). Each verify forward reads the 1.2 GB of
weights once (104 ms, at the DRAM roofline); the chain of decision 0003 gets 1.57 tokens out of
it. A tree of drafts (several candidates per position, verified in one forward with a tree mask)
gets more tokens per forward, so it was probed before it would be built.

`research/experiments/tree_probe.cpp` (`make build/tree_probe`; inputs `bench/tree_probe_system.txt` and
`bench/tree_probe_questions.txt`, the benchmark's prompt and its 15 transcribed questions; output
`results/2026-11-26-tree-probe/tree_probe.txt`) runs the conversation greedily one token at a time. Before each token
is decoded it builds the drafts each policy would verify, from the MTP drafter at that point:
chains of its best token, and trees grown best-first by path probability (each expanded node is
one drafter step, its 3 best children offered; `Drafter::step` gives its top candidates for this).
After the reply it measures how deep each policy's drafts follow the real continuation, and it
times a verify forward with n rows. A policy's time is then the sum over its forwards of the
verify cost for its rows plus its drafter steps (2.18 ms each).

| policy | tokens per forward | rows per forward | 15 first sentences | 15 replies |
|---|---|---|---|---|
| **chain of 3, stop below p 0.5 (0003, in use)** | 1.57 | 2.14 | **16.1 s** | **50.4 s** |
| chain of 3, no stop | 1.70 | 3.96 | 17.5 s | 53.9 s |
| chain of 5, stop below 0.3 | 1.71 | 3.29 | 17.0 s | 52.2 s |
| chain of 7, stop below 0.3 | 1.73 | 3.52 | 17.5 s | 53.3 s |
| tree of 3 drafts | 1.76 | 4.00 | 17.1 s | 52.1 s |
| tree of 4 | 1.87 | 5.00 | 18.7 s | 56.7 s |
| tree of 5 | 1.93 | 6.00 | 19.3 s | 58.2 s |
| tree of 7 | 2.00 | 8.00 | 21.9 s | 66.5 s |
| tree of 7, path probability at least 0.05 | 1.98 | 7.02 | 20.9 s | 62.6 s |
| tree of 5, path probability at least 0.1 | 1.88 | 4.78 | 18.3 s | 54.4 s |

Verify cost by rows: 104.1, 112.6, 121.8, 130.3, 149.5, 157.0, 173.7, 183.6 ms for 1 to 8 (4
threads, at the conversation's end). A tree's extra 0.2 to 0.4 tokens per forward cost 2 to 6
more rows, so with these costs every tree and every longer chain is slower than the chain in
use. The cost model even favours the trees: it leaves out the tree attention mask and the
copying of the accepted path's KV that a real tree verify would need.

The rows' cost is the kernels', not the hardware's (corrected after a profile; the first version
of this record called the extra rows compute-bound). `G4_PROFILE` over 20 forwards at position 0,
best of each:

| rows | 2 threads | 3 threads | 4 threads |
|---|---|---|---|
| 1 | 93.4 ms | 94.4 ms | 97.8 ms |
| 2 | 101.4 ms | 101.2 ms | 102.5 ms |
| 3 | 120.5 ms | 110.3 ms | 109.6 ms |
| 4 | 153.3 ms | 115.3 ms | 115.9 ms |

On 3 threads the layers' Q4 GEMMs grow from 84.7 to 91.6 ms for 1 to 4 rows (about 2.3 ms a row:
the weight stream hides most of the extra arithmetic), but the LM head from 11.0 to 24.4 ms (about
4.5 ms a row: the 2-bit screen of all 262144 rows and the rescoring, per row). At the
conversation's positions the attention adds to it (its K/V are converted from f16 for every
row). The verify runs on 4 threads for every row count, which is not the fastest for 1, 2 or 4
rows. A cheaper screen per row, a thread count per row count and a multi-row attention would
make rows cheaper, and then trees and longer chains have to be measured again with
`research/experiments/tree_probe.cpp`.

Consequence: the chain of 0003 stays for now. The probe and the drafter's top-k output stay as
the measurement behind this record and for the measurement again once the rows are cheaper.
