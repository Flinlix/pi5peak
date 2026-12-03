# 0028. The screen's 2-bit fields are shifted down once per block for several rows

Date: 2026-11-28. Status: accepted (measured; exact).

The 2-bit screen (decision 0005) holds four 2-bit fields in each byte. Its tile masked fields 0
to 2 in place, so they carry the values 4^f q, and for every row of the tile it ran three dot
chains (one for fields 0 and 3, one for field 1, one for field 2) and recombined them with two
shift-right-accumulates. From 3 rows on the screen is bound by this arithmetic (about 4 ms a row).

Now, for 2 rows or more, fields 1 and 2 are shifted down once per block (four more instructions,
shared by the rows), so every field holds q; each row then runs two dot chains and one add. The
integer sum is the same, and the float operations after it are unchanged, so the scores are
bitwise the same. One row keeps the old tile (the shifts would cost more than they save).

Measured with `build/fwd_bench` at position 2400, 12 times in each run, six runs each,
alternating, one lock (median of the runs' medians, their range):

| shape | before | after |
|---|---|---|
| 4 rows, 3 threads | 143.3 ms [142.1, 144.9] | **141.3 ms** [140.0, 141.8] |
| first pass, 12 tokens, 8 with logits, 4 threads | 234.9 ms [228.0, 240.8] | 231.5 ms [226.7, 245.6] |

The 4-row verify is faster in all six pairs; the first pass is inside the spread on this busy
machine. In an earlier series of three runs: 2 rows unchanged (111.3 and 111.3 ms), 5 rows 168.4
and 164.9 ms.

Exactness: the candidates and hidden states of `fwd_bench --dump` (1 to 5 rows and the first
pass) are byte for byte those of the build before; `g4 bench bench/conversation.txt --live 300
--eager --stt-late` leaves the same cache and replies with stale drafts, `--no-stale` and
`--no-mtp`; `tests/session_test.cpp` passes.
