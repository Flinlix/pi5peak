# 0026. The stale drafts' rows are screened only after the question's row accepts the first

Date: 2026-11-28. Status: accepted (measured; exact).

The question's prefill pass verifies a stale reply's tokens as drafts (decision 0019): the LM head
runs for the question's last token and for each draft. The 2-bit screen reads its 126 MB once for
all rows, but from 3 rows on it is bound by the arithmetic, about 4 ms more for every row. When
the target rejects the first draft, the rows of the others are not used, and in the pipeline that
is the common case (`pipeline/results/2026-11-27-final3/de_r1.tsv` and `de_r2.tsv`: 15 of the 28 turns with
stale drafts accepted none of them).

Now, with 3 drafts or more, `Model::forward` takes a callback: the LM head screens and rescores
the question's row first, the session decides on it whether the first draft is accepted
(`Session::first_accepted`, the test `accept_drafts` makes), and only then are the drafts' rows
screened. A rejected stale reply then costs one screen row instead of all; an accepted one costs a
second pass over the screen. Under sampling the uniform draw for the first draft is taken before
the pass and handed to `accept_drafts`, so the draws come in the same order as before.

Each row's candidates are those of a single pass. A row's screen scores do not depend on the
other rows of the tile, and each thread keeps its best `screen_k` rows of its own range. That
keeping now orders by (value desc, id asc), a total order, so the union of the threads' lists
holds the best `screen_k` whatever the split; before, two equal values at the last place could
keep either id depending on the heap's history (it never showed, but the first pass runs on 4
threads and a decode of the same token on 3).

The first pass, measured with `build/fwd_bench` at position 2400 on 4 threads, 12 tokens (the
question's tail and the drafts), 9 times in each of 4 runs, the medians of the runs (`r`: the
first draft rejected, `a`: accepted):

| drafts | one pass for all rows | first rejected | first accepted |
|---|---|---|---|
| 7 | 232.9 to 236.8 ms | **200.4 to 212.1 ms** | 227.9 to 245.9 ms |
| 3 | 178.3 to 187.9 ms | **169.0 to 176.2 ms** | 183.2 to 192.1 ms |
| 2 | 167.7 to 174.6 ms | 171.5 to 178.0 ms | 184.9 to 189.4 ms |

With 7 drafts a rejection saves about 29 ms and an acceptance costs about 6 ms; with 3 drafts
about 12 ms and 2 ms. With 2 drafts it does not pay, so it starts at 3.

Exactness: the forward with the callback accepting gives byte for byte the candidates and hidden
states of the single pass (`fwd_bench --dump`, 12 tokens with 8 rows); `g4 bench
bench/conversation.txt --live 300 --eager --stt-late` leaves the same cache and replies as before,
with stale drafts, with `--no-stale` and with `--no-mtp`; `tests/session_test.cpp` passes.

Rejected with it: the screen on fewer threads for few rows (audit item: 3 streaming threads read
less than 2). Measured the same way, 1 row on 2 threads instead of 3 took 103.2 ms instead of
100.1 (median of 4 runs), 2 rows 116.7 instead of 112.7: the screen's arithmetic is not hidden by
2 threads.
