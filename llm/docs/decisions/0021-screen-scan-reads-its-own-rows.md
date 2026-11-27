# 0021. Each thread scans the screen rows it computed itself

Date: 2026-11-28. Status: accepted (a correctness fix).

The LM head screens the vocabulary in groups of 4 rows (decision 0005): with `nth` threads,
thread `t` computes the rows `[4 a, 4 b)` with `a, b = split(kVocab / 4, t, nth)`. The scan
for the best `screen_k` rows then split the vocabulary again, by single rows
(`split(kVocab, t, nth)`), with no barrier between the two. The two splits differ at the borders:
with 3 threads the screen gives `[0, 87380)`, `[87380, 174760)`, `[174760, 262144)` and the scan
`[0, 87381)`, `[87381, 174762)`, `[174762, 262144)`. Rows 87380, 174760 and 174761 were scanned by
one thread while another was still writing them, so their value could be the previous pass's.

It could change a reply only if one of those three rows belonged among the best 128 and its stale
value moved it in or out; nothing measured showed it, but a batch must compute what single tokens
compute (0004), whatever the timing. Now each thread scans `[4 a, 4 b)`, the rows it wrote itself
(the exact head, `exact_head`, writes and scans by single rows as before). `tests/session_test`
passes.
