# 0021: The release may stop the speculative step in flight; off by default

Date: 2026-11-28. Status: removed (2026-11-28, the owner's decision).

At the release the final transcript waits for the LLM forward in flight (decision 0020: a mean of
51 to 59 ms, up to 272 ms). llm decision 0024 lets a speculative step stop at its next layer's
end and be redone exactly. `spec_abort` says when the release uses it: 0 never, 1 when the
speculation already holds the text the speech starts on (4 words, 24 bytes: then the step's token
is not needed before the first audio), 2 also when speech came 1.6 s after the partial it answers
(the reply is then likely stale), 3 always. Prefills are never stopped: the final needs their
tokens as well.

`bench bench/audio/q*.wav`, German, alternating, one run at a time (`results/2026-11-28-series/`):

| | median time to first audio | mean | final begins after the release, mean | hits |
|---|---|---|---|---|
| `--abort 0` (`base_r1` to `_r3`) | 391, 427, 386 ms | 471, 461, 452 ms | 72, 59, 65 ms | 13, 12, 13 |
| `--abort 1` (`a1_r1` to `_r3`) | 347, 371, 365 ms | 419, 481, 443 ms | 36, 55, 76 ms | 12, 11, 13 |
| `--abort 3` (`a3_r1` to `_r3`) | 487, 362, 465 ms | 446, 438, 483 ms | 40, 31, 35 ms | 12, 11, 10 |

With 3 the final begins sooner (a median of 3 to 11 ms after the release; the rest are prefills),
and a stopped step of a reply that the final then serves is done again after it; the
time to first audio is not shorter. 1 is inside the spread of 0. With partials every 300 ms
(decision 0024) the final begins a mean of 6 to 13 ms after the release without it.
With both (`p300a1_r4`, `_r5`, against `p300_r4`, `_r5` of the same round): a median of 299 and
359 ms (408, 382 ms without), a mean of 393 and 397 ms (423, 407 ms), inside the spread of the
five 300 ms runs (a mean of 383 to 429 ms): little is left for it to stop.

The transcripts and replies are the same in all runs.

Consequences: `spec_abort` stays, 0 by default; the bench takes `--abort N`.

## Removed

`spec_abort` and bench `--abort` are removed, and with them the mechanism in the LLM (llm
decision 0024).
