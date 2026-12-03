# 0011. A speculative reply to another text is verified as drafts; the drafter reads 64 clusters

Date: 2026-11-24 (ideas from an independent "rethink" review). Since 2026-11-27 the stale tokens are verified in the question's last prefill pass, not in a pass of their own (decision 0019).

## Context

Eager speculation (0006, 0010) answers the newest partial transcript. When a new partial arrives, or the final transcript differs (for example, the last word appears only in the final), that reply was thrown away and the reply started from nothing: about 750 ms to the first sentence. The thrown-away reply is often still mostly right ("Octopuses can live for...").

## Decision

- **Stale drafts.** When a speculation is dropped because the text changed, its tokens are kept (`stale_`). The next `gen_start` decodes the new text's tail and the generation prompt except the last token. Then, in one forward pass, it verifies that last token followed by up to 7 stale tokens, with all those rows through the full model (n_out = 1 + k).
  - It accepts the longest prefix the target agrees with, using the same rule as MTP: greedy argmax, or speculative sampling.
  - The accepted tokens are emitted at once, and the bonus token continues the reply.
  - This is exact with respect to the new text.
- This applies both to a final that differs from the last partial and to a new partial during speculation, where the previous partial's reply becomes the drafts.
- **Drafter.** The centroid head scores the top 64 of 2048 clusters (8192 candidates) instead of 32. The confidence softmax runs over the scored candidates only (a first version read stale entries and halved acceptance).

## Measurements (bench/conversation.txt)

The table is the measurement run of this decision. The README cites the final re-run of the same scenarios (`results/2026-11-24-final/final_eager_late.txt`: mean 489, median 552, p90 749 ms, 65/95; `results/2026-11-24-final/final_eager_norm.txt`: mean 45, median 0, p90 129 ms, 42/55); the two runs differ by run-to-run noise.

| Scenario | mean TTFS | median | p90 | stale drafts accepted |
|---|---|---|---|---|
| eager, last word only in the final (`--stt-late`), without stale drafts | 664 ms | 686 ms | 834 ms | – |
| the same, with stale drafts | 494 ms | 553 ms | 761 ms | 65/95 |
| eager, lowercase unpunctuated partials (`--stt-norm`), before | 102-123 ms | 0-124 ms | – | – |
| the same, with stale drafts across partials | 45 ms | 0 ms | 127 ms | 42/56 |

- The replies of the stale-draft path are byte-identical to the plain path (md5 of all replies).
- `tests/session_test.cpp` covers stale drafts on another question, and stale drafts across partials followed by a truncation.
- Drafter clusters, 2 reps: mean TTFS 720 ms with 32 clusters (acceptance 258/506), 700 ms with 48, 693 ms with 64 (264/486).

## Rejected

- **Stopping drafts on cumulative path probability** (product of drafter confidences below c, kmax 6). With c = 0.15 / 0.25 / 0.35 the mean TTFS was 805 / 751 / 724 ms, against 693 ms for a per-step p_min of 0.5 with kmax 3. The drafter's confidences are not calibrated well enough for that.

## Note on exactness (correcting the README's wording)

A *normalized* eager match (0010) delivers the greedy reply to the *partial's* text, not to the final's. The two differ only in punctuation and case, and the cache is repaired to the final text afterwards. Every other path (exact match, stale drafts, MTP, partial prefill) is exact with respect to the text being answered. `--exact-eager` turned normalized matching off; stale drafts then still recover most of the speed. (The normalized match was removed on 2026-11-27, decision 0020: every path is now exact.)
