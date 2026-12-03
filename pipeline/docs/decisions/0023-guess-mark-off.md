# 0023: A partial speculated as a question; measured, no gain, off by default

Date: 2026-11-28. Status: removed (2026-11-28, the owner's decision).

A speculated reply is served only when the final transcript is exactly its partial (llm decision
0020). In French the final often differs from the last partial only in its closing question
mark, which the speech recognizer writes once the question has ended. `spec_guess_mark` adds "?"
to a partial that does not end in `.`, `!` or `?` before it is speculated on, so such a final
matches. Replayed on the logged French turns it saved a mean of 60 to 83 ms. A reply is still
conditioned on exactly the text it serves, so the replies are unchanged.

`bench --lang fr --system bench/system_fr.txt bench/audio_fr/q*.wav`, alternating, one run at a
time (`results/2026-11-28-series/`):

| | median time to first audio | mean | hits |
|---|---|---|---|
| without (`fr_base_r1`, `_r2`) | 525, 514 ms | 482, 465 ms | 11, 10 |
| `--guess-mark` (`fr_guess_r1`, `_r2`) | 527, 486 ms | 487, 498 ms | 11, 12 |

No gain on the mean. It works on some turns and costs on others: turn 7 came 149 and 161 ms
after the release with it (345 and 158 ms without), turn 6 at 1038 and 1073 ms (689 and
865 ms): its speculation on the guessed question held no tokens the final could use. The
transcripts and replies are the same.

Consequences: `spec_guess_mark` stays, off by default; the bench takes `--guess-mark`.

## Removed

`spec_guess_mark` and bench `--guess-mark` are removed.
