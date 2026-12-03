# 0022: A word before a comma counts as complete; measured, no gain, off by default

Date: 2026-11-28. Status: removed (2026-11-28, the owner's decision).

The speech of a reply starts at 4 complete words of 24 bytes (decision 0014). A word is
complete when a space or a line break follows it, so "Ja, gern" holds one complete word until
the next space comes. `word_end_punct` lets a word end at `,`, `;` or `:` right after a letter
too: the start rule may be met one token sooner where a clause ends there.

`bench bench/audio/q*.wav`, German, alternating with the runs of decision 0021, one run at a
time (`results/2026-11-28-series/`):

| | median time to first audio | mean | hits |
|---|---|---|---|
| without (`base_r1` to `_r3`) | 391, 427, 386 ms | 471, 461, 452 ms | 13, 12, 13 |
| `--punct-words` (`punct_r1` to `_r3`) | 397, 384, 388 ms | 428, 470, 456 ms | 14, 11, 12 |

Inside the spread. It changed no start in these replies: the bench's `start` column (the
words the speech started on) is the same in every turn of all six runs. The transcripts and replies are the same.

Consequences: `word_end_punct` stays, off by default; the bench takes `--punct-words`.

## Removed

`word_end_punct` and bench `--punct-words` are removed.
