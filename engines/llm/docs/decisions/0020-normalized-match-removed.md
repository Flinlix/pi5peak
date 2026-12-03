# 0020. The normalized match is removed: every reply is conditioned on the exact final text

Date: 2026-11-27. Status: accepted (measured; the owner's decision to remove it).

Decision 0010 let a reply speculated on a partial transcript serve a final that differed from it
only in punctuation or case: the reply had been conditioned on the partial's text, and the cache
was repaired to the final text after it. It was made for speech recognizers whose partials have no
punctuation. The speech recognizer of the pipeline writes its partials as it writes the final
(the same exact encode, stt decision 0001), so the match fires only where a partial and the
final differ in a question mark or a capital.

Measured in the pipeline (`pipeline/results/2026-11-27-ablation/`, the bench's turn column `spec_norm` while
it existed; 15 questions per run, one run at a time):

| | turns it served | median time to first audio | mean |
|---|---|---|---|
| German, with it (`base_r1`, `_r2`) | 0, 0 | 513, 403 ms | 572, 488 ms |
| German, without (`nonorm_r1`, `_r2`) | | 541, 483 ms | 563, 513 ms |
| English, Spanish (`lang_en`, `lang_es`) | 0 | | |
| Portuguese (`lang_pt`) | 1 | | |
| French, with it (`fr_base_r1`, `_r2`) | 4, 7 | 660, 619 ms | 633, 567 ms |
| French, without (`fr_nonorm_r1`, `_r2`) | | 613, 609 ms | 621, 588 ms |

In French it saved 130 to 200 ms in some turns and cost 100 to 400 ms in others; on the mean the
two are the same. Without it, the speculations of those turns went in as stale drafts for the
exact text instead and were mostly accepted (turns 1, 7 and 12: all of their 3 to 7 tokens). Its
costs besides: the replies it served were answers to another text (once a French reply differed
from the exact one, decision 0017), the cache repair after each, and the code of both.

Removed: `SessionConfig::eager_normalized`, `ReplyStats::repaired`, the repair in the work ahead
and in `truncate_last_reply`, `g4 bench --exact-eager`, pipeline bench `--no-normalized`. A final
that differs from the partial in any way is answered from its own text, with the speculation's
tokens as drafts (0011, 0019). `tests/session_test.cpp` checks that path where it checked the
repair (scenarios 3 and 6).
