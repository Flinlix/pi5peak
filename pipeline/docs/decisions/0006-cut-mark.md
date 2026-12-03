# 0006: An interrupted reply is marked as cut in the context (" …")

Date: 2026-11-24. Status: accepted (owner's choice after decision 0005).

Measured with the benchmark questions before decision 0008, whose speech ended about 0.85 s (not
300 ms) before the release; the comparisons here hold, the absolute times are those of 0008.

An interrupted reply stays in the LLM context as the part that was heard (unchanged), followed
by `Config::cut_mark` (default `" …"`, `""` for none; adapter config key `cut_mark`) when text
was cut: `g4::Session::truncate_last_reply(keep, cut_mark)`. Nothing unspoken goes back in;
the mark only shows the model that the reply was interrupted. Nothing heard: the reply is `…`.

Measured with `tools/long_run.py 200` (same conversation as decision 0005: 15 questions in a
loop, every third reply interrupted 1.5 s after it became audible):

| | without mark (`results/2026-11-24-long-run/long_run.tsv`) | with " …" (`results/2026-11-24-long-run/long_run_cutmark.tsv`) |
|---|---|---|
| uninterrupted replies that end mid-sentence | 43 of 177 | 12 of 146 |
| planned interruptions that hit a playing reply | 23 of 66 | 54 of 66 |
| peak RSS | 2632 MiB | 2638 MiB |
| TTFA median (first 30 / last 30 turns) | 328 ms (421 / 332) | 374 ms (563 / 374) |

Without the mark the model answered repeated questions with its own cut reply, so many replies
were too short to be interrupted at all; with it the replies stay whole and the interruptions
land. The 12 left are all one question ("Danke, das war alles für heute." -> "Gern …"), whose
first answer was cut after one word: greedy decoding copies that answer, mark included, when the
same words come again. The TTFA difference comes from the different replies (fewer of them
were pre-rendered), not from the mark (two tokens, written while idle).

Still open (not caused by the cut): a repeated "Wie spät ist es?" is answered from the earlier
get_time result instead of a new call.
