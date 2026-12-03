# 0005: Memory over a long conversation is bounded (~2.6 GiB); interrupted replies are copied

Date: 2026-11-24. Status: measured.

Measured with the benchmark questions before decision 0008, whose speech ended about 0.85 s (not
300 ms) before the release; the comparisons here hold, the absolute times are those of 0008.

`tools/long_run.py 200` (`results/2026-11-24-long-run/long_run.tsv`): the 15 benchmark questions spoken in a loop
in real time through the adapter, 200 turns (28.6 min), every third reply interrupted 1.5 s
after it became audible, tools prompt with get_time / get_date (registry). The 4096-token
context (eviction from 3072) filled many times over.

| | daemon RSS |
|---|---|
| engines loaded | 2046 MiB |
| turn 10 / 50 / 100 | 2499 / 2604 / 2627 MiB |
| turn 150 / 200 | 2631 / 2632 MiB |
| peak (VmHWM) | **2632 MiB** |

No swap; at least 5.4 GiB of the 8 GB Pi stayed available. The growth in the first turns is the
KV cache and work buffers being touched; it levels off once the context has been full (from
about turn 140 under 2 MiB per 50 turns: +1.3 MiB from turn 140 to 190, +1.1 MiB from 150 to 200). TTFA did not drift: median 394.5 ms over turns 1-30,
326 ms over the last 30 (326.5 ms overall; corrected on 1 December 2026, the script gave the upper of the two middle values: 421, 332 and 328; this prompt and the repeated questions make many
replies speculation hits). No errors, no context-full stops. An earlier run with a script bug
(far more interruptions) peaked at 2607 MiB.

Finding: an interrupted reply stays in the context as the heard part only ("Der Mond ist"), as
required. When the same question comes again, Gemma (greedy) copies that cut reply and ends
there: 43 of 177 uninterrupted replies ended without a sentence end, the first at turn 30. The
benchmark repeats its questions word for word, which makes this far more likely than in use,
but a cut reply in the context can still teach the model to stop mid-sentence. Also, a repeated
"Wie spät ist es?" was answered from the earlier tool result instead of a new call. Possible
remedies (not done, the owner decides): mark the cut in the context (e.g. "…" or "[unterbrochen]"
after the heard text), or sample with a small temperature.
