# 0024: Partials every 300 ms, and at least 200 ms after the last one was computed

Date: 2026-11-28. Status: accepted (measured; exact).

While the button is held, a partial transcript was due after every 500 ms of new audio; the LLM
prefills it and speculates a reply until the next is due (decisions 0001, 0013). A reply is
served only for the final's exact text, so the interval changes when work is done, never what
is computed: the transcripts and replies are the same in every run below.

A partial re-encodes all the audio so far (stt decision 0001), so it costs more the longer the
question: the final of the benchmark's questions (1.7 to 2.7 s) takes 100 to 170 ms, of 6.5 s
about 300 ms, of 11 s about 550 ms. The next partial was due `partial_ms` after the last one
began, and the audio that came during its encode is pushed after it: once an encode takes longer than the interval, the next
partial is due at once and the speculation on the last gets no time. `partial_gap_ms` adds a
floor: the next partial is due `partial_ms` after the last one began, or `partial_gap_ms` after
its encode ended, whichever is later (0: no floor, as before).

`bench bench/audio/q*.wav`, German, alternating, one run at a time (`results/2026-11-28-series/`):

| | median time to first audio | mean | hits of 15 | the final begins after the release, mean |
|---|---|---|---|---|
| 500 ms (`base_r1` to `_r3`) | 391, 427, 386 ms | 471, 461, 452 ms | 13, 12, 13 | 72, 59, 65 ms |
| 400 ms (`p400_r1` to `_r3`) | 375, 365, 364 ms | 423, 422, 426 ms | 13, 12, 12 | 23, 33, 30 ms |
| 300 ms (`p300_r1` to `_r6`) | 300 to 408 ms | 383 to 429 ms (410) | 12 to 15 | 6 to 19 ms |
| 250 ms (`p250_r4`, `_r5`) | 392, 444 ms | 475, 472 ms | 12, 11 | 5, 4 ms |
| 200 ms (`p200_r4`, `_r5`) | 526, 524 ms | 580, 580 ms | 1, 0 | 1, 2 ms |
| **300 ms, gap 200 ms** (`g200_r1` to `_r3`) | **281, 312, 372 ms** | **371, 386, 390 ms** | 15, 14, 14 | 8, 8, 8 ms |

At 200 and 250 ms the partials leave the speculation too little time (at 200 ms it holds no
tokens at the release). French at 300 ms (`fr_p300_r4`, `_r5`): a median of 430 and 486 ms, a
mean of 473 and 487 ms (500 ms: 525, 514 ms; 482, 465 ms), inside the spread.

Long questions: 8 made of 3 or 5 of the benchmark's questions in a row (6.2 to 6.7 s and 10.7
to 10.9 s; the WAVs joined end to end, as the bench would record them), the same way:

| | median | mean | the 11 s turns |
|---|---|---|---|
| 500 ms (`long_p500_r1` to `_r3`) | 730, 756, 783 ms | 660, 742, 692 ms | 797 to 1006 ms |
| 300 ms (`long_p300_r1` to `_r3`) | 806, 768, 735 ms | 776, 758, 745 ms | 733 to 1080 ms |
| 300 ms, gap 200 ms (`long_g200_r1` to `_r3`) | 740, 778, 792 ms | 675, 743, 719 ms | 801 to 883 ms |

300 ms alone costs about 60 ms on the mean there; with the gap it is inside the spread of 500
ms. The final itself (a median of 320 to 360 ms over these turns) is most of the time to first
audio.

Consequences: `partial_ms` 300 and `partial_gap_ms` 200 by default (a config key of its own;
bench `--partial-gap MS`). The cost is about 55 % more partials while the button is held (80
instead of 51 for the 15 questions; 4 to 7 a question instead of 3 to 4), so more power drawn
while the user speaks.

The build with these defaults and no bench options (`final_r1`, `_r2`): German a median of 372
and 362 ms, a mean of 420 and 393 ms, 14 and 15 hits, no underruns; the long questions
(`long_final_r1`) 771 ms, mean 678 ms; French (`fr_final_r1`) 526 ms, mean 487 ms.
