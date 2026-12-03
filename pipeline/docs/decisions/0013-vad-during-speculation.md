# 0013: The end-of-speech detector sees the audio while a speculation runs

Date: 2026-11-26. Status: accepted (a correction; no gain at the benchmark's 300 ms pause). The end-of-speech transcript was removed on 2026-11-27 (decision 0019).

The energy VAD was fed only between the steps of the pipeline thread. A speculation started on a
partial runs until the next partial is due (`partial_ms`, 500 ms of new audio), so an end of
speech inside that window was seen only when the window closed, up to 500 ms late (found by a
research pass over the code). The speculation's stop check (between the LLM forwards) now pushes
the waiting audio into the STT stream and the VAD, and stops the speculation once the speaker has
been silent for `eos_ms`, so the end-of-speech transcript is made at once; unless the partial
being answered already holds all of the speech (it was made after the speech ended): then its
speculation is the one the release will want, and it goes on. The first version stopped it in
that case too and lost those drafts (turns 4 and 6: 0 instead of 6 and 7 speculated tokens, the
answer 300 to 400 ms later).

Measured in alternation, the build without and with the change on the same engine libraries
(`bench bench/audio/q*.wav`, no tools, two runs each, `results/2026-11-26-vadfix2/ab_novad_r1.tsv`, `_r2`,
`ab_vad_r1.tsv`, `_r2`): the median 1054 and 1045 ms against 987 and 993 ms, the mean 996 and 1004
ms against 995 and 994 ms, per turn -6 ms on average (5 turns faster, 4 slower), the replies the
same. With 300 ms between the end of speech and the release, the end-of-speech transcript (200 ms
of silence, then an encode of about 150 ms) is still not done before the release, so the change
moves little; it removes the dependence of the end-of-speech timing on the partial interval
(decision 0012's partial runs were partly measuring it) and matters for longer pauses.
`--eos 100 --eos-final` with it: medians 978 and 970 ms, means 1000 and 969 ms
(`results/2026-11-26-vadfix2/eos100_final_r1.tsv`, `_r2`); not made the default (one setting, two runs, and
the end-of-speech final would need the word error rate measured again).
