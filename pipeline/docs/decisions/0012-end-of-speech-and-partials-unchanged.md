# 0012: The end-of-speech final and the partial interval stay as they are

Date: 2026-11-26. Status: measured, nothing changed. The end-of-speech transcript was removed on 2026-11-27 (decision 0019).

Where the time goes after the release (`results/2026-11-26-baseline-v1/pi5peak_notools_1.tsv`, `_2`, 29
turns, medians): the final transcript 158 ms, its text to the first text out 0 ms when the
speculation was for the same text (167 to 282 ms when not), the rest of the first sentence
956 ms (14 tokens at about 68 ms), the first audio 30 ms. The final transcript and the
speculation before the release are the two levers outside the language model's decoding, which
runs at the DRAM roofline (llm decisions 0003, 0014). Measured with `bench bench/audio/q*.wav`
(no tools, the prompt of decision 0011), one run each (`results/2026-11-26-speedup/`):

| setting | median | mean | speculation hits | pre-render hits |
|---|---|---|---|---|
| default (partials every 500 ms, end of speech after 200 ms) | 1221 ms | 1031 ms | 7/15 | 2 |
| `--eos-final` (the end-of-speech transcript serves as the final) | 1218 ms | | 7/15 | 2 |
| `--eos 100 --eos-final` | 1226 ms | | 7/15 | 2 |
| `--eos 150 --eos-final` | 1204 ms | | 8/15 | 2 |
| `--partial 250` | 975 ms | 1059 ms | 11/15 | 0 |
| `--partial 250 --eos-final` | 968 ms | 1007 ms | 10/15 | 0 |
| `--partial 200 --eos-final` | 1194 ms | | 4/15 | 0 |
| `--partial 300 --eos-final` | 968 ms | 1028 ms | 11/15 | 0 |
| `--partial 350 --eos-final` | 1130 ms | 962 ms | 13/15 | 0 |

The transcripts and replies are the same in every run. The end-of-speech transcript is used
(`eos_final` in the turn) but is not ready at the release: 300 ms after the end of speech, the
pause detection and an exact encode of the utterance (about 150 ms on four cores, compute-bound,
stt decision 0003) are not both done, so the final waits for it nearly as long as for its own
encode. Shorter partial intervals move the median down to about 970 ms but not the mean: more
partials help the turns with long first sentences and cost the short ones their pre-rendered
audio (0 hits instead of 2: turn 14 from 236 to 556 ms, turn 6 from 317 to 829 ms), so they move
which turns are fast more than how fast the turns are. One run each cannot tell 350 ms's 5 % on
the mean from the run-to-run variation (about 150 ms on the median, decision 0008).

Consequence: the defaults stay. A shorter first sentence (a prompt) would save about 68 ms a
token but changes what the assistant says; it is the owner's choice and was not made.
