# 0036: The speech starts before the last word is complete

Date: 2026-11-30. Status: accepted for all five languages (measured; not exact; the owner's blind
listening test and decision).

Decisions 0014 and 0030 start the first sentence on complete words only. A word often takes
the LLM several tokens, at about 110 ms each, and the speech does not need its end: it stops
6 bytes before the end of its text.

## The change
- **The start.** If the complete words do not start the speech, the word still being written counts as
  one more word and is handed to TTS with them. It must be letters only (ASCII and two-byte
  Latin letters, in whole characters), and at least one complete word must come before it. The limits
  of 0030 apply to the bytes the speech can reach: the complete words and the open one, at most 6
  bytes more than the complete words.
- **The speech.** The model sees the open word, but its speech is meant to stop at the end of the
  last complete word (and 6 bytes before the end of its text, as before), so the open word is the
  context after it. The position is the estimate of 0014 (1.7 bytes a frame), no exact alignment, so
  the audio was tested. The next version is sent once another word is complete. If the reply ends
  without completing the sentence, the open word is dropped.
- **An interruption.** The heard text never has the open word.
- Later sentences start on complete words, as before. The start column of `bench` reads
  `inc<words>@<bytes>f...` for a start with an open word.

A replay of recorded word timings had shown that it could pay. No setting was changed after the results.

## Measured
Against 794ff0c (the same code as 5d74459, which the change was built on), in alternating order, one run
at a time, by the load rules of 0035; no run was disturbed. The rules were written before the runs. Times are
the mean of the paired differences of the runs' mean time to the first audio, with its standard error in
brackets (below 0 is sooner). Short is 24 tokens, 5 pairs a language; full is 120 tokens, 4 pairs a
language. A run has 15 questions. The runs are in `results/2026-11-30-openword/`.

| | short | full | full, median of all turns |
|---|---|---|---|
| German | -38.3 ms (3.3) | -72.0 ms (3.1) | 257 to 192 ms |
| English | | -18.8 ms (1.7) | **232 to 250 ms** |
| Spanish | -61.4 ms (11.8) | -55.1 ms (6.4) | 286 to 269 ms |
| French | -54.4 ms (5.1) | -48.5 ms (4.6) | 405 to 318 ms |
| Portuguese | | -41.9 ms (4.9) | 273 to 240 ms |

- All 15 short pairs: **-51.4 ms** (4.9), sooner in 15 of 15. All 20 full pairs were sooner too. The
  English median is later although its mean is sooner.
- 173 of 225 short turns and 223 of 300 full ones started with an open word.
- The transcripts, replies and stop reasons were the same in all 525 pairs of turns, with no
  underruns in either build.

## The spoken audio
The replies of the full runs, transcribed again and compared with their texts (300 turns and 7464
words a build):

| errors | all | German | English | French | Spanish | Portuguese |
|---|---|---|---|---|---|---|
| before | 140 | 44 | 4 | 32 | 40 | 20 |
| now | **136** | 40 | **6** | 30 | 40 | 20 |

The two more in English are one error in question 4, in two of the four runs. The build before
makes one there in 6 of its 12 runs. No question had more errors than that build ever made in it. This
passed its rule (the total not above the build before; a language above it is the owner's decision).

The owner heard 13 blind pairs of these replies (at most the first 8 s of each build, in random
order): 2 questions a language that started with an open word and whose audio differed, English
question 4 from a run with the error, and 2 controls with the same audio twice. The owner heard no
difference in any pair. **The owner's rule (2026-11-30): for the spoken audio, the listening verdict
outweighs the errors of the replies transcribed again**, which are the transcriber's errors too. It
does not change the limits for the transcriber, or that transcripts and replies stay identical and no
underruns are added.

## Interruptions
`bench --interrupt`, 15 questions a run, with one more line in the log (the text TTS had, the heard
text, the reply): the heard text must be the first words of the reply, all complete.

| test | presses in the first sentence of a start with an open word | with the open word still open and some text heard | failures |
|---|---|---|---|
| 0, 300, 700 and 1200 ms after the first audio, 5 languages (20 runs) | 221 | 0 | **0** |
| the LLM held for 2.5 s after such a start, 700 and 1200 ms, 5 languages (10 runs) | 109 | 82 | **0** |

The second test was added, with its own rule, because the first one did not reach that case.
5 control runs of the code before (700 ms) had no failures either. Not compared: how many words
the heard text has against the build before. It is an estimate from what has played (0006).

`make check` and the whole `make test` passed before any of the runs.
The machine code merged is the one tested (the same `.text` and `.rodata`). All runs, in every language,
used the benchmark's default voice (Jette); other voices were not measured.
