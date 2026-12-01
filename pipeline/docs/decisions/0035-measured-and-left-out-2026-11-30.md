# 0035: Measured and left out (2026-11-30): early stop, merged pass, pre-start, faster STT and TTS, hands-free early final

Date: 2026-11-30. Status: rejected (nothing of it is in the code). The rule for errors is new.
Decision 0037 corrects two statements below; decision 0036 adds to the rule for the spoken audio.
The early stop and the faster transcriber were tested again in decision 0038, and left out again.

## The rule: no quality loss
Owner, 2026-11-30: the errors must not get greater than the baseline's, in any part. This replaces
the 0.2 points of word error rate that were allowed for the transcriber. For the transcriber that means at most 5.22 % (German) and 5.48 % (English) on the full FLEURS
sets (862 and 647 clips). Transcripts and replies stay identical, with no added underruns. A change
that can alter the spoken audio is also checked by transcribing the saved replies and comparing
them with their texts, and by the owner's blind listening.

All runs compare with 794ff0c, in alternating order, one at a time. A run counts only if the other
programs used less than 5 % of a core before and during it (the coding assistant that started the
runs not counted, about 1 %) and nothing was throttled. The rules
were written before the runs. Times are the mean time to the first audio: the mean of the paired
differences of the run means (below 0 is faster), with its standard error in brackets. "Short" is 24 tokens, "full" is
120. A run has 15 questions. In every comparison of pipeline runs below the transcripts and replies
were identical, with no underruns.

## Dropped by their speed
- **Merged pass** (the user's text and the first drafts in one LLM pass). 5 short pairs each in
  German, Spanish and French. Alone: German **+24.5 ms** (6.2, slower in 5 of 5), Spanish -23.7
  (13.5), French -33.0 (9.4). On top of the early stop: German **+14.4** (3.9, slower in 5 of 5),
  Spanish -41.9 (13.6), French -25.0 (6.5). No language may get slower by more than one standard error.
- **Pre-start** (the first audio frames made before the release, on top of the early stop).
  15 short pairs: +0.8 ms (5.1); German -3.1 (11.6), Spanish **+11.3** (8.6), French -5.8 (4.4).
  Full length, 2 pairs a language: Portuguese +56.1 (8.8). Audio was prepared in 58 of 225 short
  turns and 37 of 150 full ones.

## Dropped by their errors
- **Hands-free early final** (the final made from the audio up to 120 or 150 ms before the release,
  so 480 or 450 ms of the pause instead of 600). Measured offline with the hands-free VAD of 0031
  on both full FLEURS sets, with noise at the clip's own level before and after each clip. Added
  errors against the final at 600 ms, in points:

  | cut | German | English |
  |---|---|---|
  | 480 ms | +0.01 (0.13) | **+0.84** (0.29) |
  | 450 ms | -0.03 (0.13) | **+1.47** (0.36) |
  | 450 ms if the text at 300 ms is the same | -0.22 (0.11) | **+0.68** (0.23) |

  Not built. stt 0004 stands. The same run shows a limit of the hands-free mode itself: its
  turns transcribed at 600 ms give 5.96 % in German and **25.85 %** in English, while the whole clips
  give 5.22 and 5.48 %. The errors are in the quiet recordings: English clips whose
  speech (the 90th percentile of the 20 ms frames) is below -50 dBFS, 409 of 647, have 36.5 %, and 38
  of them start no turn; above -40 dBFS it is 5.9 to 6.7 %. The cause was not tested here.
- **Early stop** (drafting ends once there are enough words to start the speech) and the
  **faster transcriber** (one patch of exact changes: mel, the decoder's joint, the int8 GEMM and the
  subsampling).
  - The early stop alone: 15 short pairs, -22.1 ms (7.8).
  - The transcriber patch: 1509 of 1509 FLEURS transcripts identical, and the partials, finals and
    checksums of the test recordings too; the final 101.3 to 96.5 ms, a partial 113.3 to 101.7 ms.
  - Together: 15 short pairs, -34.4 ms (7.2).
  - Then the spoken audio, 4 full-length rounds in 5 languages (300 turns, 7464 words a build), each
    build against 794ff0c:

  | | 794ff0c | transcriber patch | both |
  |---|---|---|---|
  | errors of the transcribed replies | **141** | **143** | **144** |
  | German, ms | | -15.4 (2.1) | -19.8 (3.5) |
  | English | | -2.5 (9.1) | -22.9 (4.9) |
  | Spanish | | -27.2 (6.2) | -48.6 (3.4) |
  | French | | +2.0 (4.7) | -20.2 (4.6) |
  | Portuguese | | -11.2 (5.5) | -36.8 (8.7) |

  Both have more errors than the baseline, so both are left out (the owner's decision). The
  extra errors are in two questions, German 11 ("Rayleigh") and English 4 ("tidally" heard as
  "tidily"). The baseline makes them too, in some of its runs (6 of 8 for English 4), so chance is
  possible, but a small loss cannot be ruled out, and no rounds were added to change the result.

  Even with identical texts, the audio changes: the start rule (0030) uses the measured token time,
  which differs between the builds (English median 109 ms before, 119 with the transcriber patch), and
  a start moves when it crosses the threshold. In English questions 4 to 6, 20 bytes need at most
  118 ms a token: 109 ms starts there, 121 ms waits for more words. Why the token times differ is not known.

## Faster TTS frames: left out
One patch of changes, exact in the engine: 840 of 840 fixed outputs and 1500 of 1500 utterances with
random live-like calls are identical. A frame takes 5.4 ms less (about 14 %), but the first audio
does not come visibly earlier (-0.7 ms (3.0), 10 pairs). In the audio test two turns started where
no baseline run did, which its rule did not allow. With this test's 150 turns the errors of the
transcribed replies were 1.90 % before and 1.82 % after, with no underruns. The new layout of the
keys and values alone makes a steady frame on one core 4 % faster (9 % beside a program that uses
much memory); gaps and live audio were not measured with it.
