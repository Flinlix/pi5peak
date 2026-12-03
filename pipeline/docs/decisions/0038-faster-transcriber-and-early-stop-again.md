# 0038: The faster transcriber and the early stop, tested again on the early start

Date: 2026-12-01. Status: left out (neither passed the rule for its speed); nothing in the code changed.

Decision 0035 left both out only because of the errors of the replies transcribed again. Since
decision 0036 the owner's blind listening outweighs those errors, and the owner reopened both. All
other limits stayed, and the old runs do not count here.

## What was compared
- **main**: 46696d8, with the early start (0036).
- **stt**: main and the transcriber patch of 0035, unchanged. engines/stt/, engines/llm/ and engines/tts/ are the same as
  in 794ff0c, so its 1509 of 1509 identical FLEURS transcripts still apply.
- **comb**: stt and the early stop, adapted to 0036: drafting ends once the speech would start at
  once, also with an open word. The early stop alone was not built; comb against stt shows what it adds.

Both passed make check and make test. Then came 5 short rounds (24 tokens) in German, Spanish and
French, and 4 full-length rounds (120) in all 5 languages with the replies saved. Each round had all
three builds, one at a time. All 105 runs were valid at the first attempt, under the load limits of
0035. Everything is with the default voice; other voices are not covered.

## The rule, written before the builds and runs
- Transcripts, replies and stop reasons are the same as main's in the round, and no turn has an
  underrun that main's does not have.
- Over the 15 short pairs the mean is below 0 by more than 2 standard errors, and no language is
  above 0 by more than 1. This holds for stt and comb against main, and for comb against stt,
  or comb is not proposed.
- The errors of the replies transcribed again are reported and do not decide. What passes goes
  to the owner's blind listening. No runs are added.

## Results
The texts were identical in all 525 turns of each build, with no underruns. Times are the mean to the
first sample, as in 0035: the paired difference in ms, its standard error in brackets.

| short (5 pairs a language) | stt against main | comb against main | comb against stt |
|---|---|---|---|
| German | **+6.6 (5.1)** | -11.7 (7.7) | -18.3 (6.6) |
| Spanish | -29.5 (7.6) | -18.8 (9.5) | **+10.7 (2.8)** |
| French | -24.6 (6.8) | -54.0 (4.0) | -29.4 (8.2) |
| all 15 | -15.8 (5.5) | -28.2 (6.4) | -12.3 (5.6) |

- **stt is out:** German is above 0 by 1.3 standard errors.
- **comb is not proposed:** against stt, Spanish is above 0 by 3.9 standard errors (slower in 5 of 5
  pairs). Against main alone, comb met every limit.

The full-length times were reported, not part of the rule (4 pairs a language):

| full length | stt against main | comb against main | comb against stt |
|---|---|---|---|
| German | -5.8 (7.9) | -36.6 (4.7) | -30.8 (4.5) |
| English | -1.9 (7.1) | -34.4 (5.0) | -32.4 (10.1) |
| Spanish | -26.0 (5.1) | -40.1 (4.8) | -14.1 (2.5) |
| French | -18.6 (8.5) | -51.8 (9.4) | -33.2 (8.9) |
| Portuguese | -12.0 (3.5) | -11.9 (6.9) | +0.0 (7.9) |
| pairs sooner | 16 of 20 | 20 of 20 | 18 of 20 |

- The medians over all turns of a language were lower than main's for both builds, short and
  full length. For stt, the run median was higher in 1 of 15 short pairs and 2 of 20 full-length
  pairs; for comb, in 1 of 15 and 0 of 20.
- The final came 3.8 to 5.9 ms sooner than main's in every comparison.
- The wait at the release rose with stt in German (short 34.3 to 35.1 ms, full 33.6 to 45.6) and Spanish
  (36.2 to 43.4, 29.4 to 42.2), and with comb in Spanish (36.2 to 47.5, 29.4 to 30.4). Elsewhere it fell.
- Starts with an open word, short (of 225) and full length (of 300): main 173 and 219, stt 174 and
  231, comb 175 and 227.

Errors of the replies transcribed again, 300 full-length turns and 7464 words a build:

| | main | stt | comb |
|---|---|---|---|
| German | 41 | 40 | 41 |
| English | 6 | **8** | **9** |
| French | 31 | **32** | 28 |
| Spanish | 40 | 40 | 40 |
| Portuguese | 20 | 20 | 20 |
| all | 138 | 140 | 138 |

One question had more errors than main's code made on it in any of its 8 runs (4 here, 4 of 0036): English 11
with comb, 1 error in 2 of 4 rounds ("Rayleigh" heard as "Raylay"), and none in main's. 20 turns with
stt and 24 with comb started where none of those 8 runs did. As nothing passed, there was no
listening test, so how these replies sound was not judged.

Files: `results/2026-12-01-reopened/` (the runs, `times.txt` and `audio.txt`, in which "base" is main's code).
