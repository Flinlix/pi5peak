# 0012: The complete log-mel frames are computed in push()

Date: 2026-11-28. Status: accepted.

## Idea
The stream computed the log-mel frames that are complete in `step()`. While the pipeline
speculates it hands the audio to the stream with `push()` only (pipeline `drain_audio()`,
between the LLM's forwards), so the frames of that audio were left for the release: up to the
whole pause after the end of speech, at about 45 us per frame (a double FFT and the
filterbank on one thread). `push()` now computes them, so the release only computes the last
frames that see the end padding, whoever calls `step()`. The pipeline needs no change.

## Exactness
A frame needs only its own 400 samples, pre-emphasized from the sample before, and the slice
it is computed from always starts two hops earlier, so it is the same bits whenever it is
computed. `make test` (`mel_check`) now also feeds a stream with pushes alone and checks that
its mel cache is byte-identical to that of a stream with a step after every push. The 105 files
of 0005 give byte-identical encoder outputs and transcripts.

## Measurement
As in 0009, but the last 500 ms of each question pushed without a step (as during
speculation), three rounds alternating:

| build | sum of fastest (3 rounds) | per question |
|---|---|---|
| mel in step() | 3639, 3629, 3551 ms | 120.2 ms |
| mel in push() | 3585, 3596, 3516 ms | 118.9 ms |

About 1.4 ms per final with a 500 ms backlog (the backlog is whatever the speculation left;
without one nothing changes). The cost moves to `push()`: about 0.4 ms per 80 ms of audio.
