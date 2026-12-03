# 0044: How long an unchanged transcript ends a hands-free turn is a setting

Date: 2026-12-03. Status: decided by the owner ("Just make it adjustable").

## Context

A hands-free turn ends after a pause (`vad_end_ms`, 600 ms), and also when its transcript has
stayed the same for `vad_end_ms` of audio while the pause detector still hears sound: a street,
music, a fan whose sound comes and goes (decision 0031). On 1 December 2026 this second rule was
measured on 40 German and 40 English FLEURS clips read aloud (rules written before the run,
`~/.cache/pi5peak-research/2026-12-01-unchanged/` on the Pi): it ended 28 German and 11 English
turns, 21 and 9 of them without words (most within 1.1 s of a clip's start), and 7 German and 2
English turns with words, which lost 0.66 to 10.42 s of the speech that followed; the transcript
had then been the same for 640 to 1040 ms. A longer time would end fewer turns of slow speakers
and end a noise later.

## Decision

A config key, `vad_unchanged_ms` (and `--vad-unchanged MS` for `pi5peak bench`): how long the
transcript of a hands-free turn must stay the same to end it. 0, the default, is `vad_end_ms`, so
nothing changes unless it is set; otherwise 100 to 60000. It is an optional key, which the
compatibility guide counts as a minor addition; the version stays as it is until the next release.

## Measured

- `pipeline/tests/handsfree_turns_test.py` streams bursts of noise without words (200 ms at about
  -21 dBFS, 200 ms at about -44 dBFS; the pause detector hears speech in each burst, so only this
  rule can end the turn): by default the turn ends after the transcript was the same for 0.6 to
  1 s (720 ms), with `vad_unchanged_ms` 2000 after 2 to 2.4 s (2000 ms).
- With a steady noise the pause detector's floor follows the noise, and the pause ends the turn
  after `vad_end_ms` whatever this key says (600 and 640 ms in the probe): the key is for sound that
  comes and goes.
- The default is unchanged: `make test` passes as before (the transcripts, replies and speech as
  recorded).
