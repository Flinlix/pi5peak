# 0020: The bench feeds 20 ms blocks and releases at the end of the file; two more columns

Date: 2026-11-28. Status: accepted (measurement only).

The bench fed each question WAV in blocks of 80 ms, each when its last sample would have been
recorded, and the last block (shorter) was waited for in full: the release came 0 to 60 ms after
the end of the file (a mean of about 28 ms), more pause than the recording holds. Partials, due
after every 500 ms of new audio, came only at block ends, so every 560 ms. The capture delivers
periods of 20 ms (`alsa.h`), so the bench feeds 320-sample blocks now, the last one when its own
last sample would have been recorded: the release comes at the end of the file, and partials
are due as with the capture.

Two columns are new in the bench's TSV, before the transcript:
- `final_start_ms`: from the release until the final transcript begins, that is the LLM forward
  that was in flight at the release (and the rest of a partial, which stops between encoder
  layers);
- `stt_final_ms`: the final transcript's own compute time.

The build of decision 0019 with this bench (`results/2026-11-28-abort/a0_r1`, `a0_r2`, German, one run at a
time): time to first audio median 398 and 356 ms (mean 480, 496 ms), 12 and 13 hits of 15; the
final began a median of 42 and 29 ms after the release (mean 59, 51 ms; up to 272 ms) and took a
median of 152 and 154 ms. Numbers of earlier decisions were measured with 80 ms blocks.
