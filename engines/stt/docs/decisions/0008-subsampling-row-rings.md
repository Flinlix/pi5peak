# 0008: Subsampling with the first stage in per-thread row rings

Date: 2026-11-28. Status: accepted (a small gain, and the large buffer is gone).

## Idea
The subsampling wrote the whole output of its first stage (conv0 + ReLU, [4T][64][256] f32:
8.4 MB at 32 frames, 197 MB at 60 s) and then read it back for the depthwise conv of the
second stage, so the 8.4 MB went through memory. The ReLU of the second stage and the
transpose before the output linear ran on one thread. Now each thread computes the conv0 rows
its depthwise rows need into a ring of three rows (192 KB, row ti in slot ti % 3), so the
first stage stays in the core's cache, and the ReLU and the transpose run on all threads.

## Exactness
Every conv0 row, depthwise tap and ReLU is the same operation on the same values in the same
order as before (the taps in the order dt, df; ReLU as `std::max(x, 0.f)`, which keeps -0).
A conv0 row needed by two threads is computed by both, identically. Checked: the encoder output
of the 105 files of 0005 and their transcripts are byte-identical to the build before.

## Measurement
The subsampling stage in the profile (`STT_PROF=1 STT_REPS=8 pk enc`, the 2.5 s German
question q03, 32 frames, the last of 8 encodes, three rounds alternating with the other
builds): 7.4, 7.2, 7.5 ms before 0005; 6.2, 6.0, 5.8 ms with 0005 to 0007; 5.3, 6.2, 5.4 ms
with the rings. On the 30 benchmark finals (as in 0005) the sums of the fastest were 4038,
3995, 3977 ms before and 3989, 3947, 4008 ms after: about 0.7 ms per final, inside the spread
of one round. Kept for the stage time and because the 8.4 MB (197 MB at 60 s) buffer is gone.
