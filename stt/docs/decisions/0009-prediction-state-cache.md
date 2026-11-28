# 0009: The decoder takes the prediction states of the last decode

Date: 2026-11-28. Status: accepted.

## Idea
The TDT prediction network (embedding, two LSTM layers, then j_pred) runs once per emitted
token: about 7 MB of int8 weights, 0.7 to 1 ms per token on 4 threads, so 8 to 12 ms for a
benchmark question (`STT_PROF`: "decoder lstm" 8.5 to 11.9 ms of a final). Its state after a
token depends only on the tokens so far, never on the audio. The final transcript mostly
repeats the tokens of the last partial, and the start state (after the blank symbol from the
zero state) is the same for every utterance.

The decoder now keeps the token sequence of its last greedy decode and the state after each
of those tokens, and the start state once. While a decode emits the same tokens as the last
one, it takes the states from there; at the first different token it computes them as before.

## Exactness
The encoder frames of the final differ from the partial's (the features are normalized over
the whole utterance), and the joint is recomputed for every frame. Only the prediction states
are taken over, and those are a function of the token prefix alone, computed by the same
kernels with the same thread count (a `gemm_i8` output column is summed by one thread, whatever
the split), so they are the same bits. Checked: the 105 files of 0005, each with a partial 300
ms before the end and then the final (which takes the states from that partial), and an
offline transcribe after it (all states from the cache): the transcripts are byte-identical to
the build before.

## Measurement
As in 0005 (30 benchmark finals, fastest of 5 summed, three rounds alternating), but with a
partial of all but the last 300 ms before each release, as the pipeline's last partial:

| build | sum of fastest (3 rounds) | per question |
|---|---|---|
| 0008 | 3938, 3876, 3895 ms | 130.1 ms |
| states from the last decode | 3630, 3652, 3646 ms | 121.4 ms |

About 8.7 ms per final when the last partial has the same tokens. Without a partial (or with
different tokens) only the start state is saved (one LSTM step, not measured alone). Memory: 12.8 KB per token of
the last decode.
