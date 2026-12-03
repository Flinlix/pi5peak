# 0024. A forward can stop at a layer's end, and a speculative step stopped there is redone exactly

Date: 2026-11-28. Status: removed (2026-11-28, the owner's decision; it served only pipeline decision 0021).

At the push-to-talk release the speech recognizer's final waits for the LLM forward in flight: a
speculative step (decode or verify, about 100 to 150 ms on 3 threads) cannot stop midway, since
`Model::forward` is one job over all layers and `Session::decode` checks its cancel only between
128-token chunks. Measured in the pipeline (`pipeline/results/2026-11-28-abort/a0_*`, the new
`final_start_ms` column): the final began a mean of 51 to 59 ms after the release, up to 272 ms.

`Model::forward` takes an optional `abort` flag now. Thread 0 reads it before the last barrier of
each layer and every thread after it, so all leave at the same layer; the call returns false.
The KV rows of the pass (from `pos0` on) are then partly written, as after rejected drafts: the
cache does not hold them, and they are rewritten before they are read. `Session::speculate` passes
the flag to its steps only (not to prefills: their tokens are needed by the final as well). A
stopped step leaves the cache and the drafter's input as before it; its token was emitted already,
so the next step (`next_emitted`) decodes it without emitting it again, from the same state, with
the same drafts: the result is bitwise that of the step not stopped.

`tests/session_test.cpp` checks it: a speculation whose steps a second thread stops at random
layers (3 resumptions), then the reply, against the reply without stops: the same text and the
same cache. In the pipeline the 8 runs with and without stops have the same transcripts and
replies.

## Removed

The pipeline measured no shorter time to first audio with it (pipeline decision 0021), and with
partials every 300 ms (pipeline decision 0024) little is in flight at the release. The `abort`
argument of `Model::forward` and `Session::speculate`, `Gen::next_emitted` and the test's
scenario 7 are removed; `forward` returns nothing again.
