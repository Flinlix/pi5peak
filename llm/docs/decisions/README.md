# Decision log

One record per decision: context, decision, the measurement behind it, alternatives rejected.

| # | Decision |
|---|---|
| 0001 | [Baseline: llama.cpp v0 numbers on this Pi](0001-baseline.md) |
| 0002 | [Own engine, specialized on Gemma 4 E2B](0002-own-engine.md) |
| 0003 | [MTP speculative decoding, exact](0003-mtp-speculative-decoding.md) |
| 0004 | [Own weight file and system-prompt KV snapshots](0004-weight-file-and-snapshots.md) |
| 0005 | [2-bit LM-head screen, exact rescoring](0005-two-bit-lm-screen.md) |
| 0006 | [Shared-head attention, hybrid threads, live pipeline (partials, eager)](0006-attention-threads-and-live-pipeline.md) |
| 0007 | [Socket server; fixes from an independent review](0007-server-and-review-fixes.md) |
| 0008 | [Experiments measured and dropped](0008-rejected-experiments.md) |
| 0009 | [Exact speculative sampling with one-hot MTP drafts](0009-speculative-sampling.md) |
| 0010 | [Normalized eager matching, cache repaired after the reply](0010-normalized-eager-with-repair.md) |
| 0011 | [Stale speculative replies verified as drafts; 64 drafter clusters](0011-stale-speculation-as-drafts.md) |
| 0012 | [Tool calling and injection (llama-cpp-conversation semantics, Gemma 4 format)](0012-tool-calling.md) |
| 0013 | [Yielded calls spend max_calls, as registry calls do](0013-yield-under-max-calls.md) |
| 0014 | [Tree drafting rejected: its extra verify rows cost more than they gain](0014-tree-drafting-rejected.md) |
| 0015 | [Cheaper verify rows: the screen's factors precomputed, the verify's weight rows interleaved](0015-cheaper-verify-rows.md) |
| 0016 | [A worker left out of the jobs sleeps and is not woken for them](0016-left-out-workers-sleep.md) |
| 0017 | [The draft length by expected tokens per ms rejected: faster in the replay, not in the pipeline](0017-expected-value-draft-length-rejected.md) |
| 0018 | [A provably exact LM-head screen rejected: its bound reaches every row](0018-provably-exact-screen-rejected.md) |
| 0019 | [Stale drafts are verified in the question's own prefill pass](0019-stale-drafts-in-the-prefill-pass.md) |
| 0020 | [The normalized match is removed: every reply is conditioned on the exact final text](0020-normalized-match-removed.md) |
| 0021 | [Each thread scans the screen rows it computed itself](0021-screen-scan-reads-its-own-rows.md) |
| 0022 | [Predicting the end of the question probed offline: Gemma rarely completes a partial into the final](0022-question-completion-probed.md) |
| 0023 | [Span drafts (prompt lookup) next to the MTP chain probed offline: about 10 to 20 ms](0023-span-drafts-probed.md) |
| 0024 | [A forward can stop at a layer's end, and a speculative step stopped there is redone exactly](0024-a-forward-stops-at-a-layer-end.md) |
| 0025 | [Attention: whole rows for every thread alike, the rest's chunks to the least loaded thread](0025-attention-units-balanced.md) |
| 0022 | [Attention: whole rows for every thread alike, the rest's chunks to the least loaded thread](0022-attention-units-balanced.md) |
| 0026 | [The stale drafts' rows are screened only after the question's row accepts the first](0026-stale-rows-screened-after-row-0.md) |
| 0023 | [The stale drafts' rows are screened only after the question's row accepts the first](0023-stale-rows-screened-after-row-0.md) |
| 0027 | [The PLE inputs of the last 512 tokens are kept](0027-ple-rows-kept-per-token.md) |
| 0024 | [The PLE inputs of the last 512 tokens are kept](0024-ple-rows-kept-per-token.md) |
| 0028 | [The screen's 2-bit fields are shifted down once per block for several rows](0028-screen-tile-fields-shifted-once.md) |
| 0025 | [The screen's 2-bit fields are shifted down once per block for several rows](0025-screen-tile-fields-shifted-once.md) |
| 0030 | [Measured and dropped (2026-11-28): head-split attention, prefaulting the drafter and the embedding, phase fusion, boundary prefetch](0030-measured-and-dropped-2026-11-28.md) |
| 0029 | [Q4 block scales in 12 bits: rejected, the verify rows got slower](0029-q4-scales-in-12-bits-rejected.md) |
| 0027 | [Measured and dropped (2026-11-28): head-split attention, prefaulting the drafter and the embedding, phase fusion, boundary prefetch](0027-measured-and-dropped-2026-11-28.md) |
