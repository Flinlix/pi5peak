# Results: pipeline

Each folder is named by the day its first file was written (`YYYY-MM-DD-topic`) and holds
the measurements as they were written then. The records that name a folder say what it measured.

| folder | named by |
|---|---|
| [2026-11-24-baseline-v0](2026-11-24-baseline-v0/) | [pipeline 0008](../docs/decisions/0008-benchmark-release-300-ms-after-speech.md), [pipeline](../README.md) |
| [2026-11-24-bench-v1](2026-11-24-bench-v1/) | [pipeline 0001](../docs/decisions/0001-turn-architecture.md) |
| [2026-11-24-bench-v2](2026-11-24-bench-v2/) | [pipeline 0001](../docs/decisions/0001-turn-architecture.md) |
| [2026-11-24-bench-v3](2026-11-24-bench-v3/) | [pipeline 0002](../docs/decisions/0002-tts-first-chunk-boost.md) |
| [2026-11-24-bench-v4](2026-11-24-bench-v4/) | [pipeline 0002](../docs/decisions/0002-tts-first-chunk-boost.md), [pipeline 0004](../docs/decisions/0004-first-clause-start-rejected.md) |
| [2026-11-24-bench-v5](2026-11-24-bench-v5/) | [pipeline 0003](../docs/decisions/0003-benchmark-prompts.md) |
| [2026-11-24-long-run](2026-11-24-long-run/) | [pipeline 0005](../docs/decisions/0005-long-conversation-memory.md), [pipeline 0006](../docs/decisions/0006-cut-mark.md), [pipeline 0041](../docs/decisions/0041-failures-random-sequences-and-a-long-run.md) |
| [2026-11-25-bench-v6](2026-11-25-bench-v6/) | [pipeline 0007](../docs/decisions/0007-four-gigabyte-pi.md) |
| [2026-11-25-bench-v7](2026-11-25-bench-v7/) | [pipeline 0008](../docs/decisions/0008-benchmark-release-300-ms-after-speech.md) |
| [2026-11-25-bench-v8](2026-11-25-bench-v8/) | [pipeline 0009](../docs/decisions/0009-five-languages.md), [pipeline 0014](../docs/decisions/0014-incremental-sentences.md) |
| [2026-11-25-bench-v9](2026-11-25-bench-v9/) | [pipeline 0010](../docs/decisions/0010-utterance-limit.md), [pipeline 0014](../docs/decisions/0014-incremental-sentences.md) |
| [2026-11-25-mem3600-conversions](2026-11-25-mem3600-conversions/) | [pipeline 0007](../docs/decisions/0007-four-gigabyte-pi.md) |
| [2026-11-26-baseline-v1](2026-11-26-baseline-v1/) | [llm 0015](../../engines/llm/docs/decisions/0015-cheaper-verify-rows.md), [pipeline 0011](../docs/decisions/0011-fair-baseline.md), [pipeline 0012](../docs/decisions/0012-end-of-speech-and-partials-unchanged.md), [pipeline](../README.md) |
| [2026-11-26-incremental](2026-11-26-incremental/) | [pipeline 0007](../docs/decisions/0007-four-gigabyte-pi.md), [pipeline 0014](../docs/decisions/0014-incremental-sentences.md), [pipeline 0015](../docs/decisions/0015-leading-silence-trim.md), [pipeline](../README.md) |
| [2026-11-26-speedup](2026-11-26-speedup/) | [pipeline 0012](../docs/decisions/0012-end-of-speech-and-partials-unchanged.md) |
| [2026-11-26-vadfix](2026-11-26-vadfix/) | [llm 0015](../../engines/llm/docs/decisions/0015-cheaper-verify-rows.md), [pipeline 0013](../docs/decisions/0013-vad-during-speculation.md) |
| [2026-11-26-vadfix2](2026-11-26-vadfix2/) | [llm 0015](../../engines/llm/docs/decisions/0015-cheaper-verify-rows.md), [pipeline 0013](../docs/decisions/0013-vad-during-speculation.md) |
| [2026-11-27-ablation](2026-11-27-ablation/) | [llm 0019](../../engines/llm/docs/decisions/0019-stale-drafts-in-the-prefill-pass.md), [llm 0020](../../engines/llm/docs/decisions/0020-normalized-match-removed.md), [pipeline 0019](../docs/decisions/0019-end-of-speech-transcript-removed.md) |
| [2026-11-27-draftev](2026-11-27-draftev/) | [llm 0017](../../engines/llm/docs/decisions/0017-expected-value-draft-length-rejected.md) |
| [2026-11-27-final2](2026-11-27-final2/) | [performance guide](../../docs/guide/performance.md), [pipeline 0015](../docs/decisions/0015-leading-silence-trim.md), [pipeline 0016](../docs/decisions/0016-prerender-removed.md) |
| [2026-11-27-final3](2026-11-27-final3/) | [llm 0022](../../engines/llm/docs/decisions/0022-question-completion-probed.md), [llm 0023](../../engines/llm/docs/decisions/0023-span-drafts-probed.md), [llm 0026](../../engines/llm/docs/decisions/0026-stale-rows-screened-after-row-0.md), [pipeline 0019](../docs/decisions/0019-end-of-speech-transcript-removed.md) |
| [2026-11-27-mlock4g](2026-11-27-mlock4g/) | [pipeline 0017](../docs/decisions/0017-startup-readahead-and-4gb-mlock.md) |
| [2026-11-27-phonon31m](2026-11-27-phonon31m/) | [tts 0006](../../engines/tts/docs/decisions/0006-phonon-31m-for-english.md) |
| [2026-11-27-prerender](2026-11-27-prerender/) | [pipeline 0014](../docs/decisions/0014-incremental-sentences.md), [pipeline 0015](../docs/decisions/0015-leading-silence-trim.md), [pipeline 0016](../docs/decisions/0016-prerender-removed.md) |
| [2026-11-27-startup](2026-11-27-startup/) | [pipeline 0017](../docs/decisions/0017-startup-readahead-and-4gb-mlock.md) |
| [2026-11-27-survey](2026-11-27-survey/) | [pipeline 0018](../docs/decisions/0018-gpu-stack-cross-check.md), [tts 0006](../../engines/tts/docs/decisions/0006-phonon-31m-for-english.md) |
| [2026-11-28-abort](2026-11-28-abort/) | [llm 0024](../../engines/llm/docs/decisions/0024-a-forward-stops-at-a-layer-end.md), [pipeline 0020](../docs/decisions/0020-bench-capture-blocks-and-release-timing.md) |
| [2026-11-28-final4](2026-11-28-final4/) | no record names it |
| [2026-11-28-handsfree](2026-11-28-handsfree/) | [pipeline 0031](../docs/decisions/0031-hands-free-mode.md) |
| [2026-11-28-load](2026-11-28-load/) | [pipeline 0033](../docs/decisions/0033-beside-another-program.md) |
| [2026-11-28-load2](2026-11-28-load2/) | no record names it |
| [2026-11-28-load3](2026-11-28-load3/) | [pipeline 0033](../docs/decisions/0033-beside-another-program.md) |
| [2026-11-28-load4](2026-11-28-load4/) | no record names it |
| [2026-11-28-misses](2026-11-28-misses/) | [pipeline 0032](../docs/decisions/0032-speculation-goes-on-after-an-unchanged-partial.md) |
| [2026-11-28-nonexact](2026-11-28-nonexact/) | [pipeline 0027](../docs/decisions/0027-lead-in-frames-measured.md), [pipeline 0028](../docs/decisions/0028-noise-seed-per-utterance-measured.md), [pipeline 0029](../docs/decisions/0029-mimi-bf16-in-the-pipeline-measured.md) |
| [2026-11-28-park](2026-11-28-park/) | [pipeline 0026](../docs/decisions/0026-pools-parked-at-handoffs.md) |
| [2026-11-28-resume](2026-11-28-resume/) | [pipeline 0032](../docs/decisions/0032-speculation-goes-on-after-an-unchanged-partial.md) |
| [2026-11-28-series](2026-11-28-series/) | [pipeline 0021](../docs/decisions/0021-release-abort-off.md), [pipeline 0022](../docs/decisions/0022-word-end-at-punctuation-off.md), [pipeline 0023](../docs/decisions/0023-guess-mark-off.md), [pipeline 0024](../docs/decisions/0024-partials-every-300-ms-with-a-gap.md), [pipeline 0025](../docs/decisions/0025-start-bytes-measured.md) |
| [2026-11-28-specstart](2026-11-28-specstart/) | [pipeline 0032](../docs/decisions/0032-speculation-goes-on-after-an-unchanged-partial.md) |
| [2026-11-28-startfine](2026-11-28-startfine/) | [pipeline 0030](../docs/decisions/0030-start-bytes-by-the-llm-rate.md) |
| [2026-11-28-startlead](2026-11-28-startlead/) | [pipeline 0030](../docs/decisions/0030-start-bytes-by-the-llm-rate.md) |
| [2026-11-29-final5](2026-11-29-final5/) | [performance guide](../../docs/guide/performance.md) |
| [2026-11-30-openword](2026-11-30-openword/) | [pipeline 0036](../docs/decisions/0036-start-before-the-last-word-is-complete.md) |
| [2026-12-01-default-prompt](2026-12-01-default-prompt/) | [pipeline 0039](../docs/decisions/0039-web-ui-prompt-longer-answers.md) |
| [2026-12-01-final6](2026-12-01-final6/) | [performance guide](../../docs/guide/performance.md), [pipeline](../README.md) |
| [2026-12-01-reopened](2026-12-01-reopened/) | [pipeline 0038](../docs/decisions/0038-faster-transcriber-and-early-stop-again.md) |
