# Decision log

One record per decision: the idea, the measurement behind it, and what was kept or rejected.

| # | Decision |
|---|---|
| 0001 | [Frozen-cache chunked streaming: rejected for the final transcript](0001-streaming-frozen-cache.md) |
| 0002 | [int8 encoder allowed, measured against the onnx-asr int8 export](0002-int8-allowed.md) |
| 0003 | [Exact re-encode at release, made fast (int8 path)](0003-int8-encoder-speed.md) |
| 0004 | [The end-of-speech transcript is not used as the final](0004-end-of-speech-final.md) |
| 0005 | [The encoder's work buffers are allocated once](0005-encoder-work-buffers.md) |
| 0006 | [The int8 GEMM's last token group computes only its real tokens](0006-exact-tail-tile.md) |
| 0007 | [The attention core multiplies its operands in place](0007-attention-core-in-place.md) |
| 0008 | [Subsampling with the first stage in per-thread row rings](0008-subsampling-row-rings.md) |
| 0009 | [The decoder takes the prediction states of the last decode](0009-prediction-state-cache.md) |
| 0010 | [Layer norm, residual and activations fused with the int8 quantization](0010-fused-layer-passes.md) |
| 0011 | [The joint also computes the rows of the predicted next state](0011-joint-rows-for-predicted-state.md) |
| 0012 | [The complete log-mel frames are computed in push()](0012-mel-in-push.md) |
| 0013 | [Software prefetch of the next weight panel in gemm_i8: rejected](0013-gemm-prefetch-rejected.md) |
| 0014 | [The int8 GEMM's threads go through the weight panels together](0014-gemm-threads-share-panels.md) |
| 0015 | [The feed-forward SiLU is applied in the int8 GEMM's output](0015-silu-in-gemm-output.md) |
| 0016 | [Variants of the int8 GEMM's work split and prefetch: rejected](0016-gemm-schedule-variants-rejected.md) |
| 0017 | [The int8 tile's inner loop is unrolled four times](0017-tile-loop-unrolled.md) |
| 0018 | [The subsampling's small GEMMs split by token rows: rejected](0018-subsampling-gemm-row-split-rejected.md) |
