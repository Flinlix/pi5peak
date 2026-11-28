# Decision log

One record per decision: the idea, the measurement behind it, and what was kept or rejected.

| # | Decision |
|---|---|
| 0001 | [The text is prepared exactly as the reference runtime does; the f32 engine is checked against it](0001-exact-text-and-reference-precision.md) |
| 0002 | [A quantized flow model, cached weights and voices](0002-quantized-flow-model-and-speed.md) |
| 0003 | [The text is normalized exactly as the reference does in all five languages](0003-normalization-for-five-languages.md) |
| 0004 | [The English, French, Spanish and Portuguese checkpoints run unchanged](0004-checkpoints-for-four-more-languages.md) |
| 0005 | [Incremental text: an utterance starts on the first words and is extended](0005-incremental-text.md) |
| 0006 | [English speaks with Phonon 31M](0006-phonon-31m-for-english.md) |
| 0007 | [An utterance's memory is allocated once](0007-utterance-memory-allocated-once.md) |
| 0008 | [The text prefill and the first frame's step in one pass](0008-text-and-first-step-in-one-pass.md) |
| 0009 | [The flow LM's Q8 activations rounded with vector instructions](0009-q8-activations-rounded-by-vector.md) |
| 0010 | [The RoPE angles made once per position](0010-rope-angles-once-per-position.md) |
| 0011 | [Attention head by head](0011-attention-head-by-head.md) |
| 0012 | [Mimi's elementwise work on all the threads](0012-mimi-elementwise-on-the-threads.md) |
| 0013 | [Prefetching the next weight panel in the f32 GEMM: rejected](0013-rejected-sgemm-next-panel-prefetch.md) |
| 0014 | [Mimi's 16-row layers with bf16 weights: an option, off, for the owner](0014-mimi-bf16-option.md) |
| 0015 | [The silent lead-in frames made from fewer words: measured, for the owner](0015-lead-in-frames-on-fewer-words.md) |
| 0016 | [The Q8_0 block scales stored as f16: rejected](0016-q8-scales-in-f16.md) |
| 0017 | [The f32 GEMM: a long K in parts of 512, with 6-row tiles there](0017-sgemm-long-k-in-parts.md) |
| 0018 | [The softmax's exp by vector instructions, bit for bit as std::exp: rejected](0018-softmax-exp-by-vector.md) |
