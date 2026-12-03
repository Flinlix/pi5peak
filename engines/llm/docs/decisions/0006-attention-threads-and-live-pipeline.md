# 0006. Attention shared across heads, hybrid decode threads, and the live-pipeline paths (partials, eager speculation)

Date: 2026-11-24

## Attention

- The 8 query heads share the single KV head (MQA). Each K and V row is loaded and converted from fp16 once, for all heads: scores are computed position by position for 8 heads, and the PV product works 8 dims at a time for 8 heads with `fmla` by lane.
- Positions are cut into chunks at fixed multiples of 256 (absolute positions). Every chunk gives (max, sum, unnormalized o), and one function merges the chunks in order. With few tokens (decode, verify) the chunks are spread over all threads; with many, each thread takes whole tokens. The result is bitwise the same however tokens are batched or threads assigned.
- Decode cost at position 100 / 1500 / 3000:

  | | 100 | 1500 | 3000 |
  |---|---|---|---|
  | before | 96 ms | 111 ms | 122 ms |
  | after | 92 ms | 97.5 ms | 101 ms |

## Threads

- The GEMV microbenchmark (`research/microbench/gemv_bw.cpp`, about 640 MB of Q4) gives 13.64 GB/s on 1 thread, 13.82 on 2 and 13.02 on 3, all with no software prefetch. A software prefetch 1 KiB ahead made one thread slower (11.9 GB/s), so there is no software prefetch.
- Decode runs on 3 threads. The memory-bound weight GEMVs use 2 of them (`gemv_threads`); attention and the 2-bit LM screen use all 3.

  | Threads, GEMV threads | Decode at position 100 |
  |---|---|
  | 2, 2 | 96.2 ms |
  | 3, 2 | 93.8 ms |
  | 4, 4 | 104.0 ms |
  | 4, 2 | 95.2 ms |

- Phase profile at position 600 (ms per token): gate/up 44.9, down 21.9, qkv 7.6, o-proj 5.6, LM head 12.5, attention 4.0. The weight GEMVs are at the DRAM roofline.

## Live pipeline

- `user_partial(text)` prefills the stable tokens of the STT's partial transcript (all but the last token, which may still merge). This uses only the first 15 layers, because only they write KV.
- `speculate(text, max, should_stop)` starts the reply to a partial transcript into a buffer and checks `should_stop` between steps. `reply(text)` with the same text delivers the buffer at once and goes on; any other text discards it. The cache keeps what was decoded, and the next action compares and cuts where the tokens differ, so a discarded speculation costs no rollback work.
- Bench (`--live 300`: one word per 330 ms as STT partials, then 300 ms until the final text). Times are from the final text:

  | Mode | TTFT median | TTFS mean | TTFS median |
  |---|---|---|---|
  | final text only | 180 ms | 799 ms | 892 ms |
  | partials prefilled | 120 ms | 722 ms | 776 ms |
  | partials + eager speculation | 0 ms | 165 ms | 127 ms |

  (`results/2026-11-24-v5/v5_plain.txt`, `results/2026-11-24-v5/v5_live.txt`, `results/2026-11-24-v5/v5_live_eager.txt`; the attention and
  thread changes alone: `results/2026-11-24-v4/v4_attn_threads.txt`, median time to first sentence 789 ms.)

- All three modes give byte-identical replies (md5 of all 14 replies), so speculation, partial prefill and batching are exact.
- Caveat: eager speculation pays off only when the STT's last partial equals its final text. An STT that rewrites the punctuation or casing in its final text will make it miss; then the reply starts from the final text, as without it.
