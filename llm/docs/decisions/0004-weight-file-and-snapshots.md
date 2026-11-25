# 0004. Our own weight file (.g4w) and system-prompt KV snapshots for fast startup

Date: 2026-11-24

## Decision

- `g4 convert <model.gguf> <assistant.safetensors> <out.g4w>` writes every tensor in the layout the kernels read:
  - Q4 matrices repacked 4x interleaved
  - the 2-bit and 4-bit LM screens
  - the Q8 PLE projection
  - the drafter in Q8
  - the tokenizer's tokens, types and merges

  Loading is one mmap with no conversion. A background thread touches the hot pages (`MADV_WILLNEED` and a read per 4 KiB) so the first reply does not page-fault. The per-layer token table (1.26 GB) is left alone, since only a few of its rows are read per token.
- `Session::begin` stores the KV of the system turn plus the opening of the first user turn in `~/.cache/g4/sys-<hash>.kv`. The hash covers the tokens and the weight file's size and mtime. The next start with the same prompt copies it into the cache instead of decoding.
  - A snapshot takes about 18 KB per token (about 75 MB near the full context), and every new prompt writes one, so the directory is kept at 128 MB: after a save the least recently used snapshots (by mtime, which a load refreshes) are deleted, never the one just written.

## Measurements

| | load | system prompt | total |
|---|---|---|---|
| GGUF + safetensors, converting at load | 1250 ms + 544 ms (drafter) | 304 ms decoded | about 2.1 s |
| .g4w + snapshot | 291 ms | 1 ms | 292 ms |

- The .g4w is 3.1 GB. Conversion takes about 75 s, mostly SD-card writes.
- A cold page cache (first start after boot, or right after converting) is bound by the SD card: the system prompt took 3.2 s while its pages were read in. The fix is to keep the server resident; see the OS-tuning notes.
