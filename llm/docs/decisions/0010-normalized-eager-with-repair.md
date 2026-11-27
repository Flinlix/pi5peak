# 0010. Eager speculation also serves a final transcript that differs in punctuation or case; the cache is repaired after the reply

Date: 2026-11-24. Superseded: removed on 2026-11-27 (decision 0020).

## Context

Many STT systems write partial transcripts without punctuation or capitals and add them only in the final transcript. An exact match then never happens, and eager speculation (0006) never pays off.

## Decision

- `reply(final)` reuses the speculative reply when the two texts are equal after normalization: ASCII lowercase, ASCII punctuation dropped, whitespace collapsed. The default is on; `--exact-eager` turns it off. (Superseded on the punctuation by the second review in 0007: only sentence punctuation `. , ! ? ; : " '` is dropped, and not inside numbers.)
- That reply was conditioned on the partial's text. After it ends, the work ahead *repairs* the cache:
  - it cuts back to the start of the user text;
  - it decodes the final transcript, the generation prompt, the reply's own tokens and the opening of the next user turn.

  This runs while TTS speaks: about 0.1-0.4 s of first-15-layer decoding per turn, off the critical path. Afterwards the cache is again exactly the template's render, with the final transcript.
- `truncate_last_reply` (barge-in) works before, during and after that repair. Before it runs, it rewrites the pending work. After it ran, or after part of it ran, it cuts the cache to the kept reply tokens. The general rule: tokens of the work ahead that come before the reply stay ahead, and the reply's tokens are kept only up to the cut.
- `tests/session_test.cpp` checks that after each scenario the cache is exactly the render of the conversation as heard:
  - plain reply
  - truncation after the decode-ahead
  - eager repair with truncation before the repair
  - eager exact match truncated to nothing
  - cancel during prefill followed by an interrupt
  - a repair flushed by the next question

## Measurement (bench `--live 300 --eager`; `--stt-norm` gives lowercase partials without punctuation, finals as written)

| | median TTFT | median TTFS | mean TTFS |
|---|---|---|---|
| partials == finals | 0 ms | 127 ms | 124 ms |
| normalized partials, normalized match (default) | 0 ms | 124 ms | 123 ms |
| normalized partials, exact match only | 151 ms | 747 ms | 726 ms |
