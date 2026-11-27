# 0016: The speculated first sentence is no longer pre-rendered

Date: 2026-11-27. Status: accepted (measured; the owner's decision to remove it).

While the button was held, TTS rendered the first 4 frames of the speculated reply's first
sentence (decision 0001), so that a reply whose first sentence was the speculated one played at
once. Since a sentence is spoken from its first words (decision 0014), a hit gains little: the
speech starts about 25 ms after the final transcript anyway. A miss costs: the TTS core renders
a sentence nobody hears while the speech recognizer and the speculation run, and a reply whose
first words came from the speculation waited for the TTS thread to finish its pre-render frame
(on one core, about 65 ms) before it started growing.

`bench bench/audio/q*.wav` with and without `--no-prerender`, the same build, alternating, one
run at a time (`results/prerender/`):

| | median time to first audio | mean | pre-render hits |
|---|---|---|---|
| without pre-rendering (`nopre_r1`, `_r2`) | 413, 402 ms | 487, 502 ms | |
| with it (`pre_r1`, `_r2`) | 441, 407 ms | 558, 516 ms | 1 of 15, 1 of 15 |

About 40 ms worse on the mean with it. The turns that lose most are those whose first words were
speculated but whose sentence grew after the release (turn 1: 441 and 433 ms with it, 229 and
245 ms without; turn 14: 320 and 273 against 185 and 181 ms).

The owner chose to remove it rather than to switch it off: the code, the `prerender` and
`prerender_frames` settings, the turn's `prerender_hit`, the bench's `--no-prerender` (its
pre-render column is now `start`: `inc4` or `eos`). A config that sets `prerender` is refused as
an unknown key, as every unknown key is.
