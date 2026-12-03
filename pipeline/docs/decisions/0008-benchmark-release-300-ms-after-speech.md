# 0008: The benchmark releases 300 ms after the end of speech, as stated; the times are re-measured

Date: 2026-11-25. Status: accepted (supersedes the numbers of decisions 0001 to 0007).

The benchmark's questions (`bench/audio`) were rendered by the speech synthesizer, which ends
each sentence with about 0.5 s of near-silence (RMS about 2 of 32768), and 300 ms of digital
silence were added after that. The speech recognizer's energy detector (20 ms frames above
-60 dBFS) therefore saw the speech end 780 to 880 ms before the release, not the 300 ms the
benchmark states: the end-of-speech transcript and the speculation had about half a second
more than a user who lets go 300 ms after speaking gives them. Found by the pre-publication
review.

`tools/render_questions.py` now trims the synthesizer's silence (the first to the last 20 ms
frame above -60 dBFS) before it adds the 300 ms on either side; the committed files were
trimmed the same way and the script reproduces them byte for byte. Every file now ends exactly
300 ms after its last frame above the threshold. One recorded transcript changed with it
("Erzähl mir einen kurzen Witz!" became "... Witz.", as in the script;
`tests/data/stt_bench.tsv`).

Re-measured with the trimmed questions (`bench --tools bench/audio/q*.wav`, 15 questions, one
conversation, null sink, performance governor):

| | median time to first audio |
|---|---|
| the stages one after another, onnx-asr int8, llama.cpp Q4_K_M, xn-ptts (`results/2026-11-24-baseline-v0/baseline_v0.tsv`) | 2880 ms |
| no LLM prefill or speculation while the button is held (STT partials still run; `results/2026-11-25-bench-v7/bench_v7_nospec.tsv`) | 1303 ms |
| pi5peak, four runs (`results/2026-11-25-bench-v7/bench_v7.tsv`, `_run2`, `_run3`, `_run4`) | 1295, 1133, 1135, 1138 ms; **1151 ms** over all 60 turns |
| a turn whose first sentence was pre-rendered while the button was held (8 of the 60) | 236 to 447 ms |
| the tool turns, with the prompt under which the model calls tools (`results/2026-11-25-bench-v7/bench_v7_tools.tsv`) | 872 and 934 ms (run median 1149 ms) |

Over the 60 turns the time to first audio ranges from 236 to 1680 ms (10 % below 421 ms, 10 %
above 1613 ms). With 300 ms between the end of speech and the release, the end-of-speech
transcript (after 200 ms of silence) leaves the language model about 100 ms to draft before the
release: a draft was ready in 7 to 10 of 15 turns, against 15 of 15 with the old audio, and a
turn without one waits for the first sentence to be generated after the release (about 0.9 s
for this conversation's answers).

The code changes of the same review did not change the speed: the build before them, on the same
trimmed questions in alternation with the new one, gave 1259 and 1107 ms
(`results/2026-11-25-bench-v7/bench_v7_prefix_run1.tsv`, `_run2`), the new build 1135 and 1138 ms. The new build on
the old, untrimmed questions gave 927 ms with 15 of 15 drafts ready (the old record: 773 ms).

Consequences: the README, the documentation and the package description give these numbers.
The older records keep theirs (they compare variants under the same old condition, so their
conclusions stand); each says that it was measured before this correction. The 200-turn
memory measurement (decision 0005) does not depend on the timing.
