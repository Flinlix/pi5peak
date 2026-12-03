# 0019. Stale drafts are verified in the question's own prefill pass

Date: 2026-11-27. Status: accepted (measured; the owner's decision to build it).

A speculative reply to another text is verified as drafts for the new one (decision 0011). It
went through a forward pass of its own: the question's new tokens were prefilled but for the
last, then that last token and up to 7 stale tokens were verified in a second pass. Every forward
reads the 1.2 GB of weights, so a stale reply that the target rejected at once cost a whole pass
(about 100 ms) and its rows. Measured in the pipeline (`pipeline/results/2026-11-27-ablation/`, the 15
German questions): in the turns where it was accepted (3 to 7 of its tokens) it saved about
350 ms; in the 6 to 7 turns where none was accepted it cost 100 to 250 ms; on the mean the two
cancelled (530 ms with it, 535 without, two runs each).

Now the question's last prefill chunk (at most `max_batch` minus the drafts) and the drafts go
through one pass, with logits for the question's last token and each draft; the earlier chunks are
prefilled as before. The rows are those of the same tokens at the same positions, and a batch
computes bitwise what single tokens compute, so the result is the same: `g4 bench
bench/conversation.txt --live 300 --eager --stt-late` (stale drafts on every turn whose last word
comes only with the final) leaves the same cache with stale drafts, without them (`--no-stale`)
and without drafting (`--no-mtp`); `tests/session_test.cpp` passes.

The pipeline, the same questions, alternating, one run at a time, all without the end-of-speech
transcript (pipeline decision 0019):

| | median time to first audio | mean | stale tokens accepted |
|---|---|---|---|
| stale drafts in a pass of their own (`noeos_r1`, `_r2`) | 421, 418 ms | 502, 490 ms | 28/65, 32/61 |
| **in the prefill pass** (`fix_base_r1`, `_r2`) | **381, 402 ms** | **478, 474 ms** | 33/65, 37/67 |
| no stale drafts (`fix_nostale_r1`, `_r2`) | 612, 673 ms | 600, 615 ms | |

The replies are the same in all six runs. The only underruns are turn 3's long number (pipeline
decision 0014).
