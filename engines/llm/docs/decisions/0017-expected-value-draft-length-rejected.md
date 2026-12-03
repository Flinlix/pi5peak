# 0017. The draft length by expected tokens per ms rejected: faster in the replay, not in the pipeline

Date: 2026-11-27. Status: rejected (measured).

The chain of decision 0003 drafts while the drafter's confidence (its softmax over its 4096
candidates) is at least 0.5, at most 3 drafts. The owner's GPU stack chooses each step's draft
length by the expected tokens per ms instead: the expected tokens of a forward,
1 + sum_j prod_{i<=j} a(i, c_i), with a(i, c) the measured chance that the i-th draft is accepted
given its confidence c and the drafts before it accepted, over the forward's time (its verify of
k + 1 rows plus its drafter steps). Here a draft is kept after its drafter step if it raises
that ratio, else drafting stops.

## The replay

`research/experiments/tree_probe.cpp` now also writes a chain log (its 6th argument): at every token of the
conversation the drafter's chain of 7 with its confidences, and how deep it follows the reply.
Every chain policy verifies a prefix of that chain, so `research/experiments/draft_policy.py` replays
any of them with the probe's verify times (3 threads, the conversation's end: 102.7, 111.8,
116.9, 135.8, 154.5 ms for 1 to 5 rows; a drafter step 2.1 ms). It reproduces the probe's own
number for the chain in use (16.06 s for the 15 German first sentences, decision 0014).

The probe ran the 15 benchmark questions of each of the five languages (`pipeline/bench`, the
prompt of each language). The acceptance table was fitted on four languages and scored on the
fifth, so that no language is scored with its own table (`results/2026-11-27-draft-length/`: the chain
logs, the probe's outputs, `replay_leave_one_language_out.txt`):

| scored on | first sentences | whole replies |
|---|---|---|
| German | +1.0 % | -0.2 % |
| English | -4.4 % | -3.8 % |
| French | -4.4 % | -2.2 % |
| Spanish | -5.0 % | -4.2 % |
| Portuguese | -5.4 % | -1.5 % |

(at most 4 drafts; 3, 5 and 7 within 0.5 %). The table fitted on all five (3700 drafts) went
into the engine (`spec_ev`, at most 4 drafts; `g4 bench --spec-ev`, pipeline bench `--draft-ev`).

## Exact

The engine alone gives the same conversation with every draft length: `g4 bench` on the French
conversation, plain decoding against the confidence stop, the expected-value rule, and chains of
4 and of 7 without a stop (`G4_DUMP_CACHE`; `results/2026-11-27-draft-length/g4_fr/`): the five caches are
identical.

## The pipeline

`pi5peak bench` on the 15 spoken questions of each language, alternating, one run at a time
(`pipeline/results/2026-11-27-draftev/`; the default voice in every language, the same in both settings):

| | median time to first audio | mean | first sentence, median | underruns |
|---|---|---|---|---|
| German, confidence stop (`base_de_r1`, `_r2`) | 451, 421 ms | 535, 556 ms | 1361, 1275 ms | 1, 3 |
| German, expected value (`ev_de_r1`, `_r2`) | 515, 515 ms | 585, 569 ms | 1186, 1155 ms | 6, 5 |
| English | 475 -> 465 ms | 480 -> 473 ms | 1929 -> 1860 ms | 2 -> 0 |
| French | 619 -> 602 ms | 562 -> 566 ms | 1316 -> 1212 ms | 0 -> 4 |
| Spanish | 486 -> 620 ms | 523 -> 588 ms | 899 -> 1006 ms | 0 -> 0 |
| Portuguese | 557 -> 460 ms | 545 -> 508 ms | 1136 -> 1099 ms | 0 -> 6 |

The first sentences are complete sooner in four languages, but the first audio is later in
German and Spanish and the playback ran dry 21 times against 6. The rule drafts more (more rows
per forward), and in the pipeline a forward of 4 or 5 rows costs more than on the idle Pi the
table's times come from: the TTS shares the DRAM (pipeline decision 0014), and while the button
is held the speech recognizer does. The first words, which the speech starts on (four words,
pipeline decision 0014), then come later: German turn 1 had 5 tokens speculated at the release
instead of 7, and its first audio came at 515 instead of 204 ms.

One French reply differed between the two settings (turn 12, same transcript). That is the
normalized match of decision 0010, not the draft length: the speculation that served the reply
was decoded on a partial transcript without the final's question mark, and which partial a
speculation runs on depends on the timing.

Consequence: the confidence stop of 0003 stays; `spec_ev` and its switches are removed again.
The chain log and the replay stay for the next drafter or cost change. A rule whose costs are the
forwards' times in the pipeline would be the next thing to try, measured the same way.
