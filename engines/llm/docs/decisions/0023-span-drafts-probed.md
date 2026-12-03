# 0023. Span drafts (prompt lookup) next to the MTP chain: probed offline, not built

Date: 2026-11-28. Status: draft for the owner (measured offline; nothing in the engine changed).

A span draft copies the tokens that followed an earlier occurrence of the text's last tokens:
from the question and the conversation (prompt lookup), or from a reply speculated on another
text (a stale reply, after the point where it left the real reply). It is verified like the
drafter's chain, so the reply is the same with or without it (exact). The question was how many
tokens such spans add per verify beyond the chain of decision 0003 (drafts while the drafter's
confidence is at least 0.5, at most 3), in a turn's first decode steps, and what that saves.

## The replay

`research/experiments/question_probe.cpp` (decision 0022) decodes the bench conversations as the
pipeline does (its 15 German and 15 French replies are byte-identical to `pipeline/results/2026-11-27-final3/`)
and logs at every reply token the drafter's chain of 7 and its confidences, the conversation
before the question, and the first 8 reply tokens to every partial transcript of the turn.
`research/experiments/span_drafts.py` replays from where each bench turn started decoding (after the
tokens ready at the release, or after the stale drafts accepted and their bonus token;
`final3/de_r1.tsv`, `fr.tsv`), 10 forwards, with the verify costs of decision 0017. The measure is
the time until the reply's first 8 tokens are known (the first audio waits for about 4 words);
0 where the release had them. Policies: the span and the chain as two branches of one verify
(`tree`, needs a tree mask), the span instead of the chain when the chain has no draft or the
match is at least 3 tokens (`replace`, a chain like today's), and the better of the two at the
chain's cost (`oracle`, the ceiling). Spans of at most 3 tokens (spans of 5 were never better).

30 turns (`results/2026-11-28-span-drafts/replay.txt`; the chain alone: 1.688 tokens a forward, 304 ms a
turn to the 8th reply token):

| span source | policy, shortest match | tokens a forward | to the 8th token, per turn |
|---|---|---|---|
| the question and the conversation | tree, 2 | 1.702 | +8 ms |
| the same | replace, 2 | 1.679 | +10 ms |
| the same | oracle, 1 | 1.745 | -10 ms |
| the last partial's stale reply, as long as the bench's stale drafts | replace, 1 | 1.699 | -11 ms |
| the stale replies of the partials at the 500 ms marks (5 tokens each) and the last | tree, 2 | 1.721 | -19 ms |
| the same | replace, 1 | 1.717 | -16 ms |
| the same | oracle, 1 | 1.724 | -25 ms |
| every partial text's reply, 8 tokens each (more than a turn has) | oracle, 1 | 1.820 | -78 ms |

- **Copies from the question and the conversation gain nothing.** Where a reply repeats the
  question ("Die Hauptstadt von Australien ist ..."), the drafter already drafts those words with
  high confidence. The spans add rows to forwards whose chain would have been accepted anyway.
- **Copies from stale replies help in 4 of 30 turns**, by 90 to 170 ms each (German turn 12,
  French turns 2, 4 and 6), and cost about 20 ms in one (German turn 4). A stale reply often says the same as the
  real one a few tokens later ("Der Mond ist ..." against "Der Mond, ..."); the stale drafts of
  decision 0019 stop at the first token that differs, a span picks the rest up. Replayed from the
  reply's first token without stale drafts (`replay_from_start.txt`, 8 stale tokens each), the
  same spans recover about 90 to 140 ms a turn: that is what decision 0019 already gets in the
  prefill pass, so the replay finds the known gain again.
- The last row shows why the ceiling is low: a turn's stale replies are short (the speculation
  of a partial gets about 3 to 7 tokens before the next partial or the release), and with 8 tokens
  of every partial text's reply the ceiling would be 78 ms.

## Estimate for the time to first audio

About 10 to 20 ms on the mean (the 8th reply token comes 11 to 19 ms sooner per turn; the first
audio cannot gain more than that), all of it in 1 turn of 8. The bench's run-to-run spread is
about 30 to 50 ms on the mean (pipeline decision 0008), so a pipeline A/B would need many runs to
see it.

## Cost

- Code: keep the tokens of every speculation of the turn (today only the last one, `stale_`),
  look up the last 1 to 2 tokens in them at each decode step, and verify the following 3 instead
  of the chain when the chain has no draft above 0.5 (the `replace` form: no tree mask, the
  verify stays a chain). Small, in `Session::gen_step`.
- Compute: none extra on the mean (a span replaces the chain; the rows are those of a chain).
- Risk: none for the output (every draft is verified, the reply is the same). A wrong span costs
  what a wrong chain costs.

## Recommendation

Not worth building alone: the expected gain is about 1 to 3 % of the mean time to first audio and
inside the bench's noise. If the engine's drafting is reworked for another reason, the `replace`
form with the turn's stale replies is cheap to add then.
