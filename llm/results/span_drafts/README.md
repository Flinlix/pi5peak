# Span drafts next to the MTP chain (decision 0023)

Offline replay: at each decode step, a span copied from an earlier occurrence of the text's last
tokens (prompt lookup) is verified next to, or instead of, the drafter's chain.

## Files

- `replay.txt`: `tools/research/span_drafts.py` on the probe logs of decision 0022
  (`../question_completion/probe_a_de.tsv`, `probe_a_fr.tsv`: every reply token's chain of 7 with
  its confidences, the conversation before each question, and the first 8 reply tokens to every
  partial transcript of the turn), starting where the bench's turns started decoding
  (`pipeline/results/final3/de_r1.tsv`, `fr.tsv`: after the tokens ready at the release, or after
  the stale drafts accepted and their bonus token).
- `replay_from_start.txt`: the same from the reply's first token (no stale drafts, no
  speculation), for comparison.

## Reproduce

```
R=llm/results/question_completion
python3 llm/tools/research/span_drafts.py $R/probe_a_de.tsv,$R/probe_a_fr.tsv \
    pipeline/results/final3/de_r1.tsv,pipeline/results/final3/fr.tsv $R/prefix_de.tsv,$R/prefix_fr.tsv > replay.txt
python3 llm/tools/research/span_drafts.py $R/probe_a_de.tsv,$R/probe_a_fr.tsv > replay_from_start.txt
```

The verify costs are those of decision 0017 (3 threads: 102.7, 111.8, 116.9, 135.8, 154.5 ms for
1 to 5 rows, a drafter step 2.1 ms).
