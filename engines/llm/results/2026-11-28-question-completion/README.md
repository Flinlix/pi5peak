# Predicting the end of the question (decision 0022)

Offline probe: when a partial transcript is not the final one, Gemma completes the partial and
the speculation answers the predicted question. Greedy and exact; only a predicted text equal to
the final could ever be served.

## Files

- `prefix_de.tsv`, `prefix_fr.tsv`: `stt/build/pk transcribe` of the bench questions
  (`pipeline/bench/audio`, `audio_fr`) cut at every 80 ms block from block 5 (`qNN_kKK.wav`: the
  first KK blocks of 1280 samples, as the pipeline bench feeds them) and of the whole files (the
  finals). Columns: file, encode ms (4 threads), text. These are the partials the pipeline can
  make: a partial is an exact encode of the audio so far (stt decision 0001).
- `plan_a_*.tsv`, `plan_b_*.tsv`: the probe's plans (`tools/research/question_plan.py`).
- `probe_a_*.tsv`, `probe_b_*.tsv`: `tools/research/question_probe.cpp` on them (stage a: the
  completions and the replies to every partial text; stage b: the replies to the predicted texts).
- `analysis_de.txt`, `analysis_fr.txt`: `tools/research/question_completion.py` (part 1: every
  partial text; part 2: the timeline replay against the bench runs).
- `last_partial_de.txt`, `last_partial_fr.txt`: `tools/research/last_partial.py`, the last
  partial before the release per turn, its completions and their stale drafts.
- `closing_mark.txt`: `last_partial.py --stt` on all five languages (the transcripts only): how
  often the last partial lacks a closing mark and is the final with "?" appended. The English,
  Spanish and Portuguese prefixes start at block 14 (only the last partial is read).
- `system_de.txt`: the pipeline bench's default prompt (`pipeline/src/main.cpp`).

## Reproduce

```
make -C stt build/pk && make -C llm build/libg4.a
g++ -O3 -mcpu=cortex-a76 -std=c++17 -pthread -Wall -Wextra -Wno-unused-parameter -Werror \
    llm/tools/research/question_probe.cpp llm/build/libg4.a -o llm/build/question_probe
# prefixes: qNN_kKK.wav = the first KK*1280 samples of qNN.wav, KK = 5 .. while shorter than the file
stt/build/pk transcribe prefixes/de/*.wav pipeline/bench/audio/q*.wav > prefix_de.tsv
python3 llm/tools/research/question_plan.py prefix_de.tsv a > plan_a_de.tsv
llm/build/question_probe llm/models/gemma4-e2b.g4w system_de.txt plan_a_de.tsv > probe_a_de.tsv
python3 llm/tools/research/question_plan.py prefix_de.tsv b probe_a_de.tsv > plan_b_de.tsv
llm/build/question_probe llm/models/gemma4-e2b.g4w system_de.txt plan_b_de.tsv > probe_b_de.tsv
python3 llm/tools/research/question_completion.py prefix_de.tsv probe_a_de.tsv,probe_b_de.tsv \
    pipeline/results/final3/de_r1.tsv,pipeline/results/final3/de_r2.tsv,pipeline/results/ablation/fix_base_r1.tsv,pipeline/results/ablation/fix_base_r2.tsv
```

`system_de.txt` is the pipeline bench's default prompt (`pipeline/src/main.cpp`); French uses
`pipeline/bench/system_fr.txt` and the runs `final3/fr.tsv`, `ablation/fr_nonorm_r1.tsv`, `_r2`.
Each probe run takes about 11 minutes on 4 threads.

Check: the probe's 15 replies to the finals are byte-identical to the bench's replies
(`final3/de_r1.tsv`, `final3/fr.tsv`) in both languages, and its finals are the bench's
transcripts, so the probe answers in the pipeline's own context.
