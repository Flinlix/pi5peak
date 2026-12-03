# 0022. Predicting the end of the question probed offline: Gemma rarely completes a partial into the final

Date: 2026-11-28. Status: draft for the owner (measured offline; nothing in the engine or the
pipeline changed).

While the button is held, the pipeline speculates a reply on each partial transcript (every
500 ms of new audio). At the release the reply is served at once only if the final transcript is
the partial's text exactly (a hit); otherwise the speculated tokens are verified as stale drafts
(decisions 0011, 0019). The idea probed here: let Gemma complete a partial greedily until the end
of the user turn, and speculate on the predicted question instead. It can only turn a miss into a
hit when the prediction is the final exactly (decision 0020); a wrong prediction still gives stale
drafts.

## How it was measured

- **The partials.** A partial is an exact encode of the audio so far (stt decision 0001), so
  `engines/stt/build/pk transcribe` of the bench questions cut at every 80 ms block (as the bench feeds
  them) gives every partial the pipeline can make (`results/2026-11-28-question-completion/prefix_*.tsv`; its
  finals are the bench's transcripts).
- **The completions.** `research/experiments/question_probe.cpp` runs each bench conversation as the
  session keeps it and, before each reply, completes every distinct partial text of the turn
  (from block 7, the first partial) greedily, at most 12 tokens, in three forms: as written
  (`asis`), without its closing punctuation (`nopunct`), and without its last word, which is often
  still wrong (`dropword`). It also decodes the first 8 reply tokens to each partial and to each
  predicted question, and the drafter's chain at every completion token. Its 15 replies to the
  finals are byte-identical to the bench's (`pipeline/results/2026-11-27-final3/de_r1.tsv`, `fr.tsv`).
- **The timeline.** `research/experiments/question_completion.py` replays the pipeline's listening loop
  on the 80 ms blocks with measured costs (each partial's encode, the partial prefill, the
  speculation's first pass with its stale rows, decode steps of the drafted chain, the
  completion's forwards) and estimates the time to first audio from the bench runs' turns with the
  same tokens ready (hit) or stale drafts accepted (miss). The replay's own hit or miss matches
  the bench runs in 44 of 60 German and 36 of 45 French turn runs (a partial one block later
  changes a turn), so its gains are rough; it is run at two cost scales (0.8, 1.0).

## Part 1: does a completion equal the final?

| | German, 145 partial texts | French, 132 |
|---|---|---|
| as written: completed into the final / a partial that was the final completed into another text | 4 / 2 of 15 | 0 / 4 of 15 |
| without closing punctuation | 5 / 3 | 1 / 8 |
| without the last word | 23 / 5 | 1 / 7 |
| completion length, mean (median) | 3.9 (2) tokens | 4.8 (3) tokens |
| no end of the turn within 12 tokens | 40 of 319 | 60 of 286 |

- Gemma does not model the user's side well. It often goes on as the assistant ("Hallo?" -> " Wie
  kann ich dir helfen?", "Bonjour, qui es-tu au juste" -> " ? Je suis un assistant vocal ..."),
  and it writes French punctuation with a space ("ce soir ?") where the speech recognizer writes
  none ("ce soir?"), so a French completion almost never equals the final.
- Where it works, it is in German with the last word dropped: "Wie lange muss ich die Nudeln
  kaufen?" -> "Wie lange muss ich die Nudeln kochen?", "... Wetter und Kies?" -> "... Wetter und
  Klima?" (turns 2, 3, 9, 11, 12, 13). But the same form turns 5 of the 15 partials that already
  were the final into another text.
- Whether the turn ends right after the partial is no gate: Gemma ends the user turn at once
  after 10 of the 15 German partials that are the final, and after 105 of the 130 that are not
  (the speech recognizer writes a question mark on most partials).

**The last partial before the release** (blocks 7, 14, 21, ...; `last_partial_*.txt`): in German
it is already the final in 14 of 15 turns (12 of 15 with one block of lag each); in French in 8
(7). Completing it gives the final in 0 of the 1 (1 of 3) German and 0 of the 7 (0 of 8) French
others. Its predicted reply as stale drafts is never better than the partial's own: equal in
most turns, worse in up to 4.

So the misses of today are mostly not misses of the text: the text the final will have exists
a median of 640 ms (German) and 320 ms (French) before the release, but the partial that sees it
comes late in the 500 ms rhythm, and its speculation has too little time before the release.

## Part 2: the time to first audio (replay)

Gain on the mean against today (positive: sooner), at cost scale 0.8 and 1.0:

| rule | German | French | completion forwards per partial |
|---|---|---|---|
| complete as written | -96, -49 ms | -93, -82 ms | 1.5 |
| without closing punctuation | -144, -130 ms | -112, -143 ms | 3.6 to 4.1 |
| without the last word | -97, -96 ms | -167, -82 ms | 3.1 to 3.7 |
| without the last word, at most 4 tokens | -103, -55 ms | -140, -82 ms | 1.9 |
| partial and prediction side by side (two branches, about 20 % more per forward) | -99, -119 ms | -147, -102 ms | 3.1 to 3.5 |
| the best of the three forms when one is the final, for free (ceiling of Gemma's completions) | +76, +106 ms | 0, 0 ms | |
| a predictor that always knows the final, for free (ceiling of the idea) | +291, +382 ms | +411, +423 ms | |

Every rule that uses the completions loses. A completion takes about 1.5 to 4 forwards (150 to
470 ms) of the 500 ms between two partials: the speculation of the partial itself, which is
right in most turns, loses that time, and the wrong predictions lose today's hits (German turns
1, 5, 8, 10, 14). Even free, Gemma's correct completions would give about 80 to 110 ms in German
and nothing in French.

## A by-product: closing an unpunctuated partial with "?"

The French partials before the release often have no closing mark ("Qu'est-ce que je devrais
cuisiner ce soir") where the final has one ("... ce soir?"). Speculating on the partial with "?"
appended (no model call: the same first pass, one token longer) turns the last partial into the
final in 6 of the 7 French turns where it was not (5 of 8 with lag), and never changes a partial
that was the final (it has its mark). In the replay: French +83, +62 ms on the mean (turns 1, 3,
7, 12, 14 become hits; today they accept the stale reply, which says the same, but one pass
later), German 0 (its partials end with a mark). The same with the mark Gemma predicts first
("punct", one more logits row and, when it closes the partial, one more pass of about 110 ms):
+21, -19 ms, the pass costs what it gains. In the other languages the last partial lacks a mark
only once in 90 turn cases (`closing_mark.txt`, the transcripts only: English, Spanish,
Portuguese with and without lag; one Portuguese turn with lag would gain), so the rule is about
French alone.

## Cost

- Completion (all forms): 1.5 to 4 decode forwards per partial while the button is held, taken
  from the speculation; a second branch adds about 20 % to every forward and needs a two-branch
  attention mask. Code: a user-side decode loop in the session (cut back to the partial after it,
  keep the cache consistent with the template), and in the pipeline the choice of the text to
  speculate. Risks: hits lost when the prediction changes a partial that was the final; the next
  partial is not delayed (the completion stops between forwards like the speculation).
- "?" appended: no compute; a few lines in the pipeline where the speculation's text is chosen.
  Risk: a statement ending in "." gets the wrong guess and a miss as today (its stale drafts are
  the same reply). It is a guess about the speech recognizer's style, not about the language.

## Recommendation

- Do not build the completion of the question with Gemma: it loses 50 to 170 ms on the mean in
  both languages, and its free ceiling is small (German) or zero (French).
- The lever the probe points at is the timing of the partials (the final's text is known 320 to
  640 ms before the release, but the speculation on it starts too late), as the partial interval
  and end-of-speech items of the research list propose; those need pipeline runs, not this probe.
- The "?" rule is cheap and exact (a hit is served only when the final is that text); about 60 to
  80 ms on the French mean in the replay, nothing in the other four languages. It is worth one
  French A/B in the pipeline if the owner wants it; it is not built here.
