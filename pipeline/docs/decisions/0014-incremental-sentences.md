# 0014: A sentence is spoken from its first words on and extended as it grows

Date: 2026-11-26. Status: accepted (measured; the owner's listening checks: tts decision 0005, and
the pipeline's own audio below).

After the release, the first audio waited for the reply's first sentence to be complete: about
14 tokens at about 68 ms each, 78 % of the time to first audio (decision 0012). TTS can now
start an utterance on the words that have come and extend it as the text grows, exactly, in one
utterance and without a seam (tts decision 0005; unlike the first clause as its own utterance,
decision 0004, which the owner rejected for its pause).

## How

`incremental_words` (default 4; 0: every sentence from its end, as before). While a sentence of
the reply is incomplete, the pipeline thread hands the TTS thread the sentence so far up to its
last complete word, once it has 4 words and 24 bytes and each time it grows (`grow` items; the
completed sentence follows as an ordinary item). The 24 bytes are about 1.2 s of speech, time
for the language model's next words: 4 short Spanish words ("La Luna es el", 13 bytes, about
0.6 s) were spoken before the next word came, and the speech waited 300 ms for it. The TTS
thread (`speak_growing`):

- starts the utterance with `start_partial` and makes its first 4 frames on all cores while the
  LLM waits (as the first chunk of decision 0002, about 16 ms a frame): the audio starts sooner
  and has a lead of about 250 ms (since decision 0015: until 250 ms of audio are queued, at most
  8 frames);
- then, on core 3 while the LLM decodes, a frame takes about 65 ms (80 ms of audio), twice as
  long as with the LLM idle: the two share the DRAM (a sampling of the running threads found
  core 3 running only the TTS thread; llm decision 0016 removed the one other thread that spun
  there). An extension makes the rows of all frames made so far again, 40 to 130 ms. So the
  utterance is extended only when its speech comes near the end of its text: the position is
  estimated at 1.7 bytes of normalized text a frame (fast speech; 1.15 to 1.67 were measured on
  seven sentences), and within 20 bytes of the end it is extended to the newest text. The
  completed sentence is taken at once (its full stop and end-of-speech policy). If the speech
  reaches 6 bytes before the end without new text, it waits (the reply's text outruns speech
  about three times, so only an LLM that stops makes it wait);
- once complete, the sentence renders as any other.

The first sentence is spoken this way at once. A later sentence is taken whole if it is complete
before the audio queued ahead of it falls below 0.5 s, and spoken from its words only if not: a
sentence start on one core takes about 100 ms, and with the first sentence's audio out sooner
than before, the second sentence was not complete in time more often (Portuguese: 3 underruns in
turn 2 with only the first sentence incremental, `inc4_pt`; none with this, `inc4c_pt`).

Extending on every word (as the listening probe did) ran the playback dry in most turns (29
underruns in 15 turns, `results/2026-11-26-incremental/inc4_r1.tsv`): each extension costs 40 to 80 ms
next to a 65 ms frame. The stages after it: the extension rule by words (13 underruns, `inc4_r2`),
the extension making the next frame's step in the same pass (4, `inc4_merged_r1`), and the first
frames on all cores and the rule by bytes (1, `inc4_boost_r1`). A speculated first sentence
pre-rendered while the button was held is still used when the reply's first sentence arrives
whole at once (the speculation hit); a pre-render is dropped once the sentence grows.

Dropping the 24 bytes when the first words were drafted while the button was held (the LLM is
ahead then) would gain nothing (2026-11-27, `results/2026-11-27-prerender/removed_lead_r1`, `_r2`): a draft
at the release has 2 to 7 tokens; with 5 to 7 it already has the words and bytes, and the speech
begins 44 to 82 ms after the final transcript (the boosted first frames and the silence before
the words); with 2 to 4 it has fewer than 4 words. The bytes delay only turns without a draft,
where the LLM is not ahead.

## Measured

`bench` on the 15 questions of each language (the prompt of decision 0011, no tools unless
said), one run at a time (`results/2026-11-26-incremental/`). The final build (`final_*`, `inc4c_*`), against
the same build with `--incremental 0` (`inc0_r1`, `inc0_r2`) and the earlier records:

| | median time to first audio | mean | longest | underruns in 15 turns |
|---|---|---|---|---|
| German, `--incremental 0` (`inc0_r1`, `inc0_r2`) | 1003, 1009 ms | 1027, 1035 ms | 2075, 2127 ms | 1, 2 |
| **German** (`final_de_r1`, `_r2`) | **434, 421 ms** | 549, 525 ms | 1136, 1137 ms | 0, 0 |
| German with `--tools` (`final_de_tools`; before: 1226 ms, `results/2026-11-25-bench-v9/bench_v9_de.tsv`) | 504 ms | 522 ms | 847 ms | 0 |
| English, Zoey (`final_en`; before: 1465 ms, `results/2026-11-25-bench-v8/bench_v8_en.tsv`) | 444 ms | 470 ms | 637 ms | 0 |
| French, Noémie (`final_fr`; before: 1050 ms) | 581 ms | 576 ms | 1179 ms | 0 |
| Spanish, Noa (`inc4c_es`; before: 732 ms) | 444 ms | 503 ms | 1210 ms | 0 |
| Portuguese, Manuela-Lu (`inc4c_pt`; before: 1015 ms) | 484 ms | 527 ms | 934 ms | 0 |
| German, the prompt under which the model calls tools (`final_de_toolprompt`; the tool turns 841 and 831 ms, before 872 and 934) | 568 ms | | | 1 |
| German, the LLM starting only at the release (`final_de_nospec`, `--no-spec --no-prerender`) | 715 ms | | | 0 |

Without the 24 bytes (only 4 words) the German median was 409 to 415 ms (`inc4_r3`, `inc4_r4`,
`inc4_boost_r1`, mean 431 to 441 ms), with 1 or 2 underruns (in later sentences, as with
`--incremental 0`); the bytes cost about 100 ms on the mean, where the four words are short, and
take away the waits. The replies are the same with and without (the language model's output
does not depend on the timing). The first sentence itself is complete about 250 ms later than
before (1225 against 966 to 973 ms): the LLM waits for the first 4 frames and shares the DRAM
with the frames that follow. It stays ahead of the speech.

The one underrun of these 135 turns (nine runs) is a wait: turn 3 of `final_de_toolprompt`, "etwa 384.400
Kilometer", where the language model writes the number digit by digit, several tokens for one
word, and the speech reached the end of "Der Mond ist im Durchschnitt etwa" before it was
complete. Waiting is the lesser evil there: an utterance given no more text ends its last words
as the end of a sentence (falling, transcribed with a full stop), is silent for about 1.3 s and
then hisses (three partial texts, 70 frames each), while a wait leaves the phrase open and the
speech goes on from it.

The first sample is not yet speech: the model's speech begins 120 to 200 ms after it (the first
10 ms above -40 dBFS in the saved audio), with and without incremental speech alike (a property
of the model, not of the start; the reference runtime's audio begins the same way).

Interruption (`--interrupt 700`, `inc4_interrupt` against `inc0_interrupt`): the heard text is
the same as without (the span of a growing sentence takes its newest text).

The saved audio (`bench --save DIR`, the turn's audio as played; the build before the 24 bytes
and the later sentences) of the two settings transcribed
by the speech recognizer gives the same words in 6 of 7 long first sentences; in turn 3 the
number "dreihundert und siebenundzwanzigtausend" comes out as "300 und 27.000" instead of
"327.000", at the point where the language model wrote the long word token by token and the
speech came near the end of its text. The same seven turns went to the owner as blind pairs
(`engines/tts/build/listen_pipeline/`: the first 6 s of each reply, both settings in random order). The
owner heard the pause in turn 3 (pair 2: "the first one has a pause between the numbers", the
incremental one) and accepted it ("that is acceptable"); in the other six pairs they could not
tell the two apart.

Consequences: `incremental_words = 4` is the default (protocol key `incremental_words`, bench
`--incremental N`); the turn reports `incremental_words` (the words of the first sentence its
speech began on, 0 if it waited for the sentence), and the bench shows `inc4` in the pre-render
column. `bench --save DIR` writes each turn's audio as played (for listening checks).
