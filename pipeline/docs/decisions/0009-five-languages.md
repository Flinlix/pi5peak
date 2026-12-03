# 0009: The voice's language chooses the speech model; the language model stays as it is

Date: 2026-11-25. Status: accepted.

The catalog's voices speak five languages, but the pipeline spoke every voice with the German
model, so an English voice sounded German. Gradium's Phonon 40m exists for each of the five; the
engine runs them unchanged (tts decision 0004) and normalizes the text of each as the reference
does (tts decision 0003).

## What the pipeline does

- **One model per language,** `tts_models/<language>` (`../engines/tts/models/de`, `en`, `fr`, `es`,
  `pt`). The config key `language` (default `de`) chooses it at the start, and a `voice` message
  may carry the voice's `language`; the Python package fills both in from the voice catalog, so
  `set_voice("Zoey")` speaks US English with the English model. `tts_normalize` is `auto` (the
  language's normalization) or `none`.
- **A switch to another language** happens on the TTS thread between two sentences, where no
  utterance of the old model is alive: the new model is loaded, then the old one is freed, so a
  failure keeps the old one, and one model is in memory at a time. A language without a model is
  refused when the `voice` message arrives (with the command that downloads it), not later. With
  the weights converted (the installer does it for each language), the `voice` event came 56 to
  80 ms after `set_voice` (7 to 26 ms within a language). The new engine is made with every core allowed
  for its threads: made on the TTS thread, pinned to core 3, its unpinned worker threads inherited
  that one core, and the first chunk after a switch took 1.4 s instead of 28 ms
  (`tests/adapter_test.py` checks it).
- **The sentence splitter** knows the common abbreviations of the five languages ("Mr.",
  "p.m.", "M.", "p.ex.", "Sra.", "Sr.", ...), in one list: a listed word that ends a sentence
  only joins it to the next one, while a split after an abbreviation is heard, so only words that
  often end a sentence are left out (English and Spanish "No.").

## The language of the answer is not changed (the owner's decision)

The first plan was to tell the language model to answer in the voice's language. Measured on the
engine itself (`g4::Session`, the web UI's two tools, a fresh conversation per question; tool
call rate on time and date questions, no tool call on control questions in every variant):

| system prompt | German questions with a tool call | English | English questions answered in |
|---|---|---|---|
| the web UI's ("Antworte kurz auf Deutsch, ...") | 7/8 | 6/6 | German |
| the same without "auf Deutsch" | 7/8 | 6/6 | English |
| + "Answer in German." at the end | 5/8 | 5/6 | German |
| + " Antworte auf Deutsch." at the end | 3/8 | 5/6 | German |
| "Answer in German." in front | 7/8 | 6/6 | German (8/8) |

So a note at the end of the system prompt costs tool calls (it also failed `tests/webui_test.py`)
and one in front does not. A switch in the middle of a conversation was worse: a note injected
there (as a system message, in four wordings) stopped the tool calls after it (German to French,
Spanish, Portuguese and English to German: 0 or 1 of 6, against 5 or 6 of 6 without the note),
and without a note the model kept the old language. Replacing the system prompt and keeping the
history kept the tool calls, but needs the conversation computed again, about 6 ms per token
(2 to 4 s for a short conversation, about 18 s for a full context).

The owner decided that the language model stays as it is and only the voice changes. The
language of the answer is the system prompt's and the question's, as before: for an English
assistant the system prompt is written in English. A voice may then read text of another
language (in a test conversation that had begun in German, a French question with a French voice
got a German answer, read by the French model); the documentation says so.

With this model, tool calls are less reliable in French, Spanish and Portuguese whatever the
prompt: with the note in front, 3/6, 4/6 and 4/7 against 7/8 (German) and 6/6 (English); a
system prompt in the language itself (1/6, 2/6, 3/7) or English tool descriptions (2/6, 2/6,
4/7) did not help.

## Measured

The benchmark in each language: the 15 questions translated (`bench/questions_<lang>.txt`),
spoken by a male voice of that language (`bench/audio_<lang>`, `tools/render_questions.py
--lang`), answered with the benchmark prompt translated (`bench/system_<lang>.txt`) by a female
voice of that language, without tools (the tools' prompt sentence is German):

| run | median time to first audio | range | TTS first chunk after its sentence (median) | underruns | peak RSS |
|---|---|---|---|---|---|
| German, `--tools` (`results/2026-11-25-bench-v8/bench_v8_de.tsv`) | 1172 ms | 255 to 1871 ms | 33 ms | 1 in 1 turn | 2592 MiB |
| German (`bench_v8_de_notools.tsv`, `_run2`) | 1044, 1062 ms | 241 to 2221 ms | 32 ms | 6 in 3, 4 in 2 turns | 2590 MiB |
| English, Zoey (`bench_v8_en.tsv`) | 1465 ms | 418 to 2228 ms | 40 ms | 1 in 1 turn | 2471 MiB |
| French, Noémie (`bench_v8_fr.tsv`) | 1050 ms | 440 to 1870 ms | 34 ms | 0 | 2577 MiB |
| Spanish, Noa (`bench_v8_es.tsv`) | 732 ms | 428 to 1593 ms | 30 ms | 1 in 1 turn | 2557 MiB |
| Portuguese, Manuela-Lu (`bench_v8_pt.tsv`) | 1015 ms | 361 to 1714 ms | 30 ms | 2 in 2 turns | 2550 MiB |

The German run with tools matches decision 0008 (four runs 1133 to 1295 ms, median 1151 ms), and
the German questions render byte for byte as before (the normalization and the model move did not
change German). Speech synthesis starts a sentence in 30 to 40 ms in every language; the
languages differ in how long the language model takes to finish the answer's first sentence
(English answers open with long sentences). Each is one run of 15 questions; runs of the same
configuration differ by about 150 ms (decision 0008).

The underruns of the two German runs without tools were variation, not this change: the build
before it (the committed version, in a worktree) and the new one, in alternation on the same
questions, gave 1243 and 1234 ms against 1235 and 1215 ms, with 1 underrun in 1 turn each time
(`results/2026-11-25-bench-v8/bench_v8_de_notools_old_build_1.tsv`, `_2`, `_new_build_1`, `_2`).
