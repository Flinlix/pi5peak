# 0039: The web UI's default prompt: longer answers, no sentence about the tools

Date: 2026-12-01. Status: accepted (the owner's decision).

The web UI's default system prompt is now "Du bist ein freundlicher Sprachassistent. Antworte auf
Deutsch, ohne Aufzählungen, Markdown oder Emojis.": without "kurz", as the owner wants longer
answers. The benchmark's and the examples' prompts stay as they are.

## The report
"Lucy, welcher Tag ist heute?" (hands-free, wake word "Lucy", the prompt above) was answered "Ich kann
dir das heutige Datum und den Wochentag sagen. Lass mich das kurz überprüfen.", and nothing followed.
The turn ended normally without a tool call: the model did not call `get_date`. The LLM alone
gives the same replies to all three time and date questions of that conversation, so the
transcriber, the voice and the early start (0036) are not the cause.

## Measured
The LLM alone, greedy, at most 256 tokens, with the web UI's two tools (fixed results). The rules of all runs
but the first were written before them. Not measured: speech, speed, and other languages.

**First** (4 time and date questions, fresh, and the 3 of the reported conversation in its replay). The sentence is
"Für Uhrzeit, Datum und Wochentag rufe immer sofort das passende Werkzeug auf.":

| calls of a tool | fresh | fresh, with "Lucy, " | the conversation |
|---|---|---|---|
| old prompt (with "kurz") | 4 of 4 | 2 of 4 | 0 of 3 |
| without "kurz" | 4 of 4 | 1 of 4 | 0 of 3 |
| without "kurz", "Nutze die verfügbaren Werkzeuge, wenn sie helfen." | 4 of 4 | 3 of 4 | 2 of 3 |
| without "kurz", the sentence | 4 of 4 | 4 of 4 | 3 of 3 |

**Then new questions:** 8 that need a tool, fresh and in one conversation after 3 ordinary questions,
and 18 of general knowledge, fresh. Half of these 18 are about a year, a date or a time. Two of them,
the Berlin Wall and who invented the clock, are among them because the run before
had shown them refused. A refusal says that it cannot answer, also if it then goes on with some facts.

| | old | without "kurz" | and the sentence |
|---|---|---|---|
| right tool, with "Lucy, " | 3 of 8 | not run | 7 of 8 |
| the same in the conversation | 1 of 8 | not run | 5 of 8 |
| right tool, without it | 5 of 8 | 5 of 8 | 8 of 8 |
| the same in the conversation | 1 of 8 | 2 of 8 | 4 of 8 |
| knowledge refused, with "Lucy, " | 0 of 18 | 2 of 18 | **4 of 18** |
| knowledge refused, without it | 0 of 18 | 0 of 18 | **3 of 18** |
| wrong tool calls in them (both) | 0 | 0 | **2** |

- **The sentence is left out.** With it the model also refuses questions about dates it knows
  (the Berlin Wall, Christmas, Mozart's life), with and without the wake word, and it calls `get_date`
  for the Tag der Deutschen Einheit and gives today's date for it. With "kurz" and the sentence 4 of
  18 were refused, with a narrower sentence (the *current* time, *today's* date and weekday) 6 of
  18; both make the same wrong call.
- **Without "kurz"** the replies to the 18 questions have about twice as many words (with "Lucy, ", the mean
  of the 16 new ones: 9.4 to 22.4). The two refusals, both only with "Lucy, ", go on with some facts. One
  reply of all runs was cut at 256 tokens, a recipe with the sentence.
- In a conversation, a reply without a call is often right because it repeats an earlier result, so
  a time can be old. Without any call the model can invent one ("Es ist 14:30 Uhr").
- Taking the wake word out of the text for the LLM would not be enough: without "Lucy, " and the sentence
  3 of 8 questions still get no call.

## Rejected by the owner: the date and the time before each question
A system turn with the date and the time before each question was tried with the LLM alone (all questions
with "Lucy, "; read by hand). It was not built, and the owner decided against it.

| | this prompt | with the system turn | with it, no tools |
|---|---|---|---|
| right time and date replies, 8 new questions fresh and 8 in a conversation | 7 of 16 | 13 of 16 | 12 of 16 |
| knowledge refused | 5 of 28 | 1 of 28 | 0 of 28 |

**The owner accepts the reported behavior:** a time or date question can still get no tool call, and then
a promise to check or an invented answer. No other fix is planned.

Files: `results/2026-12-01-default-prompt/` (`first.tsv`, `new_questions.tsv`, `knowledge_lucy.tsv`, `without_lucy.tsv`,
`date_given.tsv`; the columns: prompt, group, the tool needed, question, calls, stop (0 the end, 1 the token limit), reply;
`first.tsv` has no column for the tool, `date_given.tsv` has the time given in its place).
