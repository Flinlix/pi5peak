# 0034: A wake word for the hands-free mode

Date: 2026-11-29. Status: accepted (the owner's request: "answer only if the word is included in
the question").

Hands-free (decision 0031), every utterance near the microphone is answered, also talk that is
not meant for the assistant. With `wake_word` (empty by default; at run time the `wake_word`
message, `set_wake_word` and the web UI's settings), a turn is answered only if its final
transcript has the word, anywhere in it.

- **On the transcript, not by a detector of its own:** the transcriber runs on every turn anyway
  and has the whole question, so the word may stand at its end, any word works in any language,
  and there is no further model to train, load and run. The cost: all speech is transcribed
  (on the device, as before), and the transcriber decides how a name is spelled. Commas
  therefore separate alternatives (`"Jette, Yette"`).
- **Whole words** in a row, without regard to capitals and punctuation (`src/wake.cpp`,
  `tests/wake_test.cpp`): "Jettes" is not "Jette". A text without a letter or digit is refused.
- **Only for turns that speech began.** A press is already meant for the assistant: a turn it
  began, or during which it came, needs no word; neither does the push-to-talk mode.
- **Without the word:** the turn ends with the `stop` `no_wake_word`. No reply, no speech, and the
  LLM's conversation does not get the question. `partial`, `final` and `turn` events still carry
  the text (a program may use it); the web UI removes the bubble and keeps the question out of
  the history it replays. The microphone is listened to again at once: nothing was played, so
  there is no echo to wait for (`vad_tail_ms`).
- **The LLM does nothing until a partial has the word** (no prefill, no draft). A draft is served
  only for the very text it answers, so one on a text without the word never could be. What is
  given up is the prefill of the words before it and stale drafts when the word comes last.

Measured with `tests/wake_word_test.py` (through the adapter, in real time, "Was ist die Hauptstadt
von Australien?"): without the word 0 tokens drafted, no sentence and no audio; with "australien",
the question's last word, as one of two alternatives: 7 tokens drafted before the release and
answered, so a word at the end still leaves time to draft in the pause; a turn that a press began,
or during which it came: answered, 7 tokens drafted. The time to first audio with and without a
wake word was not compared. The web UI's test covers the setting and the history. How the
transcriber spells a given name, and a room with other talk, were not measured.
