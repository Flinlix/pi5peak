# 0005. Incremental text: an utterance starts on the first words and is extended as they come

Date: 2026-11-26. Status: accepted (the owner's listening check; the pipeline uses it, pipeline
decision 0014).

The pipeline's first audio waited for the reply's first sentence to be complete: about 14 tokens
of the language model, 78 % of the time to first audio (pipeline decision 0012). Starting at the
first clause (pipeline decision 0004) made two utterances of one sentence, and the owner heard the
pause between them. The flow model's state can instead follow the text as it grows, in one
utterance.

## How

The state of an utterance is the voice prefix (125 rows), the text tokens, then one row per frame
(BOS, then each latent made). `Synth::start_partial(text)` starts an utterance on text that is not
complete (no full stop added, the model's end-of-speech signal ignored while it is incomplete);
`Utterance::extend(text, final)` gives it the longer text. The rows from the first text token that
changed on are made again: the rest of the text, then the frames made so far as the model's own
inputs, in one batched forward, which also makes the next frame's step (its output goes to the
next `next()`). The voice rows and the text before the change stay, the frames already made stay
as they are, and the Mimi decoder's state is kept, so the audio has no seam. `final` gives the
text its full stop, its frame budget and the end-of-speech policy.

The batched forward is exact: each row's arithmetic does not depend on the rows beside it (Q8
activations per row, attention per row). `tests/incremental_test.cpp` (`make test`): an utterance
extended to its own text, and one extended to another text and back, go on bit for bit as one
never extended, on 1 and 4 threads; one extended word by word to a whole sentence ends.

Cost on one core (the pipeline's TTS core), the language model idle: a frame 30 ms, the first
frame of `start_partial` 50 ms, an extension about 1.5 ms per frame made (43 ms at 10 frames, 61 ms
at 40, 91 ms at 60, the next frame's step included). While the language model decodes, both take
about twice as long (DRAM shared with it: 64 ms a frame at the median); the pipeline extends only
when the speech comes near the end of its text (pipeline decision 0014).

## The listening check

`research/experiments/incremental_probe.cpp` (`make build/incremental_probe`) writes, for each sentence of a
file, A: the sentence synthesized whole, and B: started on its first W words and extended as the
rest arrives at the language model's rate (one word every 100 ms), each frame made with the text
that had arrived by the time it plays. Seven German sentences (numbers, a question, a list, a
long compound), voice Jette, the same noise seed. The words of A and B transcribed by the speech
recognizer are the same (only the spelling of digits and units differs). The owner listened to the
seven pairs of A and B with W = 4, blind (the order of A and B in each pair random): "I hear no
difference".

Consequence: `start_partial` and `extend` are part of the engine's API; utterances from `start`
are unchanged.
