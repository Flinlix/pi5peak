# 0031: A hands-free mode: speech starts a turn, a pause ends it

Date: 2026-11-28. Status: accepted (the owner's request: talk to talk, half duplex now, echo
cancellation later; the pause 600 ms by default and adjustable).

Push-to-talk marks a turn with the button. `mode` `"vad"` (a config key, the `mode` message at
run time, the Python package's `set_mode`, the web UI's "Hands-free" switch) lets the speaker
just talk: the capture's audio goes through an energy VAD of its own (20 ms frames, speech 10 dB
above the noise floor, the floor the quietest frame of the last 1.5 s; see below). Out of a turn, `vad_start_ms` (100) of speech frames
(counted up in speech, down in silence, so a click does not start one) press, and the pre-roll
(300 ms) holds the onset. In a turn, `vad_end_ms` (600) of silence after speech releases. The
press and release are the push-to-talk ones, so the turn is the same from there on: partials,
speculation, the final, the reply; `press` and `release` events with `source` `"vad"` report
them, and the turn's `speech_end_ms` is the silence before the release (the answer comes
`speech_end_ms` plus `audible` after the last word).

Half duplex: without echo cancellation the microphone hears the reply from the speaker and the
VAD would take it for the user. From each release to the end of its turn (the reply played) and
`vad_tail_ms` (300) after it, the frames are not looked at. A press (the button, the package's
`press`, a tap in the web UI) still interrupts the reply at any moment and opens a turn, which
the next pause ends; a release is ignored (a press with no speech within 8 s ends as no speech; until decision 0042 it ended after `vad_end_ms`).
In the web UI the browser plays the reply with its own echo cancellation on, which a later voice
barge-in could use; echo cancellation on the Pi (an adaptive filter on the playback signal,
about 1 to 3 % of a core) needs the owner's microphone and speaker to tune.

`tests/handsfree_test.py` (`make test`): switched on at run time, the question streamed in real
time between stretches of silence; the VAD presses and releases (`speech_end_ms` 600), the same
question streamed while the reply plays starts no turn, after the reply it does, and push-to-talk
afterwards honors its release. The first audio came 180 ms after the release in both hands-free
turns: during the 600 ms pause the transcript does not change, and the speculation on it goes on
(decision 0032).

Bench: `--vad` feeds each question and then silence as a microphone records, with no press or
release (`--vad-end MS`); the `speech_end_ms` column. `bench --vad bench/audio/q*.wav`, German,
two runs (`results/2026-11-28-handsfree/vad600_r1`, `_r2`): all 15 turns begun and ended by the VAD, 14 of
the 15 transcripts as with the button (the utterance holds 300 ms more of the pause: "Erzähl mir
einen kurzen Witz!" instead of "Witz."), every reply drafted (15 of 15, 6.1 and 5.9 tokens ready),
no underruns; the first audio a median of 262 and 261 ms after the release (mean 287, 280 ms),
so 862 and 861 ms after the speech ended. With the button released 300 ms after the speech (the
benchmark's push-to-talk) it is about 650 ms: the 300 ms more of the pause, partly hidden by the
drafts it gives time for.

## In a noisy room (the owner's first test)

The first version used `stt::EnergyVad`, whose frames above -35 dBFS are speech whatever the
noise floor (for push-to-talk's first frames) and whose floor rises 0.1 dB a second. In the
owner's first test in the browser (its automatic gain on) two hands-free turns never ended and
reached the 60 s limit: the room's noise counted as speech. Now:

- The hands-free VAD's floor is the quietest frame of the last 1.5 s: speech has a dip between its
  words within that, a steady noise is floor 1.5 s after it begins, however loud; the only
  absolute threshold is -60 dBFS (decision 0037). A noise that begins suddenly can start one turn, which ends without words.
- A turn also ends when a partial computed `vad_end_ms` of audio after the transcript last
  changed still gives the same text: a noise passes an energy VAD but gives no words.
  `speech_end_ms` is then the audio since the text last changed.

`tests/handsfree_test.py` adds the case: a steady noise at about -33 dBFS (Gaussian; the
question is a quiet recording, its loudest frames about 20 dB above that noise and most of its
speech frames 10 dB or less) begins suddenly; it started one turn, which ended as `no_speech`, and the question in it
got its turn ("Das ist die Hauptstadt von Australien.", the noise taking a word), which ended 600
ms after it and 1.8 s after the question began.
