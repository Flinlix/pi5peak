# 0007. The socket server, and what an independent review found

Date: 2026-11-24

## Server (`g4 serve`)

- The server speaks JSON lines over TCP or a Unix socket.
  - A reader thread parses messages into a queue and stops a running reply at once on `interrupt`, `system` or `reset`.
  - An engine thread owns the session. When the queue is empty it decodes ahead and, with `--eager`, speculates on the newest partial.
- **Cancels carry sequence numbers.** A reply is cancelled exactly when a cancelling message arrived after its `final` (the check runs under the queue mutex), so a cancel queued behind a `final` is never lost.
- **Sentences for TTS** are cut at `. ! ?` and newlines once some letters or digits have been seen. A `.` right after a digit waits for the next piece, so "3.5" is not cut; a `.` followed by a letter does not end a sentence.
- **Startup.** The server reports ready only once the hot weights are resident (`wait_warm`). With `--mlock` they are also locked, so the STT/TTS processes cannot push them out (1.16 GiB locked; the systemd unit sets `LimitMEMLOCK=infinity`).
  - Warm: ready after 37 ms.
  - Cold (after a reboot): about 15 s, the SD card reading at 95 MB/s.

## Fixed after review (agent review of session/server/model, 2026-11-24)

1. A client that went away killed the server with SIGPIPE. Sends now use `MSG_NOSIGNAL`, and SIGPIPE is ignored.
2. An `interrupt` after a reply was cancelled during its prefill truncated the *previous*, fully spoken reply to nothing. A new question now ends the truncatable life of the reply before it, and truncating with no reply is a no-op.
3. A cancel queued behind a `final` was cleared when that `final` started, so the reply ran to its token limit. This is the sequence-number fix above.
4. Exceptions on the idle path (speculation, decode-ahead) terminated the process. They are now caught and reported.
5. A malformed `\u` escape crashed the reader thread. It is now parsed by hand, and broken surrogates become U+FFFD.
   Later: messages are parsed with `g4::Json`, so a malformed escape or a broken surrogate makes the whole message an error (and reading goes on), and a line that is not a JSON object closes the connection.
   (`tests/server_edge.py PORT` sends this, an interrupt at once, a disconnect mid-reply, an HTTP request line and a system prompt too long for the context to a running `g4 serve`, and exits 1 when an answer is not the expected one.)
6. A KV snapshot saved with a larger `ctx` could overflow the KV buffers. Snapshots are now bounds-checked.
7. Eviction could drop the exchange holding the last reply, so a barge-in could no longer truncate it. That exchange now goes only when nothing else is left.
8. Eviction counted the stale tail of an aborted speculation. The cache is now cut first and evicted after.
9. Truncation needed an exact byte prefix, but clients see trimmed sentences. Matching now ignores whitespace differences.
10. Smaller fixes:
    - Byte-fallback tokens could send broken UTF-8; incomplete sequences are now held back.
    - A failed `begin` leaves the session refusing until a `begin` succeeds.
    - `evict_at` is clamped.
    - At most 8 threads and a `ctx` of 64 to 131072 are allowed.
    - A new connection drops the previous client's speculation and queue, and `done` is always sent.

## Known, not fixed

- Every eviction re-rotates K and rounds it to fp16 again, so K drifts by a rounding error per eviction. This is bounded and small, but after an eviction the cache is no longer bitwise what a fresh decode would give.
- The sentence splitter can start a sentence with a closing quote that arrives in the next piece.

## Second review (after repair, speculative sampling and the SPMD drafter), 2026-11-24

The reviewer found these correct: the repair and eviction interplay, both branches of the generalized truncation, speculative sampling with a one-hot draft, the drafter's barriers and shared buffers, and the templated attention.

Fixed:

1. **Thread pool.** A worker that did not take part in one job read `job_n_`/`job_` after the next `run()` had replaced them. It could then run the next job twice, the second time on a destroyed `std::function`, which corrupts memory or hangs a barrier. Possible when a 3-thread job is followed by a 4-thread one (decode, then verify). `gen_` now packs `(counter << 4) | nth`, so one atomic load tells a worker both that a new job exists and whether it takes part.
2. An exception inside `flush_pending` lost the work ahead. It is now restored. The work ahead, including a repair, is also budgeted by eviction.
3. The normalized eager match dropped every ASCII punctuation character, so "2+2" matched "22" and "3.5" matched "35". It now drops only sentence punctuation (`. , ! ? ; : " '`, kept inside numbers), and an empty normalized text never matches.
4. The candidate sorts break ties by token id. Before, an exact tie could resolve differently in decode (3 threads) and verify (4 threads).
5. The weight file and the tokenizer tables are bounds-checked: header, table, entry ranges, NUL-terminated names, and power-of-two hash sizes.
6. Idle work (decode ahead, repair) yields to any message (`idle_cancel_`, reset under the queue lock).
