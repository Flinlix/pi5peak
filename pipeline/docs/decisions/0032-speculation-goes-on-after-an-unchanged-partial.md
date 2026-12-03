# 0032: The speculation goes on after a partial that gave the same text

Date: 2026-11-28. Status: accepted (measured; exact).

A probe of the turns the speculation missed (the owner's request: why French and Spanish miss
more): the bench now writes each turn's last partial (`last_partial` column), and a trace of a
French run gave each partial's time and each speculation's tokens. In 5 of the 10 misses of
`results/2026-11-28-misses/fr_r1` and `es_r1` the last partial was the final's exact text, and yet no token
was ready at the release. The speculation on a partial runs until the next partial is due (300
ms after it, or 200 ms after its encode, decision 0024); the next partial is computed, and when its
text is the same, nothing was started again: the LLM was idle until the release. That happens
most in the silence before the release, where the text no longer changes; in the other misses
the last partial changed in its last 100 to 300 ms (a word, a "?", "lune" to "Lune").

`listen_step`: when a step computed no partial with a new text, the speculation on the last one
goes on until the next is due (`Session::user_partial` and `speculate` on the same text continue
where they stopped). Only when the work is done changes; the replies and transcripts are the same
in every run below.

`bench`, one run at a time, alternating (`results/2026-11-28-resume/`, `*_base_r1` to `_r3` against
`*_resume_r1` to `_r3`):

| | mean time to first audio | medians | tokens ready at the release, mean | turns drafted, of 45 | the final waits at the release, mean |
|---|---|---|---|---|---|
| German, before | 431, 325, 337 ms (364) | 429, 278, 297 ms | 3.4 | 43 | 13 ms |
| German, after | 387, 331, 351 ms (356) | 397, 270, 267 ms | 4.2 | 42 | 41 ms |
| French, before | 461, 462, 449 ms (457) | 491, 470, 455 ms | 2.2 | 27 | 19 ms |
| French, after | 381, 467, 434 ms (427) | 286, 345, 330 ms | 3.0 | 34 | 31 ms |
| Spanish, before | 424, 460, 423 ms (436) | 403, 471, 410 ms | 2.1 | 31 | 36 ms |
| Spanish, after | 412, 427, 410 ms (416) | 414, 465, 385 ms | 2.8 | 34 | 45 ms |

Part of the gain goes to the wait at the release: the speculation now runs up to it, and the
final waits for the step in flight. Hands-free (decision 0031) the pause before the release is
600 ms of unchanged text, and every reply was drafted (6 tokens on the mean).

Tried with it and dropped: the speculation stopping once its reply held the text the speech starts
on and a word more (24 + 8 bytes of complete words), so that the LLM would be idle at the release
(`results/2026-11-28-specstart/`, two runs each, against the same build without it): the wait at the release
35 against 33 ms (German), 32 against 26 ms (French), 44 against 40 ms (Spanish), as a reply
rarely has that much drafted before the release; the means 339 against 347 ms, 472 against 492
ms, 442 against 385 ms, inside the spread. Not kept.
