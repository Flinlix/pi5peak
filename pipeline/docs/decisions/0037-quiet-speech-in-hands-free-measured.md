# 0037: The limit for quiet speech in hands-free: measured, kept at -60 dBFS

Date: 2026-11-30. Status: kept as it is (the owner's decision); nothing in the code changed.

Decision 0035 found that quiet English recordings lose words in the hands-free mode. Its turns
(decision 0031) need frames above -60 dBFS that are also 10 dB above the noise floor. This test asked
whether the fixed -60 dBFS is the cause.

## Measured
An offline test with the rule of 0031 and only the fixed limit changed (-60, -65, -70, -75, -80 dBFS, none),
on both full FLEURS sets, with noise at the clip's own level before and after each clip and turns that
end after 600 ms. The rule was written before the runs: the odd clips choose the highest limit whose
English errors are within 0.5 points of the best and whose German errors are not above today's. On the
even clips it must then have fewer English errors and no more German ones, no more errors in the louder
clips (speech above -50 dBFS) and no more clips without a turn. 40 of 40 whole clips gave the
same text as the last full evaluation. The odd clips chose -70:

| | -60 (today) | -70 |
|---|---|---|
| odd clips (chose the limit): German errors | 560 | 543 |
| odd clips: English | 1948 (26.57 %) | 569 (7.76 %) |
| odd clips: English, louder | 207 | 211 |
| even clips: German (9298 words) | 555 | **558** |
| even clips: English | 1819 (25.12 %) | 462 (6.38 %) |
| even clips: English, louder | 167 | 157 |
| even clips: English clips without a turn | 13 | 0 |

- **The fixed limit is the main cause**, but -70 makes 3 more German errors on the even clips, so it
  fails the rule (all German clips are louder than -50 dBFS, so the louder clips fail by the same 3 errors).
- Without a fixed limit the German errors on the even clips would have stayed at 555, but the odd
  clips did not choose that, and a limit chosen after the results would not be tested.
- **There is a second limit:** a turn's transcript is emptied if `stt::EnergyVad` heard no speech in it,
  also by -60 dBFS. At -70 this still emptied 12 English turns of the odd clips and 9 of the even
  ones; without it English would be at 6.71 and 5.66 %. Changing it would be a change of its own.
- **Not tested:** background noise, where a lower limit could start turns by mistake (no limit
  had passed), and the owner's microphone and room.

The owner kept -60 dBFS. If the hands-free mode misses quiet speech in use, it needs a new rule and
recordings that this test did not use, with both limits, background noise and a recording from the
microphone in use.

## Corrections to decision 0035
- It says the cause of the errors in quiet recordings was not tested. It is tested above.
- It says all runs compare with 794ff0c. The pre-start, and the merged pass on top of the early
  stop, were compared with the early-stop build, as their own lines say.
