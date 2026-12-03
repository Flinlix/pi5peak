# 0033: Beside another program: nice -10, the speech at a real-time priority

Date: 2026-11-28. Status: accepted (the owner's request: the pipeline must still run when another
program on the Pi takes bandwidth and compute; measured; exact).

`research/loadgen.cpp` (`build/loadgen MEM CPU SECONDS`) is the other program: MEM threads stream
128 MB each (memory bandwidth, as a decode or a video does), CPU threads compute in their
registers, none pinned, at nice 0. `bench bench/audio/q*.wav`, German, one run each beside it
(`results/2026-11-28-load/`, `load3/`, `load4/`); the median time to first audio and the underruns in the
15 turns:

| beside | before | the other at nice 19 | **now** |
|---|---|---|---|
| nothing | 297 ms (`load2/none_r1`), 0 | | **285 ms, 0** |
| 1 compute thread | 1356 ms, 73 | 370 ms, 2 | **362 ms, 0** |
| 1 memory thread (7.2 to 8.5 GB/s) | 1709 ms, 79 | 701 ms, 3 | **557 ms, 0** |
| 1 memory, 1 compute thread | 3030 ms, 150 | 628 ms | **579 ms, 0** |
| 2 memory, 1 compute thread | 4599 ms, 515 | | **739 ms, 2** |
| 3 memory threads | 4666 ms, 1192 | | |

Every turn ended before as well, but the speech stopped and went on in all of them. The engines'
threads are pinned to their cores and a job waits for the slowest of them; a core shared with
another program at the same priority gives each its half, and the TTS core shared so made single
frames take 180 to 440 ms instead of about 40 (a trace of `cpu1`), more than the 80 ms a frame
plays.

- `nice` (default -10): the daemon sets it before its devices and engines start their threads,
  which inherit it, and for its session too (`/proc/self/autogroup`): with autogroups (on in
  Raspberry Pi OS) a nice value counts only within a session, and a program started from another
  login or service shares the CPU with the whole pipeline as one. Alone that gave `load3` (the
  pipeline at nice -10 in a session of its own, the program at 0): 487 to 529 ms and 14 to 16
  underruns beside one compute thread.
- `tts_rt_priority` (default 10): the TTS thread and its workers (made while the creating thread
  is at that priority, so they inherit it) at SCHED_RR; the ALSA playback thread at SCHED_RR 10.
  A real-time thread runs before every normal one whatever its nice value or cgroup (this kernel
  has no RT group scheduling, so it holds inside a systemd service too); the TTS's work is a frame
  at a time and its workers sleep between frames (decision 0026), and the kernel leaves normal
  threads 5 % of each second in any case. The LLM and STT stay at nice -10 (their pools spin
  up to 2 ms between jobs, too long to hold a core from everything else).

Both need a limit: RLIMIT_NICE and RLIMIT_RTPRIO. `install.sh` writes
`/etc/security/limits.d/pi5peak.conf` (nice -10, rtprio 20 for the user, from the next login) and
the web UI service gets `LimitNICE=-10` and `LimitRTPRIO=20`. Without them the daemon says so
once on stderr and runs as before.

What remains is memory bandwidth: the LLM reads its weights from DRAM for every token (decision
0018), and a program streaming 7 GB/s leaves it about half; its time a token went from about 110
to 160 to 210 ms, and the start rule (decision 0030) waits for more text accordingly. No priority
buys bandwidth back.

Tried and dropped: TTS taking a second thread (and the LLM one fewer) when its frames came close
to real time (`results/2026-11-28-load3/`, `*_pace_r1` against `*_nopace_r1`): beside 1 compute thread a
median of 529 against 487 ms and 16 against 14 underruns, beside 1 memory thread 644 against 632
ms and 13 against 18; frames after the boost took 33 to 55 ms with or without it (a second thread
does not make them faster when memory is what they wait for), and it switched on without any load
from single slow frames.

The bench's `tts_frame_ms` column (a frame's mean time after the boost) stays as a check.
