# 0016. A worker left out of the jobs sleeps and is not woken for them

Date: 2026-11-26. Status: accepted (measured; the output is unchanged, only the scheduling).

The pool has four threads, one per core, and the pipeline decodes on three of them while its TTS
thread runs on core 3 (pipeline decision 0002). A worker spun for 2 ms after every job counter
change before it slept, whether it took part in the job or not. During decoding a new job comes
far more often than every 2 ms, so the fourth worker, pinned to core 3 and never taking part, spun
the whole time, next to the TTS thread.

Now a worker spins for 2 ms after the end of the last job it took part in, then sleeps on a futex
of its own, and `run()` wakes only the sleeping workers that take part in the job (1..nth-1). The
order is seq_cst on both sides: the worker sets its bit in `sleeping_` and then reads the job
counter, `run()` writes the job counter and then reads `sleeping_`; a wake between the worker's
read of its futex word and its wait makes the wait return at once.

`tests/pool_test.cpp` (`make test`): 200000 jobs on 1 to 4 threads in a random order, with pauses
that put all workers to sleep, each ran on exactly its threads; 1 s of jobs on 3 of 4 threads kept
3.00 cores busy (the pool before this change: 3.98, and the test fails on it), and the next job on
4 threads was run by all four. `make test` of the engine passes unchanged.

In the pipeline the effect is small: the TTS thread's frame while the model decodes took 65 ms at
the mean before, 61 ms after (the rest of the doubling from 30 ms is the DRAM it shares with the
decode, pipeline decision 0014), and a sampling of the running threads during replies found
core 3 almost only running the TTS thread. It is kept because the spinning core was wasted.
