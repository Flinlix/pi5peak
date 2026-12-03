# 0013. Rejected: prefetching the next weight panel in the f32 GEMM

Date: 2026-11-28. Status: rejected (exact, but slower).

The profile of decision 0012 puts 20 of the 25 ms of a Mimi frame on one thread in the f32
GEMM (8.8 of 11.7 ms on 4 threads). Its 16-row layers reach only about 6.5 G multiply-adds a
second on one core (the larger convs about 13), so the first pass of 4 rows over each weight
panel, which reads it from DRAM, looked like the limit. The trial: while the other 3 row blocks
use the panel from the cache, `__builtin_prefetch` (into L2) fetches the next panel, a part
before each block. The arithmetic is unchanged.

## Measured

Exact (the 80 outputs of decision 0007 bit for bit, `tests/incremental_test` passes), but
slower: `bench_start time`, German, three runs of each build, alternating, each run's median
(`results/2026-11-28-0013-ab/`, beside the memory load of decision 0011: `results/2026-11-28-0013-load/`):

| | without | with the prefetch |
|---|---|---|
| 4 threads, `start` of the sentence: frame 2 out | 53.9, 54.9, 54.6 ms | 59.3, 56.3, 56.3 ms |
| 1 thread, a steady frame | 31.3, 31.3, 31.3 ms | 31.8, 31.8, 31.7 ms |
| 1 thread, a steady frame beside the memory load | 91.5, 90.3, 91.2 ms | 92.1, 92.6, 93.6 ms |

The A76's own prefetcher already follows the panels (they lie one after the other); the extra
instructions and the L2 traffic only cost. Not kept.
