# Research

What the decision records measured with, kept so a number can be measured again; none of it is
run by `make test`.

- `setup-reference.sh`: the reference runtime this engine is checked against (never a dependency
  at run time).
- `reference/`: comparisons with the reference runtime.
- `microbench/`: benchmarks of kernels and stages, run by hand (`make` targets of the same name);
  `bench_enc.sh`, `eval_queue.sh` and `paused.sh` time the encoder and run the evaluations one at a
  time; `list_ckpt.py` lists the checkpoint.
