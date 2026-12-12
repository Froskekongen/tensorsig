# Reproducing benchmarks

Write new measurements under ignored `benchmarks/results/` or outside the
checkout. Keep result files, logs, profiler traces, and source archives out of
commits. Small deterministic benchmark inputs live in `benchmarks/fixtures/`;
the exact graph reference contains rational values and a survival flag, with
no timing, memory, or machine-specific data.

Install the development dependencies with `uv sync --locked`, then, for example:

```console
uv run python benchmarks/benchmark_pascal_algorithms.py --quick --dtype float64 --output benchmarks/results/pascal.json
uv run python benchmarks/benchmark_rolling_logsignature.py --help
uv run python benchmarks/benchmark_exact_compilers.py --help
uv run python scripts/confirm_exact_graph_memory.py --output benchmarks/results/exact-graph-memory.json
```

Inspect each program's options before launching a large run. Record the source
revision, parameters, hardware, dtype, thread settings, warmups, synchronization,
and repeated samples alongside results. Forward agreement, gradient agreement,
latency, and memory are separate measurements. A CPU run does not validate an
accelerator or establish a universal performance crossover.

## Chronological coordinates

Run the independent-window benchmark with the current checkout's environment.
The two backends return the same words. The sparse backend evaluates a Horner
recurrence over prefixes, and the dense backend gathers from full tensor levels.
Cases A–D use the original four investigation shapes. E–H vary the window,
batch size and output density. The script checks values and input vector-Jacobian
products against CPU float64 on the same rounded inputs and code. It rotates
method order and synchronizes MPS around each sample.

```sh
mkdir -p benchmarks/results
.venv/bin/python -B benchmarks/benchmark_chronological_words.py --device cpu > benchmarks/results/chronological-cpu.json
.venv/bin/python -B benchmarks/benchmark_chronological_words.py --device mps > benchmarks/results/chronological-mps.json
.venv/bin/python -B benchmarks/benchmark_chronological_compiler.py > benchmarks/results/chronological-compiler.json
```

For a side-by-side baseline, append `--baseline-root /path/to/old/src` to
the word benchmark command before redirection. This loads the self-contained
`_word_program.py` from a trusted pre-Horner checkout, such as revision
`54592e83e827349f3f37d24386bce795601cb549`. The script binds each program before
timing. Use `--dtype float32` for an additional CPU comparison.

The compiler benchmark times public numerical plan construction separately.
It compares decoded tensors with dense evaluation for two late directions,
a QR table without its structural certificate, and 192 offsets grouped into
three bins. To check the original failure, run it with
`PYTHONPATH=/path/to/old/src`. It writes every case before exiting nonzero on
any failed reconstruction.
