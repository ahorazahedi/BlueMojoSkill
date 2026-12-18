# kbench: parameter sweeps and autotuning (outside Bazel)

`kbench` (`max/kernels/benchmarks/autotune/kbench.py`) expands a YAML grid of
parameters, builds one Mojo binary per compile-time combination, runs each
with its runtime arguments, and collects the `Bench` CSV rows. Status:
`external` (Python tool from the modular repo, not in the conda package).

## Verified: running it without Bazel

Modular documents `./bazelw run //max/kernels/benchmarks/autotune:kbench`.
It also works from a plain clone with the pixi toolchain (verified on this
machine with `test.yaml` / `sample.mojo` from the pinned commit):

```bash
export KERNEL_BENCHMARKS_ROOT=$MODULAR/max/kernels/benchmarks
CUDA_VISIBLE_DEVICES=1 pixi run --manifest-path <toolchain>/pixi.toml \
  /path/to/python3 $KERNEL_BENCHMARKS_ROOT/autotune/kbench.py \
  $KERNEL_BENCHMARKS_ROOT/autotune/test.yaml --output-dir kb_out [--skip-clock-check]
```

Requirements and gotchas found:

- Run it **under `pixi run`** (or an activated env). With only the pixi `bin`
  directory on `PATH`, `mojo` is found but every build fails silently
  (`failure_type: build`, empty stderr in `output.failures.json`).
- The Python needs `click pandas rich pyyaml numpy tabulate` (plotly only
  for `kplot`). The pixi env's own Python lacks pandas; point at another
  interpreter explicitly — putting the pixi env first on `PATH` shadows it.
- `kbench` locates `mojo` via `MODULAR_MOJO_MAX_DRIVER_PATH` or `PATH`.
- `internal_utils` (used by benchmarks for `arg_parse`, `get_defined_shape`,
  `update_bench_config_args`, `Mode`) ships precompiled in the nightly
  package (`lib/mojo/internal_utils.mojoc`), so `sample.mojo` builds outside
  the repo. `internal`: no stability promise.
- By default kbench builds each instance as a **shared library**
  (`mojo build --emit shared-lib`, a generated wrapper exporting
  `benchmark_entry()`, `-D KBENCH_USE_ENV_ARGS=True`) and loads it in-process;
  profiling or `--exec-prefix/--exec-suffix` switches to executables.
- It refuses to run when persistence mode is off or the GPU is at its software
  power cap; `--skip-clock-check` bypasses (numbers then carry clock noise).
- Outputs in `--output-dir`: `output.txt` (summary + bar chart), `output.csv`
  (Bench rows + `spec` + `kbench_filter` columns), `output.pkl` (paths to
  binaries, used by `kprofile`/`kplot`/`kdiff`), `output.failures.json`.
  Build time per instance (~3–4 s here) is reported separately.

## Writing a kbench-compatible benchmark

```mojo
from std.sys import get_defined_dtype, get_defined_int
from std.benchmark import Bench, BenchConfig, Bencher, BenchId, ThroughputMeasure, BenchMetric
from internal_utils import arg_parse, get_defined_shape, int_list_to_tuple, update_bench_config_args

def main() raises:
    comptime dtype = get_defined_dtype["dtype", .float16]()          # -D dtype=DType.float32
    comptime shape = int_list_to_tuple[get_defined_shape["shape", "1024x1024x1024"]()]()
    comptime BM = get_defined_int["BM", 64]()                        # tuning knob (comptime)
    var iters = arg_parse("iters", 10)                               # $iters runtime arg (--iters=...)
    var m = Bench(BenchConfig(max_iters=...))
    update_bench_config_args(m)       # applies kbench-provided config overrides
    ... m.bench_function(...) ...
    m.dump_report()
```

(Modular's `kernel-benchmarking.md` still shows `alias` in this snippet; use
`comptime`.) The same file runs standalone:
`mojo build -D dtype=DType.float32 -D shape=64x64x64 -D BM=128 bench.mojo -o b && ./b --iters=5`
(verified with `sample.mojo`).

## YAML

```yaml
name: my_gemm
file: $KERNEL_BENCHMARKS_ROOT/path/bench_gemm.mojo   # or a path relative to the yaml
rules:                      # optional filters over the expanded grid
  - BM<=128
params:
- dtype: DType.float32
  shape: [2048x2048x2048, 4096x4096x4096]
  BM: [64, 128]
  BN: [64, 128]
  $iters: [10]              # `$` = runtime argument, no rebuild
```

- Each spec (list item) expands to the Cartesian product of its values;
  compile-time params multiply build count — move what you can to `$` args.
- `--param name:value` overrides YAML values, `--filter name:value` selects,
  `--shapes file.yaml` separates problem shapes from tuning params,
  `-c/--cached` reuses binaries (does not detect source changes),
  `--build` / `--run-only` split stages, `sweep: true` runs all runtime
  points in one process (sweep-style benchmarks only).
- Autotuning = sweep the tuning params, then pick the best row per shape:
  `kprofile output.pkl` (see `README_kprofile.md`), or sort `output.csv` by
  `met (ms)` per `spec`. For A/B of two code versions use `kdiff` or
  `../scripts/bench_compare.py` on the CSVs.

> **Unverified:** `kprofile`, `kplot`, `kdiff`, `--shapes`, and `sweep: true`
> were read from source/docs, not run here.

## Without kbench

For a handful of variants, a `comptime for` over tuning values inside one
Mojo file with one `bench_function` per variant is simpler and avoids
per-variant builds (see `../../mojo-gpu-optimization/examples/*.mojo`, which
bench 3 variants each in one process). Use kbench when the grid is large,
when variants need different `-D` builds, or when results must be tracked
across commits.

## Sources

- `max/docs/kernel-benchmarking.md` — modular/modular @ d2c19f4acb126a0de9b2f555aad60716e4d422e7; https://github.com/modular/modular/blob/main/max/docs/kernel-benchmarking.md
- `max/kernels/benchmarks/autotune/{kbench.py,kbench_model.py,utils.py,sample.mojo,test.yaml,pyproject.toml,README_kprofile.md,README_kplot.md}` — same commit
- `Mojo/stdlib/std/benchmark/bencher.mojo` (`KBENCH_USE_ENV_ARGS`, `KBENCH_OUTFILE`) — same commit
- Verified run: kbench on `test.yaml` with the pixi nightly toolchain (Mojo 1.4.0.dev2026121718), miniconda Python 3.13, RTX 3090
