---
name: mojo-kernel-benchmarking
description: Correctly benchmark Mojo kernels and functions on CPU and GPU with std.benchmark (Bench, BenchConfig, Bencher, BenchId, BenchMetric, ThroughputMeasure, Report, keep, black_box, clobber_memory, QuickBench) and max.benchmark (bencher_iter_custom, bench_multicontext); GPU timing and synchronization, warmup, first-launch module load, L2-resident working sets, clock locking and thermal/power variance, batches vs iterations, median/min statistics, CSV/markdown output (-o, -r, --format, --verbose), comparing runs, roofline / percent-of-peak, kbench YAML sweeps and autotuning outside Bazel, nsys cross-checks. Use when asked to benchmark, time, measure GB/s or GFLOP/s, compare two kernel versions, autotune parameters, or when benchmark numbers look impossible (zero time, above peak bandwidth, noisy). Not for making the code faster (use mojo-gpu-optimization or mojo-cpu-optimization).
license: Apache-2.0
compatibility: Mojo 1.4.0.dev2026121718 + MAX 27.1 nightly (max.benchmark needs the `max` package). GPU parts verified on NVIDIA RTX 3090 (sm_86); kbench verified with the pixi toolchain plus a Python 3 that has click, pandas, rich, pyyaml, numpy, tabulate.
metadata:
  version: "0.1.0"
  mojo-version: "1.4.0.dev2026121718"
  verified-on: "NVIDIA GeForce RTX 3090 (sm_86, driver 580.196.07); x86-64 AVX2 host"
---

How to get kernel timings you can trust in Mojo. Pair with
[`mojo-syntax`](../../upstream/modular-skills/mojo-syntax/SKILL.md) and
[`mojo-gpu-fundamentals`](../../upstream/modular-skills/mojo-gpu-fundamentals/SKILL.md)
(its "Benchmarking GPU kernels" block sketches the Bench call but does not
compile as written: the launch closure must take `DeviceContext[]`, not bare
`DeviceContext`; use [bench-api](references/bench-api.md) and
[`examples/gpu_bench_iter_custom.mojo`](examples/gpu_bench_iter_custom.mojo)). *What* to optimize lives in
[`mojo-gpu-optimization`](../mojo-gpu-optimization/SKILL.md). Model-level
serving benchmarks (`max benchmark`) and model profiling are upstream
[`benchmark-model`](../../upstream/modular-skills/benchmark-model/SKILL.md) /
[`profile-model`](../../upstream/modular-skills/profile-model/SKILL.md).

## When to use / when not to

- Use: timing a Mojo function or GPU kernel, A/B-comparing two versions,
  reporting GB/s / GFLOP/s / % of peak, sweeping tile sizes, using kbench.
- Not for: end-to-end model latency/throughput (upstream `benchmark-model`),
  hardware-counter analysis (vendor optimization skills, `ncu`/`rocprofv3`).

## Decision guide

| Goal | Tool | Status | Reference |
|---|---|---|---|
| Time a CPU function | `Bench.bench_function` + `Bencher.iter` (+ `keep`/`black_box`) | native | [bench-api](references/bench-api.md) |
| Quick one-liner | `QuickBench().run(fn, bench_id=...)` | native | [bench-api](references/bench-api.md) |
| Time a GPU kernel | `bencher_iter_custom(b, launch, ctx)` (from `max.benchmark`) | native | [bench-api](references/bench-api.md) |
| Report GB/s, GFLOP/s, elems/s | `ThroughputMeasure(BenchMetric.bytes / .flops / .elements, count)` | native | [bench-api](references/bench-api.md) |
| CSV / markdown output | `-o file.csv`, `--format csv/tabular/table`, `dump_report()` | native | [bench-api](references/bench-api.md) |
| Robust statistics | `-r N` repetitions → median across rows; `max_batch_size` for per-batch min/max | native | [gpu-timing-methodology](references/gpu-timing-methodology.md) |
| A/B compare two CSVs | `scripts/bench_compare.py base.csv new.csv` | external (python) | — |
| % of peak / roofline | `scripts/roofline.py --bytes --flops --time-ms --device rtx3090` | external (python) | [gpu-timing-methodology](references/gpu-timing-methodology.md) |
| Cross-check kernel time | `nsys profile` + `nsys stats --report cuda_gpu_kern_sum` | external | [gpu-timing-methodology](references/gpu-timing-methodology.md) |
| Parameter sweep / autotune | kbench YAML (`-D` comptime params, `$x` runtime args) | external (python) | [kbench-autotuning](references/kbench-autotuning.md) |
| Same bench on several GPUs | `bench_multicontext` (reports the slowest device) | native | [bench-api](references/bench-api.md) |

## Core pattern (GPU, compiled and run here)

```mojo
from std.benchmark import Bench, BenchConfig, Bencher, BenchId, BenchMetric, ThroughputMeasure
from max.benchmark import bencher_iter_custom

var bench = Bench(BenchConfig(max_iters=1000, max_batch_size=50, num_warmup_iters=20))

@inline(.always)
def launch(ctx: DeviceContext[]) raises {imm}:      # DeviceContext[] - not bare DeviceContext
    ctx.enqueue_function[kernel](x, y, grid_dim=G, block_dim=B)

@inline(.always)
def bench_fn(mut b: Bencher) raises {imm}:
    bencher_iter_custom(b, launch, ctx)             # times num_iters launches, syncs at the end

bench.bench_function(bench_fn, BenchId("saxpy", "256MiB"),
                     [ThroughputMeasure(BenchMetric.bytes, 3 * n * 4)])
print(bench)            # markdown table; bench.dump_report() also writes -o FILE as CSV
```

Allocate buffers, initialize, launch once and **check correctness before**
creating the bench closure; never allocate or copy inside `launch`.
Full files: [gpu_bench_iter_custom.mojo](examples/gpu_bench_iter_custom.mojo),
[cpu_bench_basics.mojo](examples/cpu_bench_basics.mojo).

## Measured pitfalls (RTX 3090, Mojo 1.4.0.dev2026121718)

| Pitfall | Measured |
|---|---|
| Result unused → code deleted (CPU) | 0.024 ns "per dot product" without `keep`; 61.8 µs with `keep` + `black_box` |
| First launch includes module load | saxpy 1 MiB: 96 µs first vs 7 µs second launch (+sync) |
| Working set fits in L2 (6 MB) | 1.2 TB/s reported vs 0.83 TB/s for 256 MiB buffers (datasheet DRAM 936 GB/s) |
| One batch → min = mean = max | `BenchConfig(max_iters=10_000)` ran **1 batch** of 1000 iterations (first batch is capped at 10x the warmup count, the next would exceed `max_iters`); `max_batch_size=50` → 20 batches |
| Run-to-run noise on an unpinned CPU | same CPU bench differed by 4% between two runs |

Commands: `CUDA_VISIBLE_DEVICES=1 pixi run mojo run skills/mojo-kernel-benchmarking/examples/<file>.mojo`.

## Pitfalls (WRONG → CORRECT)

```mojo
# WRONG: b.iter_custom(launch, ctx)  -- Bencher.iter_custom takes def(Int) -> Int
# (the std docstring still shows this form; it does not compile)
# CORRECT: bencher_iter_custom(b, launch, ctx)   # from max.benchmark

# WRONG: timing with perf_counter_ns around enqueue_function (async: measures enqueue only)
# CORRECT: bencher_iter_custom / ctx.execution_time(fn, n) - both synchronize

# WRONG: DeviceContext() + buffer allocation inside the bench function (redone
# for every batch); CORRECT: one ctx and buffers in main, captured by the closure

# WRONG: _ = f(x) in the timed body       # may be dead-code eliminated
# CORRECT: keep(f(black_box(x)))

# WRONG: reporting Bench "met (ms)" of a 2 MB working set as DRAM bandwidth
# CORRECT: inputs >> L2, or report it explicitly as cache bandwidth
```

- `Report` has `mean`, `min`, `max`, `duration`, `iters` — **no median or
  stddev**. min/max are over *batch means*. For a median, run with `-r N`
  (one CSV row per repetition) and take the median (`bench_compare.py` does).
- `ThroughputMeasure.compute` is `value * 1e-9 / mean_seconds`: GB/s and
  GFLOP/s are decimal (1e9), computed from the **mean**.
- `kbench` refuses to run unless persistence mode is on and the GPU is not at
  its software power cap; `--skip-clock-check` bypasses that (and then your
  numbers carry clock noise — say so).

## Verification workflow

1. Correctness first: reference implementation, `raise` on mismatch.
2. Warm up (Bench does `num_warmup_iters`; also launch once yourself).
3. Benchmark with inputs > L2, several batches, `-r 5` or more for A/B.
4. Compare: `scripts/bench_compare.py base.csv new.csv --threshold 0.03`.
5. Convert to % of peak: `scripts/roofline.py`.
6. Cross-check one result with `nsys` (`cuda_gpu_kern_sum`): Bench means for
   the transpose example matched nsys kernel averages within 0.3%.
7. Record hardware, driver, toolchain, clock state and the exact command.

## References

- [bench-api.md](references/bench-api.md) — every `std.benchmark` /
  `max.benchmark` symbol, config fields, CLI flags, output formats.
- [gpu-timing-methodology.md](references/gpu-timing-methodology.md) — what
  is timed, sync, warmup, caches, clocks/power, statistics, nsys, vendor
  library comparisons, roofline.
- [kbench-autotuning.md](references/kbench-autotuning.md) — kbench YAML,
  `-D`/`$` params, running it outside Bazel (verified), output files.

## Related skills

- [`mojo-gpu-optimization`](../mojo-gpu-optimization/SKILL.md) — what to change once you can measure
- [`mojo-gpu-fundamentals`](../../upstream/modular-skills/mojo-gpu-fundamentals/SKILL.md), [`mojo-syntax`](../../upstream/modular-skills/mojo-syntax/SKILL.md)
- [`mojo-nvidia-optimization`](../mojo-nvidia-optimization/SKILL.md) (Nsight: `references/profiling-nsight.md`), [`mojo-amd-optimization`](../mojo-amd-optimization/SKILL.md) (rocprofv3) — hardware counters
- [`mojo-cpu-optimization`](../mojo-cpu-optimization/SKILL.md) — what to change in CPU code once measured
- Upstream [`benchmark-model`](../../upstream/modular-skills/benchmark-model/SKILL.md), [`profile-model`](../../upstream/modular-skills/profile-model/SKILL.md)
