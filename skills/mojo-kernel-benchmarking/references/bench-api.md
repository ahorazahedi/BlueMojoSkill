# `std.benchmark` and `max.benchmark` API (verified names)

All names below exist at the pinned commit and were compiled with Mojo
1.4.0.dev2026121718 unless marked.

## Imports

```mojo
from std.benchmark import (
    Bench, BenchConfig, Bencher, BenchId, BenchMetric, BenchmarkInfo,
    Format, Mode, ThroughputMeasure,          # bencher.mojo
    Report, Batch, Unit, run,                 # benchmark.mojo (older one-shot API)
    keep, black_box,                          # compiler.mojo
    clobber_memory,                           # memory.mojo
    QuickBench,                               # quick_bench.mojo
)
from max.benchmark import bencher_iter_custom, bench_multicontext   # GPU extensions
```

## `BenchConfig` (all fields public, set after construction too)

| Field | Default | Meaning |
|---|---|---|
| `out_file: Optional[Path]` | `None` | `dump_report()` also writes here (`-o FILE`) |
| `min_runtime_secs` | 0.0 | keep running batches until this much time is spent |
| `max_runtime_secs` | 1.0 | stop adding batches after this (must be > min) |
| `num_warmup_iters` | 10 | iterations run once, untimed for the report (one call) |
| `max_batch_size` | 0 | 0 = adaptive batch growth; N = every batch runs exactly N iterations |
| `max_iters` | 1000 | stop once total iterations would exceed this (after min_runtime) |
| `num_repetitions` | 1 | repeat the whole benchmark; one result row each (`-r N`) |
| `flush_denormals` | True | run the body with denormals flushed |
| `show_progress` | True | print `Running <name>` (`--no-progress` prints dots) |
| `format` | `Format.table` | printing format (`--format csv/tabular/table`) |
| `out_file_format` | `Format.csv` | file format for `dump_report()` |
| `verbose_timing` | False | add min/mean/max/duration columns (`--verbose`) |
| `verbose_metric_names` | True | metric header shows name + unit |

Batch policy (`_run_impl` in `benchmark.mojo`): with `max_batch_size=0`, the
first batch is `min(max_iters, 10 x warmup iterations)` and each next batch
grows at most 10x; the loop stops when the next batch would exceed
`max_iters` (once `min_runtime_secs` has elapsed) or `max_runtime_secs` is
reached. In practice the defaults often give **one or two batches**, so
`min`/`max` equal the mean. Set `max_batch_size` (e.g. 50) to get many
batches, or `min_runtime_secs` for a time budget.

CLI flags parsed by `BenchConfig()` / `Bench()` from `argv` (pass after the
file: `mojo run bench.mojo -r 5 -o out.csv`, a `--` separator also works):
`-o FILE`, `-r N`, `--format csv|tabular|table`, `--no-progress`, `--verbose`,
`-t` (test mode: each bench body runs once with `Bencher(1)`, nothing timed —
use it in CI to check benches still run). `-D KBENCH_USE_ENV_ARGS=True` makes
`KBENCH_OUTFILE` override `-o` (kbench driver mode).

## `Bench`

```mojo
var bench = Bench(BenchConfig(...))            # or Bench() for defaults
bench.bench_function(fn, BenchId("name", "input_id"), measures)   # fn: def(mut Bencher) raises
bench.bench_function(fn0, BenchId("name"))                         # fn0: def() raises -> b.iter(fn0)
bench.bench_function(fn, id, measures, fixed_iterations=100)       # skip adaptive batching
bench.bench_with_input(fn, id, input, measures)                    # fn: def(mut Bencher, T) [raises]
print(bench)                 # table in config.format
bench.dump_report()          # print + write out_file in out_file_format
bench.info_vec               # List[BenchmarkInfo]: .name, .result (Report), .measures
bench.check_mpirun()         # suffix out_file with the MPI rank (multi-process runs)
```

Row name is `func_name` or `func_name/input_id:<input_id>`.

## `Bencher` — what the timed region is

| Method | Times | Use |
|---|---|---|
| `iter(f)` | `perf_counter_ns` around `num_iters` calls of `f()` | CPU code |
| `iter_preproc(state, iter_fn, preproc_fn)` | only `iter_fn`, per call; `preproc_fn` resets state untimed | in-place algorithms (sort) |
| `iter_custom(f: def(Int) -> Int)` | whatever `f(num_iters)` returns, in ns | your own timer |
| `bencher_iter_custom(b, launch, ctx)` (max.benchmark) | `ctx.execution_time(launch, num_iters)` | GPU kernels |
| `bencher_iter_custom(b, launch_i, ctx)` with `launch_i: def(DeviceContext[], Int)` | `ctx.execution_time_iter` (gets the iteration index) | rotate buffers per iteration (cold-cache runs) |

`Bencher.iter_custom` does **not** accept a `DeviceContext` (the
`Bench` docstring example `b.iter_custom(kernel_launch, bench_ctx)` is stale:
"invalid call to 'iter_custom': unexpected argument").

`DeviceContext.execution_time` (legacy backend in this build): starts a
runtime timer, enqueues `num_iters` calls, stops the timer — the measured
span covers all enqueued GPU work between start and stop, so per-iteration
time = total / num_iters, launch gaps included. The HAL backend path in the
same file uses `synchronize()` + host monotonic clock.

> **Unverified:** whether `AsyncRT_DeviceContext_startTimer/stopTimer` use GPU
> events internally (closed runtime). Empirically Bench means matched `nsys`
> kernel averages within 0.3% for 0.7–1.9 ms kernels.

Closure rules (compile errors otherwise): give both closures a capture list
(`{imm}`), type the context as `DeviceContext[]` (bare `DeviceContext` in a
closure/helper signature is auto-parameterized and fails to match
`def(DeviceContext[target]) raises -> None`), and keep every captured buffer
alive until after the bench (`ctx.synchronize(); _ = buf^`).

## Metrics

```mojo
ThroughputMeasure(BenchMetric.bytes, nbytes)      # "DataMovement (GB/s)"
ThroughputMeasure(BenchMetric.flops, nflops)      # "Arithmetic (GFLOPS/s)"
ThroughputMeasure(BenchMetric.elements, n)        # "throughput (GElems/s)"
ThroughputMeasure(BenchMetric.theoretical_flops, n)
ThroughputMeasure("flops", n)                     # by name; raises if unknown
```

Rate = `value * 1e-9 / mean_seconds` (decimal giga, from the mean). `value`
is an `Int`: compute large counts in `Int` (`2 * M * N * K`), not `Int32`.
Custom metric: `BenchMetric(code, "name", "unit")` + pass your list as
`reference=` to the by-name constructor.

## `Report` (per row, `bench.info_vec[i].result`)

`mean(unit)`, `min(unit)`, `max(unit)`, `duration(unit)`, `iters()`,
`runs: List[Batch]` (each `Batch` has `duration`, `iterations`, `mean()`),
`warmup_duration`, `print()`, `print_full()`. Units: `Unit.ns`, `Unit.us`,
`Unit.ms`, `Unit.s` (strings `"ns"`... also accepted). **No median, no
stddev** — compute them from `runs` or from `-r N` CSV rows.

## Preventing the optimizer from deleting the work

| Helper | Effect |
|---|---|
| `keep(x)` | empty inline asm with a memory clobber that "uses" `x` |
| `black_box(x)` → ref | `keep` + return, inputs become opaque (no constant folding / hoisting) |
| `black_box(take=x)` → owned | same for owned values |
| `clobber_memory()` | compiler fence (single-thread `acquire_release`): pending stores are not elided/reordered across it |

Measured: a 64 Ki-element dot product benchmarked without them reported
0.016–0.024 ns per call (deleted); with `keep(dot(black_box(a), black_box(b)))`
61 µs. GPU kernels are not deleted this way (launches are side effects), but
CPU-side reference code is.

## Convenience APIs

- `QuickBench`: `var qb = QuickBench(); qb.run(fn, bench_id=BenchId("x"), measures=...); qb.dump_report()` — `run` keeps `fn`'s return value alive for you.
- `run(fn, num_warmup, max_iters, min_runtime_secs, max_runtime_secs) -> Report` — older single-function API, CPU only.
- `bench_multicontext(bench, fn, list_of_ctx, bench_id, measures)` — runs `fn(b, ctx, i)` on each `DeviceContext` in parallel host threads; records the **slowest** device (needs ≥ 2 contexts; not exercised here — one GPU allotted).

## Sources

- `Mojo/stdlib/std/benchmark/{__init__,bencher,benchmark,compiler,memory,quick_bench}.mojo` — modular/modular @ d2c19f4acb126a0de9b2f555aad60716e4d422e7
- `max/mojo/max/benchmark/bencher.mojo` (`bencher_iter_custom`, `bench_multicontext`) — same commit
- `max/mojo/max/_driver/max_license/device_context_dispatch/device_context.mojo` and `max/mojo/max/gpu/host/_legacy/device_context.mojo` (`execution_time`, `execution_time_iter`) — same commit
- Mojo stdlib docs, benchmark package — https://mojolang.org/docs/std/benchmark/
- Mojo GPU Puzzles, Puzzle 23 "Benchmarking in Mojo" — https://puzzles.modular.com/
- Measurements: `examples/cpu_bench_basics.mojo`, `examples/gpu_bench_iter_custom.mojo` (RTX 3090, Mojo 1.4.0.dev2026121718)
