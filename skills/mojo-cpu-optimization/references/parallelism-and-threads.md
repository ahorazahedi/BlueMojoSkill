# Multi-core: `parallelize`, worker count, hybrid cores, false sharing

## Where the APIs live (surprise)

`parallelize`, `sync_parallelize`, `parallelize_over_rows`, `elementwise`,
`map_reduce`, `sum`/`mean`/`variance` reductions and `parallel_memcpy` are in
the **MAX** package, not the stdlib:

```mojo
from max.algorithm import parallelize, sync_parallelize   # needs the `max` conda package
from std.algorithm import vectorize, tile, unswitch       # stdlib keeps these
```

`from std.algorithm import parallelize` fails: *package 'algorithm' does not
contain 'parallelize'* (verified). Status: `native` (public MAX API), but it
adds a dependency on `max` (the pixi env needs `max`, not only `mojo`).

| API | Signature (pinned source) | Notes |
|---|---|---|
| `parallelize(f, num_work_items)` | `f: def(Int) -> None` | chunks items **contiguously** over `parallelism_level()` workers |
| `parallelize(f, num_work_items, num_workers)` | same | explicit worker count |
| `sync_parallelize(f, num_work_items)` | `f: def(Int) raises -> None` | one task per item; an exception **aborts** the process, it does not propagate |
| `parallelize_over_rows(f, shape, axis, grain_size)` | `f: def(Int, Int)` (row range) | sizes workers by `grain_size` elements |
| `std.runtime.parallelism_level()` | `-> Int` | worker threads in the runtime |

All take an optional trailing `ctx: Optional[DeviceContext.CPU]`.
Closures capture with `{imm ...}` (mojo-syntax); writing through a captured
`MutPointer` from several tasks is allowed and is your responsibility.

## Hybrid P/E cores (Intel 12th–14th gen, Core Ultra)

Measured on the i5-13400 (6 P-cores with HT + 4 E-cores = 16 logical CPUs):

| Query | Value |
|---|---|
| `num_physical_cores()` | 10 |
| `num_logical_cores()` | 16 |
| `num_performance_cores()` | 6 |
| `parallelism_level()` | **6** |

So the Mojo runtime defaults to one worker per **performance** core; E-cores
and hyperthreads are idle unless you pass `num_workers`. That default is
usually right for compute-bound SIMD code: static, equal-sized chunks run at
the speed of the slowest worker, and an E-core is far slower than a P-core,
so adding E-cores to an evenly split loop can make it slower.

> **Unverified:** whether passing `num_workers > parallelism_level()`
> creates extra OS threads or only more tasks on the same pool. It runs
> correctly (tested with 16), but measure before relying on it.

Rules of thumb:

- For memory-bound loops (streaming, SAXPY on DRAM-sized arrays) more
  workers rarely help after a few cores saturate bandwidth.
- If you want E-cores to help, over-decompose (many more work items than
  workers, e.g. 4–8× ) so fast cores take more items — but note `parallelize`
  pre-assigns contiguous chunks per worker, so to get dynamic balancing use
  `sync_parallelize` with many small items instead.
- Pin for stable benchmarks: on Linux `taskset -c <P-core list>`. On this
  machine `/sys/devices/cpu_core/cpus` = `0-11`, `/sys/devices/cpu_atom/cpus`
  = `12-15`. Without pinning, the OS can migrate a thread to an E-core
  mid-benchmark (variance).

## Denormals are flushed inside parallel tasks

`sync_parallelize` runs every task with FTZ/DAZ set, so subnormal-heavy code
gives different results than serially. Details and the verified probe:
[numerical floating-point](../../mojo-numerical-computing/references/floating-point.md).

## False sharing

Two threads writing different variables in the same 64-byte cache line
ping-pong the line between cores. Patterns:

- Accumulate in a **local** variable inside the task, write the result once
  at the end (`examples/matmul_blocked.mojo`, the numerical skill's
  deterministic parallel sum). This removes false sharing without padding.
- If per-worker slots are written repeatedly, pad each slot to 64 bytes
  (e.g. `List[SIMD[DType.float64, 8]]`, one 64-byte vector per worker) or
  allocate with `Layout[..., alignment=.of_bytes[64]()]` (mojo-syntax).
- Partition **output** rows/columns, not the reduction dimension, so each
  task owns disjoint cache lines of the output.

## Work decomposition

- Give each work item enough work: `parallelize` overhead is a task
  dispatch; the MAX kernels use a grain of 32 768 elements
  (`_get_num_workers`) and a matmul minimum task size of 65 536
  (`get_min_task_size`). Below that, run serially.
- Combine with SIMD: parallelize the outer loop, `vectorize`/SIMD the inner
  unit-stride loop.
- Reductions: per-task partials + serial combine in fixed order gives
  bit-reproducible results independent of thread count (the numerical skill's
  `examples/stable_reductions.mojo`).

Measured (`examples/matmul_blocked.mojo`, 480³ f32, i5-13400, default 6
workers, two runs on a shared machine): i-k-j vectorized single thread
4.7–5.6 ms (40–47 GFLOP/s); register-tiled + `parallelize` over row tiles
0.78–0.89 ms (248–282 GFLOP/s).

## NUMA

Single-socket desktops (like the test machine: `lscpu` → 1 NUMA node) have
no NUMA effects. On multi-socket servers: first-touch places pages on the
node of the thread that first writes them, so initialize data in the same
parallel decomposition you compute with, or run one process per socket with
`numactl --cpunodebind=N --membind=N`. The MAX runtime has NUMA-aware CPU
`DeviceContext` dispatch (release notes v1.0.0b1).

> **Unverified:** behaviour on multi-socket hardware; not available here.

## Sources

- `max/mojo/max/algorithm/__init__.mojo`, `max/mojo/max/algorithm/backend/cpu/parallelize.mojo`,
  `Mojo/stdlib/std/runtime/__init__.mojo`, `Mojo/stdlib/std/sys/info.mojo`,
  `max/kernels/src/linalg/utils.mojo` at modular/modular@d2c19f4acb126a0de9b2f555aad60716e4d422e7
- `Mojo/docs/site/releases/v1.0.0b1.md` (parallelize in `max.algorithm`, CPU DeviceContext)
- Intel hybrid architecture overview: https://www.intel.com/content/www/us/en/developer/articles/technical/hybrid-architecture.html
- Intel Optimization Reference Manual (false sharing, denormals):
  https://www.intel.com/content/www/us/en/developer/articles/technical/intel64-and-ia32-architectures-optimization.html
- Linux sysfs hybrid PMU (`/sys/devices/cpu_core`, `/sys/devices/cpu_atom`): https://www.kernel.org/doc/html/latest/admin-guide/perf/index.html
- numactl(8): https://man7.org/linux/man-pages/man8/numactl.8.html
