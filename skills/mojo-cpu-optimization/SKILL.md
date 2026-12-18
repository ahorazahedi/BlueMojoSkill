---
name: mojo-cpu-optimization
description: Make Mojo code fast on CPUs (x86 AVX2/AVX-512, ARM NEON). Covers SIMD widths and target feature queries (simd_width_of, CompilationTarget.has_avx512f), vectorize, parallelize/sync_parallelize (in max.algorithm, not std), tile, comptime unrolling, multiple accumulators, FMA and --fp-mode contraction, cache blocking and loop order for matmul, AoS vs SoA, alignment, prefetch, non-temporal stores, stack_allocation, bounds checks (-D ASSERT=none), hybrid P-core/E-core thread counts, false sharing, NUMA, --target-cpu / --emit asm, perf / VTune profiling. Use when a Mojo CPU loop is slow, does not vectorize, scales badly across cores, or when porting C/C++/Rust/NumPy hot loops to Mojo. Not for translating the code itself (use mojo-code-migration).
license: Apache-2.0
compatibility: Mojo 1.4.0.dev2026121718 nightly with the `max` package (parallelize lives in max.algorithm). Verified on Intel i5-13400 (AVX2, 6P+4E cores, Linux). AVX-512/NEON claims are from source and cross-compilation, not run.
metadata:
  version: "0.1.0"
  mojo-version: "1.4.0.dev2026121718"
  verified-on: "Intel Core i5-13400 (Raptor Lake, AVX2), Ubuntu Linux 6.8"
---

CPU performance correction layer for Mojo: what the compiler does and does
not do for you, where the parallel APIs moved, and measured effects of the
standard techniques. Pair with `mojo-syntax` for all syntax (closures,
`comptime`, pointers); this skill does not restate it.

## When to use / when not to

Use for: CPU hot loops, SIMD kernels, multi-core scaling, cache tuning,
reading generated asm, choosing build targets.

Not for: GPU kernels (`mojo-gpu-fundamentals`); benchmark methodology and
`std.benchmark` details (`../mojo-kernel-benchmarking/SKILL.md`); numeric
accuracy, compensated sums, NaN handling (`../mojo-numerical-computing/SKILL.md`).

## Decision guide

| Symptom / goal | Technique | Status | Reference |
|---|---|---|---|
| Plain loop is scalar in asm | Mojo does **not** auto-vectorize: use `SIMD`, `vectorize`, `unsafe_load[width=W]` | native | [compiler-and-profiling](references/compiler-and-profiling.md) |
| Need lane count / ISA branch | `simd_width_of[dt]()`, `CompilationTarget.has_avx2()/has_avx512f()/has_neon()` in `comptime if` | native | [simd-and-vectorize](references/simd-and-vectorize.md) |
| Reduction (dot, sum) slow | 4–8 independent SIMD accumulators via `comptime for` | native | [simd-and-vectorize](references/simd-and-vectorize.md) |
| Want FMA / want bit-exact `a*b+c` | `x.fma(y, z)`; `--fp-mode contract=off` disables implicit contraction | native | [simd-and-vectorize](references/simd-and-vectorize.md) |
| Strided / column access | reorder loops (i-k-j), SoA, pack/transpose | native | [memory-and-cache](references/memory-and-cache.md) |
| Working set ≫ cache | cache blocking + register tiling | native | [memory-and-cache](references/memory-and-cache.md) |
| Multi-core | `from max.algorithm import parallelize` | native (MAX pkg) | [parallelism-and-threads](references/parallelism-and-threads.md) |
| Hybrid Intel CPU scaling oddly | default workers = P-cores only; pin with `taskset` | native / external | [parallelism-and-threads](references/parallelism-and-threads.md) |
| Bounds checks in hot loop | `-D ASSERT=none`, `unsafe_get`, pointer access | native | [memory-and-cache](references/memory-and-cache.md) |
| Irregular access, big write-only output | `prefetch`, `unsafe_store[non_temporal=True]` | native | [memory-and-cache](references/memory-and-cache.md) |
| Binary crashes (SIGILL) on another machine | default target = build host; use `--target-cpu x86-64-v3` | native | [compiler-and-profiling](references/compiler-and-profiling.md) |
| Find out why it's slow | `--emit asm`, `scripts/asm_summary.sh`, `perf`, VTune/uProf | native / external | [compiler-and-profiling](references/compiler-and-profiling.md) |

## Core patterns

```mojo
from std.algorithm import vectorize            # stdlib: vectorize, tile, unswitch
from std.sys import simd_width_of, CompilationTarget
from max.algorithm import parallelize          # MAX package, NOT std.algorithm

comptime W = simd_width_of[DType.float32]()    # 8 on AVX2, 16 on AVX-512

def saxpy(a: Float32, x: List[Float32], mut y: List[Float32]):
    var xp = x.unsafe_ptr()
    var yp = y.unsafe_ptr()
    def body[width: Int](i: Int) {imm xp, imm yp, imm a}:
        yp.unsafe_store(i, xp.unsafe_load[width=width](i) * a + yp.unsafe_load[width=width](i))
    vectorize[W](len(y), body)                 # tail runs at width=1

# Reduction: independent accumulators, explicit loop (see examples/simd_dot_saxpy.mojo)
var acc = Array[SIMD[DType.float32, W], 4](fill=SIMD[DType.float32, W](0))
#   comptime for u in range(4): acc[u] = x.unsafe_load[width=W](i + u*W).fma(..., acc[u])

# Multi-core: each task writes disjoint output, accumulates locally
def row_block(t: Int) {imm ap, imm bp, imm cp}:
    ...
parallelize(row_block, num_tiles)              # workers = parallelism_level()
```

Compiled versions: `examples/simd_dot_saxpy.mojo`, `examples/matmul_blocked.mojo`.

## Pitfalls

| WRONG | CORRECT |
|---|---|
| `from std.algorithm import parallelize` (compile error) | `from max.algorithm import parallelize` (needs `max` package) |
| Expecting LLVM to vectorize a scalar `for` loop | Write SIMD explicitly; check asm for `ymm`/`zmm` packed ops |
| `vectorize[W, unroll_factor=4]` to speed up a sum | Unrolling keeps one dependency chain; use several accumulators |
| `CompilationTarget.has_avx512f()` as a runtime CPU check | It's the **compile target**; build per target or `--target-cpu` baseline |
| `has_avx512f()` free function | `CompilationTarget.has_avx512f()` static method |
| Assuming `--emit llvm` shows optimized IR | It is unoptimized; read `--emit asm` |
| Comparing Mojo vs C and expecting bitwise-equal FP | Mojo contracts `a*b+c` to FMA by default (`--fp-mode contract=fast`) |
| `parallelize` with all 16 logical CPUs on a 6P+4E chip "for speed" | Default 6 workers (P-cores) is usually faster for even static splits; measure |
| Per-thread accumulators in adjacent `List` slots updated in the loop | Local accumulator, store once; or pad slots to 64 B |
| `sync_parallelize` task raising to signal failure | Raises **abort the process**; return status via memory |
| Subnormal-sensitive math inside `parallelize` | Workers flush subnormals; see [numerical floating-point](../mojo-numerical-computing/references/floating-point.md) |
| `std.benchmark.run(f)` with defaults on a slow kernel | Default `max_runtime_secs=60`; prefer `Bench` / `QuickBench` with an explicit `BenchConfig` ([bench-api](../mojo-kernel-benchmarking/references/bench-api.md)) |

## Verification workflow

1. **Correctness**: compare every optimized variant to a naive reference on
   odd, tile-straddling sizes (e.g. `1000*W + 13`), raise on mismatch.
2. **Benchmark**: `Bench` or `QuickBench` ([bench-api](../mojo-kernel-benchmarking/references/bench-api.md); the
   examples here use the older CPU-only `run(...)`) with `keep(...)` on
   results; report GFLOP/s or GB/s and compare to the roofline. Methodology:
   [`mojo-kernel-benchmarking`](../mojo-kernel-benchmarking/SKILL.md).
3. **Inspect**: `scripts/asm_summary.sh --mojo "pixi run mojo" file.mojo`
   (counts `ymm`/`zmm`/FMA/gather); `--fp-mode contract=off` to compare.
4. **Profile**: `perf stat`/`perf record` (needs `perf_event_paranoid <= 2`),
   VTune or uProf; pin with `taskset` on hybrid CPUs.

Measured on i5-13400, Mojo 1.4.0.dev2026121718, `pixi run mojo run <example>`:
dot product 1 → 4 accumulators 16.4 → 42.7 GFLOP/s; 480³ matmul naive
2.4 GFLOP/s → i-k-j SIMD 40–47 → tiled + parallel (6 workers) 248–282 GFLOP/s
(range over two runs; the machine was shared).

## References

- [simd-and-vectorize.md](references/simd-and-vectorize.md) — target queries, `vectorize` overloads, loads/stores, accumulators, FMA/contraction, branchless select, unrolling.
- [parallelism-and-threads.md](references/parallelism-and-threads.md) — `max.algorithm` parallel APIs, P/E cores, denormal flushing in workers, false sharing, NUMA.
- [memory-and-cache.md](references/memory-and-cache.md) — loop order, AoS/SoA, cache blocking, alignment, stack allocation, prefetch, bounds checks.
- [compiler-and-profiling.md](references/compiler-and-profiling.md) — build flags, no auto-vectorization, inlining, reading asm, perf/VTune/uProf.
- `scripts/asm_summary.sh` — emit asm and count vector/FMA instructions (`--help`).

## Related skills

- `mojo-syntax` (upstream, `../../upstream/modular-skills/mojo-syntax/SKILL.md`) — all syntax; pair with this skill always.
- `../mojo-numerical-computing/SKILL.md` — accuracy, compensated/deterministic reductions, NaN/Inf, FTZ.
- `../mojo-kernel-benchmarking/SKILL.md` — `std.benchmark`, statistics, reporting.
- `mojo-gpu-fundamentals` (upstream) — GPU equivalents.
- `mojo-python-interop` (upstream) — validating against NumPy.
