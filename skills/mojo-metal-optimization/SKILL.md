---
name: mojo-metal-optimization
description: Apple silicon GPU (Metal) guidance for Mojo GPU kernels on M1, M2, M3, M4, M5 Macs. Covers which Apple GPUs and macOS/Xcode versions Mojo supports, apple-mN vs apple-mN-metal4 targets, what works and what does not on Metal (no float64, 32-bit-only atomics, relaxed atomics, no kernel asserts, no generic address space, synchronous async_copy), SIMD-group size 32 and simd_shuffle, 32 KiB threadgroup memory, unified memory and host-device copies, simdgroup_matrix MMA (M5 Metal 4 only via mma(), 8x8 on older chips), cross-compiling to Apple AIR on Linux to check kernels without a Mac, and profiling with Metal GPU capture (.gputrace), Xcode and Instruments Metal System Trace. Use when writing, porting, debugging or tuning Mojo GPU code for Apple GPUs, or making a CUDA/ROCm Mojo kernel also run on a Mac.
license: Apache-2.0
compatibility: Mojo 1.4.0.dev2026121718 + MAX 27.1 nightly (needs the max package). Running needs macOS 15+, Xcode 16+, Apple M1-M5 (Metal 4 targets need macOS 26+). Cross-compilation checks run on Linux.
metadata:
  version: "0.1.0"
  mojo-version: "1.4.0.dev2026121718"
  verified-on: "RTX 3090 host run + offline Apple AIR codegen on Linux; no Apple hardware"
---

Apple-GPU layer on top of portable Mojo GPU code. Pair with `mojo-syntax`
and `mojo-gpu-fundamentals` (APIs) and
[`mojo-gpu-optimization`](../mojo-gpu-optimization/SKILL.md) (portable
techniques). This skill covers only what differs on Apple GPUs. **Nothing
here was executed on a Mac**: Mojo-side claims come from
`modular/modular@d2c19f4a` source and changelogs and from cross-compiling to
Apple AIR with the pinned toolchain; hardware facts are Apple's.

## When to use / when not to

Use for: kernels that must run on a Mac GPU; "works on CUDA, fails or is
wrong on Metal"; deciding whether a feature exists on Apple; tuning tile
sizes for 32 KiB threadgroup memory; profiling on macOS.
Not for: CPU-side Apple silicon optimization (NEON, `vectorize`) — see
`mojo-cpu-optimization`; for Apple CPUs Mojo exposes only target queries
(`CompilationTarget.has_neon()`, `.has_neon_int8_dotprod()`,
`.has_neon_int8_matmul()`, `.is_apple_m1()`…`.is_apple_m6()`,
`.is_apple_silicon()` in `std.sys.info`) and no Apple AMX/SME API. Not for NVIDIA/AMD features (AMD: `mojo-amd-optimization`).

## Decision guide

| Symptom / goal | Technique | Status | Reference |
|---|---|---|---|
| Which chips / OS / Xcode / target string? | M1–M5 (+`apple-m6`), macOS 15+, Xcode 16+, `-metal4` needs macOS 26 | native | [support-matrix](references/support-matrix.md) |
| Kernel uses `Float64` | Accumulate in f32; Metal has no f64 (fails Metal IR verification) | unsupported | [support-matrix](references/support-matrix.md) |
| `Atomic` on Int64 / UInt64 fails to compile | Use 32-bit atomics or a two-pass reduction | unsupported | [kernels-on-apple](references/kernels-on-apple.md) |
| Results differ only on Apple near zero | f32 subnormals flush to zero (hardware behaviour) | native; not run on Apple hardware | [kernels-on-apple](references/kernels-on-apple.md) |
| OOB bug not caught on Apple | `assert` is compiled out on Apple GPUs; test index math on another backend | unsupported | [support-matrix](references/support-matrix.md) |
| Tile from NVIDIA/AMD overflows | 32 KiB threadgroup memory; smaller or f16 tiles | native | [kernels-on-apple](references/kernels-on-apple.md) |
| Need matrix cores | `mma()` 16×16×16 on `apple-m5-metal4`/`m6-metal4`; `_mma_apple_8x8` M1–M5 | native / internal | [kernels-on-apple](references/kernels-on-apple.md) |
| Copy overhead host↔device | Unified memory, but Mojo's copy semantics on Metal are undocumented: measure | native; copy cost unverified | [kernels-on-apple](references/kernels-on-apple.md) |
| Check a kernel builds for Apple without a Mac | `compile_info[k, target=get_gpu_target["apple-m4"]()]()` or `mojo build --emit air` | native | [profiling-and-verification](references/profiling-and-verification.md) |
| Profile on a Mac | `.gputrace` capture (`MTL_CAPTURE_ENABLED=1`), Xcode; Instruments Metal System Trace | internal / external; unverified (no Mac) | [profiling-and-verification](references/profiling-and-verification.md) |

## Core patterns

Compiled for apple-m1/m4/m5-metal4 and run on an RTX 3090:
[examples/metal_offline_codegen_check.mojo](examples/metal_offline_codegen_check.mojo).

```mojo
# Portable reduction: warp.sum -> simd_shuffle_xor, barrier -> threadgroup_barrier
comptime NUM_SIMDGROUPS = BLOCK // WARP_SIZE          # 32 lanes on Apple
var partial = stack_allocation[NUM_SIMDGROUPS, Float32, address_space=AddressSpace.shared]()
var s = warp.sum(v)                                    # Float32, never Float64
if lane_id() == 0:
    partial.unsafe_offset(thread_idx.x // WARP_SIZE)[] = s
barrier()
```

```mojo
# Offline Apple check (Linux is fine). The default .asm emission runs the Metal verifier.
from std.compile import compile_info
from max.gpu.host.info import get_gpu_target
var air = compile_info[kernel, target=get_gpu_target["apple-m4"]()]().asm
# "air.simd_shuffle_xor" in air, "air.wg.barrier" in air, "double" not in air
```

```mojo
# Host-side vendor checks
from max.gpu.host.info import default_accelerator
comptime if default_accelerator().is_apple_gpu(): ...   # compile time, host code
if ctx.api() == "metal": ...                             # run time
```

## Pitfalls

| WRONG | CORRECT |
|---|---|
| `var acc: Float64` in a kernel | `Float32` (+ compensated summation); f64 checks on the host. |
| `Atomic.fetch_add` on `Int64` counters | 32-bit counters, or per-block partials + second pass. |
| Relying on `Atomic` ordering for publication | Apple defaults to `relaxed`; add `barrier()` / explicit fences. |
| `syncwarp()` before reading another lane's threadgroup write | `barrier()` — Apple `syncwarp` has no memory fence. |
| `comptime if has_apple_gpu_accelerator():` (still in upstream `mojo-gpu-fundamentals`) | Removed; use the host checks above, `is_apple_gpu()` in kernels. See [breaking changes](../mojo-code-migration/references/breaking-changes.md). |
| Calling `mma()` unconditionally in a "portable" kernel | Only M5/M6 `-metal4`; gate and keep an FMA fallback for M1–M4. |
| `compile_info[..., emission_kind="llvm"]` as proof that it builds for Metal | Use the default `.asm` emission or `--emit air`; the llvm form skips the Metal verifier. |
| Tiles sized from an NVIDIA config (e.g. 64 KiB+ shared) | ≤ 32 KiB total threadgroup memory. |
| Expecting `async_copy` double-buffering to overlap on Apple | It is synchronous on Apple; overlap comes from multiple threadgroups in flight. |
| `print` left in a timed kernel | Remove it or `_set_metal_gpu_print_enabled(ctx, False)` (os_log overhead). |
| Sizing grids from `GPUInfo.sm_count` / `ctx.default_device_info` | Fixed base-chip table value (8/10); Pro/Max have more cores. Query `ctx.device().multiprocessor_count()`. |

## Verification workflow

1. **Correctness** on any GPU against a CPU reference (f32 tolerances that
   allow for flushed subnormals); assertions are off on Apple, so run the same
   kernel on NVIDIA/AMD or the CPU path with asserts at least once.
2. **Apple codegen offline** for every chip you claim: `compile_info` default
   emission (or `mojo build --target-accelerator apple-mN --emit air`) — this is
   where f64 and other Metal-illegal IR fail.
3. **On a Mac**: rerun correctness, warm up (first launch builds the
   metallib), time with `ctx.execution_time`/`bencher_iter_custom` with GPU
   print disabled, then capture a `.gputrace` or record Metal System Trace.
   Report chip + core count, macOS, Xcode with each measured number.

## References

- [references/support-matrix.md](references/support-matrix.md) — chips, OS/Xcode, targets, feature-by-feature status with evidence.
- [references/kernels-on-apple.md](references/kernels-on-apple.md) — execution-model mapping, threadgroup memory, SIMD-groups, numerics, unified memory, simdgroup MMA.
- [references/profiling-and-verification.md](references/profiling-and-verification.md) — offline AIR checks, `.gputrace` capture, Instruments, timing.

## Related skills

- [`mojo-gpu-optimization`](../mojo-gpu-optimization/SKILL.md) — portable GPU optimization (owner of tiling, coalescing, reductions).
- [`mojo-amd-optimization`](../mojo-amd-optimization/SKILL.md) — AMD counterpart; same offline-codegen approach.
- [`mojo-cpu-optimization`](../mojo-cpu-optimization/SKILL.md) — CPU-side NEON/vectorization on Apple silicon.
- `mojo-gpu-fundamentals`, `mojo-syntax` (upstream) — API and syntax.
