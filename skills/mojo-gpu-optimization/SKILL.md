---
name: mojo-gpu-optimization
description: Vendor-neutral performance optimization for Mojo GPU kernels (NVIDIA, AMD, Apple) - roofline and arithmetic intensity, memory coalescing, vectorized 16-byte loads (TileTensor.vectorize, simd_width_of), shared-memory tiling and bank-conflict padding, register tiling for matmul, occupancy (block size, registers, shared memory, occupancy query), warp shuffles and block.sum reductions, grid-stride loops, atomics contention (Float32 Atomic.fetch_add is a CAS loop), async copy portability, launch overhead and kernel fusion, pinned host buffers, streams and events, fp16/bf16 accumulation. Use when a Mojo kernel is slow, when asked to optimize, tile, coalesce, vectorize, fix bank conflicts, raise occupancy, speed up a reduction/transpose/GEMM, or reach a % of peak GB/s or GFLOP/s. Not for timing methodology (use mojo-kernel-benchmarking) or NVIDIA-only features such as tensor cores, TMA, Nsight (use mojo-nvidia-optimization).
license: Apache-2.0
compatibility: Mojo 1.4.0.dev2026121718 + MAX 27.1 nightly (needs the `max` package for max.gpu and layout). Measured on NVIDIA RTX 3090 (sm_86); AMD/Apple statements are from source and vendor docs, not run here.
metadata:
  version: "0.1.0"
  mojo-version: "1.4.0.dev2026121718"
  verified-on: "NVIDIA GeForce RTX 3090 (sm_86, driver 580.196.07)"
---

Portable techniques for making a *correct* Mojo GPU kernel fast. Builds on
[`mojo-gpu-fundamentals`](../../upstream/modular-skills/mojo-gpu-fundamentals/SKILL.md)
(kernel/launch/TileTensor/shared-memory basics) and
[`mojo-syntax`](../../upstream/modular-skills/mojo-syntax/SKILL.md) — pair with
both; nothing here restates them. How to *measure* lives in
[`mojo-kernel-benchmarking`](../mojo-kernel-benchmarking/SKILL.md). Vendor deep
dives (tensor cores/TMA/ncu, MFMA/LDS/rocprof, Metal) belong to
[`mojo-nvidia-optimization`](../mojo-nvidia-optimization/SKILL.md),
[`mojo-amd-optimization`](../mojo-amd-optimization/SKILL.md),
[`mojo-metal-optimization`](../mojo-metal-optimization/SKILL.md).

## When to use / when not to

- Use: a kernel already passes a correctness check and you need it faster;
  choosing tile sizes / block sizes; deciding whether a kernel is memory- or
  compute-bound; reductions, transposes, stencils, GEMM-like loops.
- Not for: writing the first version of a kernel (fundamentals), timing
  methodology (benchmarking skill), tensor-core / MMA / TMA programming
  (vendor skills), whole-model profiling on MAX (upstream `profile-model`).
- Before optimizing a standard op, check whether `max.kernels` already ships it
  (`linalg`, `nn`, `max.algorithm`) and benchmark against it.

## Decision guide

| Symptom / goal | Technique | Status | Reference |
|---|---|---|---|
| Don't know what "fast" means for this kernel | Count bytes + flops, compute arithmetic intensity, compare with roofline | native | [roofline-and-memory](references/roofline-and-memory.md) |
| Memory-bound, far below peak GB/s | Coalesce (consecutive threads → consecutive addresses), 16-byte vector loads, grid-stride loop | native | [roofline-and-memory](references/roofline-and-memory.md) |
| Access pattern is strided (transpose, column reads) | Stage tile in shared memory, read and write row-contiguous | native | [shared-memory-and-tiling](references/shared-memory-and-tiling.md) |
| Column access in shared memory | Pad row by one element (`row_major[T, T + 1]`) | native | [shared-memory-and-tiling](references/shared-memory-and-tiling.md) |
| GEMM-like, compute-bound, low GFLOP/s | Block tile in smem + per-thread register tile (e.g. 4x4) | native | [shared-memory-and-tiling](references/shared-memory-and-tiling.md) |
| Hide global→smem latency | `copy_from_async` / `async_copy` + `async_copy_wait_all` (real async on NVIDIA only) | native / internal | [shared-memory-and-tiling](references/shared-memory-and-tiling.md) |
| Reduction / softmax / norm | Register accumulate → `warp.sum` → `block.sum`; two passes instead of float atomics | native | [reductions-atomics-numerics](references/reductions-atomics-numerics.md) |
| Many threads `Atomic.fetch_add` on one Float32 | Privatize (per-warp/block partials) then reduce; never per-element float atomics | native | [reductions-atomics-numerics](references/reductions-atomics-numerics.md) |
| fp16/bf16 inputs | Load narrow, accumulate in fp32, cast once on store | native | [reductions-atomics-numerics](references/reductions-atomics-numerics.md) |
| Low occupancy suspected | Read registers/smem (`dump_kernel[..., _ptxas_info_verbose=True]`), query `occupancy_max_active_blocks_per_multiprocessor` | native / internal | [occupancy-launch-and-transfers](references/occupancy-launch-and-transfers.md) |
| Many tiny kernels, µs each | Fuse, or batch work per launch; launch cost ~µs | native | [occupancy-launch-and-transfers](references/occupancy-launch-and-transfers.md) |
| Host↔device copies dominate | Pinned `enqueue_create_host_buffer`, fewer larger copies, overlap via streams | native | [occupancy-launch-and-transfers](references/occupancy-launch-and-transfers.md) |
| Need tensor cores / TMA / MFMA | Vendor skill | — | `../mojo-nvidia-optimization`, `../mojo-amd-optimization` |

## Core patterns (all compiled and run here)

Memory-bound loop: grid sized to the machine, 16-byte vectors, register
accumulator (from [reduction_progression.mojo](examples/reduction_progression.mojo)):

```mojo
from std.sys import simd_width_of
from max.gpu.host.info import get_gpu_target
from max.gpu.primitives import block

comptime W = simd_width_of[dtype, target=get_gpu_target()]()  # 4 for f32 on sm_86

def reduce_block_sum(x: Input, partials: Partials):
    var xv = x.vectorize[W]()               # SIMD[dtype, W] elements
    comptime assert xv.flat_rank == 1        # re-assert on derived tensors
    var acc = SIMD[dtype, W](0)
    var i = global_idx.x
    while i < N // W:                        # grid-stride
        acc += rebind[SIMD[dtype, W]](xv[i])
        i += grid_dim.x * block_dim.x
    var s = block.sum[block_size=TPB, broadcast=False](acc.reduce_add())
    if thread_idx.x == 0:
        partials.unsafe_offset(block_idx.x)[] = s   # 2nd pass sums partials
```

Launch with `grid_dim = SMs * k` (SM count from
`ctx.device().multiprocessor_count()`), not
`ceildiv(N, TPB)`.

Bank-conflict-free shared tile (from
[transpose_smem_tiling.mojo](examples/transpose_smem_tiling.mojo)):

```mojo
var tile = stack_allocation[dtype, address_space=AddressSpace.shared](
    row_major[TILE, TILE + 1]()     # +1 column: column reads hit distinct banks
)
```

Register tile: see `mm_regtile` in [matmul_tiling.mojo](examples/matmul_tiling.mojo)
(`stack_allocation[dtype](row_major[TM, TN]()).fill(0)` is a per-thread
register array when indices are `comptime for` constants).

## Measured on RTX 3090 (sm_86)

Command: `CUDA_VISIBLE_DEVICES=1 pixi run mojo run skills/mojo-gpu-optimization/examples/<file>.mojo`.
Mojo 1.4.0.dev2026121718, clocks not locked (boost, persistence off),
`Bench` mean of 100 iterations. Datasheet peaks: 936 GB/s, 35.6 TFLOP/s FP32.

| Kernel | Variant | Time | Throughput |
|---|---|---|---|
| sum, 32 Mi f32 (128 MiB) | smem tree, 1 elem/thread | 0.468 ms | 287 GB/s |
| | grid-stride + vec4 + `warp.sum` | 0.157 ms | 858 GB/s (92% of peak) |
| | grid-stride + vec4 + `block.sum` | 0.156 ms | 858 GB/s |
| transpose 8192² f32 | naive (strided writes) | 1.875 ms | 286 GB/s |
| | smem 32x32, no padding | 0.685 ms | 783 GB/s |
| | smem 32x33 (padded) | 0.681 ms | 789 GB/s |
| SGEMM 2048³ | naive, 16x16 block | 7.24 ms | 2.37 TFLOP/s |
| | smem 32x32 tiles | 5.65 ms | 3.04 TFLOP/s |
| | smem 64x64 + 4x4 register tile | 1.345 ms | 12.8 TFLOP/s (36% of peak) |

Transpose kernel times were cross-checked with `nsys` (`cuda_gpu_kern_sum`
avg 1.869 / 0.686 / 0.681 ms). Padding barely moves the transpose because the
kernel stays DRAM-bound; the conflict count itself could not be read here
(`ncu` needs GPU performance-counter permission, `ERR_NVGPUCTRPERM`).

## Pitfalls (WRONG → CORRECT)

```mojo
# WRONG: per-element float atomic. On NVIDIA this lowers to an atom.cas loop
# (plus fence.sc.sys with the default ordering): ~3.6 us per contended op here.
_ = Atomic.fetch_add(total, x[i])
# CORRECT: reduce in registers/warp/block, write one partial per block,
# sum partials in a second launch (deterministic, too).

# WRONG: grid = ceildiv(N, TPB) with one element per thread for a streaming op
# CORRECT: grid = SMs * k, grid-stride loop, vectorize[W]() loads

# WRONG: helper / closure parameter typed bare `DeviceContext`
def launch(ctx: DeviceContext) raises {imm}: ...   # auto-parameterized: bencher_iter_custom rejects it
# CORRECT
def launch(ctx: DeviceContext[]) raises {imm}: ...

# WRONG: buffer last used before async work finished (raw pointer captured)
var total = tb.unsafe_ptr()      # tb may be destroyed after this line
# CORRECT: ctx.synchronize(); _ = tb^  after the last launch that uses it

# WRONG: fp16 sum accumulated in fp16
# CORRECT: acc: Float32 += x.cast[.float32](); store acc.cast[.float16]() once
```

- A benchmark with a working set ≤ L2 (6 MB on the 3090) reports more than
  DRAM peak (1.2 TB/s measured for saxpy on two 1 MiB buffers vs 834 GB/s on
  two 256 MiB buffers): size inputs well above L2.
- `async_copy` / `copy_from_async` is a synchronous load+store on AMD and
  Apple today (`TODO(KERN-1249)` in `max/gpu/memory/memory.mojo`); the code is
  portable, the overlap is not.
- `ctx.default_device_info.sm_count` and `get_gpu_info().sm_count` read the
  same compile-target table entry, not the device: both printed 72 ("A10") on
  the 82-SM RTX 3090. Size grids from `ctx.device().multiprocessor_count()`
  (a wrapper for `get_attribute(DeviceAttribute.MULTIPROCESSOR_COUNT)`; CUs on
  AMD). Other table fields (shared memory per SM) are per-arch values too.
- Static shared memory > 48 KB per block fails in ptxas on NVIDIA; use
  `external_memory` + `shared_mem_bytes=` at launch (verified at 96 KB). The
  CUDA backend lifts the dynamic cap itself; details in
  [mojo-nvidia-optimization](../mojo-nvidia-optimization/references/async-memory-tma.md).
- `warp.*` and `WARP_SIZE` follow the target: 32 on NVIDIA, RDNA and CDNA5
  (MI455X); 64 on CDNA2–4.
  Never hard-code 32; size per-warp scratch as `TPB // WARP_SIZE`.

## Verification workflow

1. **Correctness**: compare every variant against a CPU reference (float64 for
   sums, sampled float64 dot products for GEMM) and `raise` on mismatch.
2. **Benchmark**: `Bench` + `bencher_iter_custom` + `ThroughputMeasure`
   (see benchmarking skill); inputs far larger than L2.
3. **Roofline**: `../mojo-kernel-benchmarking/scripts/roofline.py --bytes ...
   --flops ... --time-ms ... --device rtx3090` → which roof, % reached.
4. **Inspect**: `dump_kernel[kernel, asm=True, _ptxas_info_verbose=True]()`
   for PTX, registers, smem; `nsys` for a kernel timeline; `ncu` (if counters
   are permitted) for coalescing/bank conflicts — see vendor skills.

## References

- [roofline-and-memory.md](references/roofline-and-memory.md) — roofline,
  arithmetic intensity, coalescing, vector width, caches, grid-stride.
- [shared-memory-and-tiling.md](references/shared-memory-and-tiling.md) —
  smem tiling, bank conflicts and padding, register tiling, async copy.
- [reductions-atomics-numerics.md](references/reductions-atomics-numerics.md)
  — warp/block primitives, reduction design, atomics cost, mixed precision.
- [occupancy-launch-and-transfers.md](references/occupancy-launch-and-transfers.md)
  — occupancy inputs and queries, divergence, launch overhead, fusion,
  pinned memory, streams/events.

## Related skills

- [`mojo-gpu-fundamentals`](../../upstream/modular-skills/mojo-gpu-fundamentals/SKILL.md), [`mojo-syntax`](../../upstream/modular-skills/mojo-syntax/SKILL.md) (upstream)
- [`mojo-kernel-benchmarking`](../mojo-kernel-benchmarking/SKILL.md) — timing, statistics, kbench
- [`mojo-nvidia-optimization`](../mojo-nvidia-optimization/SKILL.md), [`mojo-amd-optimization`](../mojo-amd-optimization/SKILL.md), [`mojo-metal-optimization`](../mojo-metal-optimization/SKILL.md)
- [`mojo-numerical-computing`](../mojo-numerical-computing/SKILL.md) — floating-point formats, tolerances, stable summation (owner)
- [`mojo-cpu-optimization`](../mojo-cpu-optimization/SKILL.md) — the CPU counterpart
- Upstream [`profile-model`](../../upstream/modular-skills/profile-model/SKILL.md) — profiling whole MAX models
