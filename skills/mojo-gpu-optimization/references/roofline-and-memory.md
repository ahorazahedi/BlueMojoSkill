# Roofline, coalescing and vectorized global memory access

Most kernels written by hand are memory-bound. Decide that with arithmetic,
before touching the code.

## 1. Roofline in five lines

```text
bytes  = minimum bytes the kernel must move to/from DRAM (inputs read once + outputs written once)
flops  = useful floating-point ops (FMA = 2)
AI     = flops / bytes                         # arithmetic intensity, flop/byte
ridge  = peak_flops / peak_bandwidth           # RTX 3090: 35.6e12 / 936e9 ≈ 38 flop/byte
bound  = min(peak_flops, AI * peak_bandwidth)  # best achievable
```

`AI < ridge` → memory-bound: report GB/s and % of bandwidth peak.
`AI > ridge` → compute-bound: report GFLOP/s and % of compute peak.
`../../mojo-kernel-benchmarking/scripts/roofline.py` does this from a measured time.

| Kernel | AI (flop/byte) | Roof on RTX 3090 | Measured here |
|---|---|---|---|
| sum of f32 | 0.25 | memory | 858 GB/s = 92% of 936 |
| transpose | 0 | memory | 789 GB/s = 84% |
| saxpy | 2/12 ≈ 0.17 | memory | 834 GB/s = 89% |
| SGEMM 2048³ (ideal traffic) | 341 | compute | 12.8 TFLOP/s = 36% of 35.6 |

Use *minimum* traffic, not what your kernel happens to move — the point is to
see how much the implementation wastes. Datasheet peaks are optimistic: a
large device-to-device copy or the best streaming kernel you have is a more
honest bandwidth ceiling (~85–92% of datasheet on this card).

Status: technique only (`native` arithmetic); peaks cited from vendor docs.

## 2. Coalescing

A warp's (wavefront's) accesses are served in aligned segments (typically 32 B
sectors / 128 B lines on NVIDIA; AMD's guide states "typically 128 bytes").
Consecutive lanes must touch consecutive addresses.

- With TileTensor row-major `t[row, col]`, map the **fastest-varying thread
  index (`thread_idx.x`) to the last (column) index**.
- If one side of an operation is inherently strided (transpose, column
  gather), stage through shared memory so *both* global sides are coalesced
  (see [shared-memory-and-tiling.md](shared-memory-and-tiling.md)).
- Measured: naive transpose (coalesced reads, strided writes) 286 GB/s; tiled
  through shared memory 789 GB/s (2.8x), same arithmetic.

## 3. Vector width

```mojo
from std.sys import simd_width_of
from max.gpu.host.info import get_gpu_target
comptime W = simd_width_of[dtype, target=get_gpu_target()]()
var xv = x.vectorize[W]()            # 1-D; for 2-D use vectorize[1, W]()
comptime assert xv.flat_rank == 1
var v = rebind[SIMD[dtype, W]](xv[i])
```

- `simd_width_of` **must** be given the GPU target; without `target=` it
  returns the *host* CPU width (8 for float32 on this AVX2 host), which is
  wrong for a kernel. With the GPU target on sm_86: float32 → 4, float16 and
  bfloat16 → 8, i.e. 16 bytes — verified.
- 16-byte accesses need 16-byte alignment and a length divisible by `W`
  (`comptime assert N % W == 0` or a scalar tail loop).
- On raw pointers, pass `alignment=` (see `mojo-syntax` idiomatic rules) or
  the load may be split into scalars.

## 4. Grid-stride loops and grid sizing

For streaming kernels, launch `SMs * k` blocks (k ≈ 4–16) and loop:

```mojo
var i = global_idx.x
while i < n_vec:
    ...
    i += grid_dim.x * block_dim.x
```

Benefits: per-thread register accumulation (reductions), amortized index math
and block setup, one tuning knob independent of `N`. SM count:
`ctx.device().multiprocessor_count()` (82 on the 3090). `ctx.get_attribute(...)`
still works but warns (deprecated).

## 5. Caches distort measurements

- Working sets ≤ L2 (RTX 3090: 6 MB) stay cache-resident across benchmark
  iterations: saxpy on 2 x 1 MiB measured 1.2 TB/s, above DRAM peak.
- Immutable inputs (`ImmTileTensor`, `ImmPointer`) are loaded as invariant on
  GPU; don't read through them memory another
  thread rewrites in the same kernel (mojo-syntax "Origin system").

## Sources

- Williams, Waterman, Patterson, "Roofline: an insightful visual performance model", CACM 2009 — https://doi.org/10.1145/1498765.1498785
- NVIDIA Ampere GA102 GPU Architecture whitepaper (RTX 3090 bandwidth/FP32/L2) — https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.pdf
- NVIDIA CUDA C++ Best Practices Guide, "Coalesced Access to Global Memory" — https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/
- AMD HIP "Performance guidelines" (coalescing, 128-byte chunks) — https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/performance_guidelines.html
- Mojo GPU Puzzles, Puzzle 16 roofline, Puzzle 21 coalescing — https://puzzles.modular.com/
- `std/sys/info.mojo` (`simd_width_of`), `max/mojo/max/gpu/host/info.mojo` (`get_gpu_target`) — modular/modular @ d2c19f4acb126a0de9b2f555aad60716e4d422e7
- Measurements: `examples/reduction_progression.mojo`, `examples/transpose_smem_tiling.mojo`, `../mojo-kernel-benchmarking/examples/gpu_bench_iter_custom.mojo` (RTX 3090, Mojo 1.4.0.dev2026121718)
