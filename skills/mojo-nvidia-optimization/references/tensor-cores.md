# Tensor cores per NVIDIA generation, and the Mojo APIs for them

Three API levels exist. Choose the highest one that fits.

| Level | API | Arch | Status |
|---|---|---|---|
| Library matmul | `linalg.matmul.vendor.blas.matmul` (cuBLAS/cuBLASLt), MAX kernel library `linalg.matmul.gpu` | any | internal (kernel library, not stable API) |
| Fragment API | `layout.tensor_core.TensorCore` (`load_a/load_b/load_c/mma_op/store_d`) | sm_80+ (`mma.sync`) | native, verified sm_86 |
| Async warpgroup | `layout.tensor_core_async.TensorCoreAsync` (`wgmma`, `commit_group`, `wait_group`) | sm_90a | native; unverified (needs H100) |
| Raw instructions | `max.gpu.compute.mma.{mma, ld_matrix, st_matrix, wgmma_async, WGMMADescriptor}`; `max.gpu.compute.arch.{mma_nvidia_sm100, tcgen05}` | per instr. | `mma`/`ld_matrix` native; `arch/*` internal ("should not be imported directly") |

## `mma.sync` (sm_80+) via `TensorCore`

```mojo
from layout import coord
from layout.tensor_core import TensorCore
var mma = TensorCore[DType.float32, DType.bfloat16, coord[16, 8, 16]]()  # [out_type, in_type, shape]
var a = mma.load_a(a_smem_16x16)        # local (1, 8) fragment
var b = mma.load_b(b_smem_16x8)         # local (4, 1) fragment
var c = acc.tile[1, 4](i, 0)            # your per-thread (1, 4) fp32 fragment
c.copy_from(mma.mma_op(a, b, c))        # mma_op returns a NEW local fragment
mma.store_d(c_gmem_16x8, c)             # scatter fragment to a 16x8 tile
```

Note the order: **output dtype first**, then input. NVIDIA shapes accepted by
`TensorCore`: fp32 in → `16x8x8` (runs as TF32), fp16/bf16 → `16x8x16`,
fp8 e4m3/e5m2 → `16x8x32` (asserts sm_89+/sm_90+; transposed-B fp8 loads
not supported). Accumulator: fp32 (or fp64). `transpose_b=True` reads B as
N×K. `load_a/load_b` here are per-element loads with `swizzle` required to
be `None` — they do **not** issue `ldmatrix`; for bank-conflict-free loads
use `max.gpu.compute.mma.ld_matrix[simd_width=..., transpose=...]` on a
swizzled shared tile and call `mma(d, a, b, c)` on raw SIMD fragments.

Raw `mma(d, a, b, c)` dispatches on `(a,b,c,d)` dtypes and SIMD widths
(see `compute/arch/mma_nvidia.mojo`): e.g. bf16 `(8,4,4,4)` →
`mma.sync.m16n8k16.row.col.bf16`; f16→f32 `(4,2,4,4)` → `m16n8k8`; tf32
`(4,2,4,4)` → `m16n8k8.tf32`; fp8 `(16,8,4,4)` → inline-asm `m16n8k32 .e4m3`.
The fp8 path is **not** arch-gated in `mma()`: on sm_86 it would fail in ptxas.

**Accumulator layout is the #1 performance bug.** The mojo-gpu-puzzles p33
pattern keeps a `[WM, WN]` local tile per thread and round-trips each MMA
through `load_c`/`store_d`. In our BF16 kernel that was 2048 floats per
thread → local-memory spills → **0.21 TFLOP/s**; keeping only the thread's
own fragments (`row_major[MT*NT, 4]`, 64 floats) gave **46 TFLOP/s** on the
same RTX 3090, same everything else (93 registers, no spills per `ptxas -v`).

## `wgmma` (sm_90a) — untested, requires H100

`TensorCoreAsync[c_type, a_type, b_type, mma_shape, a_swizzle=, b_swizzle=, transpose_b=]`
issues `wgmma.mma_async` for a 128-thread warpgroup (`max.gpu.WARPGROUP_SIZE`)
from **shared-memory descriptors** (`WGMMADescriptor`), so operand tiles must
be in the canonical swizzled layout TMA produces (`TensorMapSwizzle`). Order:
`warpgroup_fence` / `TensorCoreAsync.arrive()` → `wgmma(...)` →
`commit_group()` → `wait_group[N]()`. Unsupported shapes fail at compile
time (`_supported_mma_shape`). Reference kernels:
`max/kernels/src/linalg/matmul/gpu/sm90/` (`matmul_kernels.mojo`,
`matmul_kernel_persistent.mojo`, `tile_loader.mojo`, `tuning_configs.mojo`).

## `tcgen05` / UMMA (sm_100a) — internal, untested, requires B200

Blackwell datacenter MMA reads A/B from shared memory (descriptors
`MMASmemDescriptor`), accumulates in **Tensor Memory** (TMEM, 128 lanes ×
512 32-bit columns per CTA, allocated with `tcgen05_alloc`/`tcgen05_dealloc`,
moved with `tcgen05_ld`/`tcgen05_st`/`tcgen05_cp`), is issued by **one
thread**, and signals completion through an mbarrier (`mma_arrive`).
Instruction kinds: `UMMAKind.KIND_TF32 / KIND_F16 / KIND_F8F6F4 / KIND_I8 /
KIND_MXF8F6F4 / KIND_MXF4 / KIND_MXF4NVF4` (block-scaled FP8/FP6/FP4).
`cta_group=2` pairs two CTAs of a cluster. Everything lives in
`max.gpu.compute.arch` ("internal ... should not be imported directly");
prefer copying structure from `max/kernels/src/linalg/matmul/gpu/sm100/`
(`matmul.mojo`, `pipeline.mojo`, `block_scaled_matmul.mojo`) and the
`structured_kernels` package. Gate with `_has_blackwell_tcgen05()`, never
`_is_sm_100x_or_newer()` (true on sm_120 too). Consumer Blackwell (sm_120)
uses the `mma.sync` family, not tcgen05.

## Precision support summary

| Input dtype | sm_80/86 | sm_89 | sm_90a | sm_100a |
|---|---|---|---|---|
| fp16 / bf16 → fp32 | mma.sync | mma.sync | wgmma | tcgen05 |
| tf32 (fp32 storage) | mma.sync | mma.sync | wgmma | tcgen05 |
| fp8 e4m3/e5m2 | — | mma.sync k32 | wgmma | tcgen05 |
| fp6 / fp4, MX/NVFP4 block-scaled | — | — | — (sm_90 kernel lib dequantizes MXFP4, `mxfp4_matmul_sm90.mojo`) | tcgen05 `kind::mxf*` |
| int8 | hardware has it, but neither `mma()` nor `TensorCore` exposes it (inline asm only) | same | wgmma (`test_wgmma_int8_uint8_layouts.mojo`) | `KIND_I8` |

## Library comparison (cuBLAS)

`linalg.matmul.vendor.blas.matmul(ctx, C, A, B, c_row_major=True,
transpose_b=False)` takes `TileTensor`s and calls cuBLAS/cuBLASLt (looks for
`libcublas.so.12/13` under `/usr/local/cuda*/lib64`). Measured on RTX 3090,
BF16 in / FP32 out, 4096³, 20 back-to-back calls timed with
`perf_counter_ns`: **67 TFLOP/s** (our verified example kernel: 46.6). Use it
as the ceiling when tuning; status internal (kernel-library module).

## Sources

- https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma (mma.sync shapes/types, fp8 requires sm_89)
- https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions (wgmma, sm_90a)
- https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tensorcore-5th-generation-family-instructions (tcgen05, TMEM)
- https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html
- https://www.modular.com/blog/matrix-multiplication-on-nvidias-blackwell-part-1-introduction (and parts 2–4)
- modular/modular @ d2c19f4acb126a0de9b2f555aad60716e4d422e7:
  - `max/kernels/src/layout/tensor_core.mojo`, `tensor_core_async.mojo`
  - `max/mojo/max/gpu/compute/mma.mojo`, `compute/arch/mma_nvidia.mojo`, `compute/arch/mma_nvidia_sm100.mojo`, `compute/arch/tcgen05.mojo`
  - `max/kernels/src/linalg/matmul/vendor/blas.mojo`, `max/kernels/src/_cublas/cublas.mojo`
  - `max/kernels/src/linalg/matmul/gpu/{sm80,sm90,sm100}/`
- mojo-gpu-puzzles @ 04581bf9684c5a3f3a3ed25fee6ba2e9b5abc49c: `solutions/p33/p33.mojo` (accumulator anti-pattern)
- Measured with `examples/tensor_core_bf16_matmul.mojo` (see SKILL.md for command).
