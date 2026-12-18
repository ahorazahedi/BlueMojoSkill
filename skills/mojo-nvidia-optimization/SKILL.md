---
name: mojo-nvidia-optimization
description: NVIDIA-specific optimization of Mojo GPU kernels - arch detection and dispatch (sm_80/sm_86/sm_89 Ampere/Ada, sm_90a Hopper, sm_100a Blackwell, sm_120 RTX 50xx), tensor cores (mma.sync, ldmatrix, TensorCore, wgmma, tcgen05/TMEM/UMMA), BF16/FP16/TF32/FP8/FP4 support per arch, cp.async multi-stage pipelines, TMA + mbarrier, thread block clusters, distributed shared memory, warp specialization, setmaxnreg, dynamic shared memory over 48 KB, launch bounds, L2 cache hints, cross-compiling with --target-accelerator, cuBLAS comparison, and profiling Mojo binaries with Nsight Systems (nsys), Nsight Compute (ncu), NVTX and ptxas. Use when tuning a Mojo kernel for an NVIDIA GPU, using tensor cores from Mojo, writing Hopper/Blackwell code paths, or reading nsys/ncu output for Mojo kernels. Not for portable techniques such as coalescing, tiling, reductions (use mojo-gpu-optimization).
license: Apache-2.0
compatibility: Mojo 1.4.0.dev2026121718 + MAX 27.1 nightly (max package required for max.gpu and layout). Run-verified on RTX 3090 (sm_86); sm_90a/sm_100a only cross-compiled (PTX assembled with CUDA 12.9 ptxas). nsys/ncu from CUDA Toolkit.
metadata:
  version: "0.1.0"
  mojo-version: "1.4.0.dev2026121718"
  verified-on: "NVIDIA GeForce RTX 3090 (sm_86), driver 580.196.07, CUDA 12.4 tools"
---

NVIDIA-only correction layer for Mojo GPU performance work: which arch
features Mojo exposes, through which (often internal) APIs, and the traps
that cost 10–200x. Pair with `mojo-syntax` (current syntax: `def`,
`comptime`, `Pointer`) and `mojo-gpu-fundamentals` (kernels, `TileTensor`,
launches). Portable techniques (coalescing, smem tiling, bank conflicts,
reductions, occupancy basics) live in
[`mojo-gpu-optimization`](../mojo-gpu-optimization/SKILL.md).

## When to use / when not to

Use: tensor-core matmul/attention in Mojo on NVIDIA; deciding what runs on
sm_80 vs sm_90a vs sm_100a; async-copy pipelines; Hopper/Blackwell features;
nsys/ncu on a Mojo binary; comparing against cuBLAS.
Don't use: vendor-neutral kernel tuning (→ `mojo-gpu-optimization`), AMD or
Apple GPUs, MAX graph/model profiling (→ upstream `profile-model`).

## Decision guide

| Goal / symptom | Technique | Status | Reference |
|---|---|---|---|
| Which archs can I target / how to branch | `--target-accelerator`, `_is_sm_9x_or_newer()`, `_has_blackwell_tcgen05()` | native/internal | [architectures.md](references/architectures.md) |
| Write Hopper/Blackwell code without the GPU | `mojo build --target-accelerator sm_90a --emit asm` + `ptxas -v` | native + external | [architectures.md](references/architectures.md) |
| FP16/BF16/TF32 matmul on sm_80+ | `layout.tensor_core.TensorCore` (mma.sync) | native, verified | [tensor-cores.md](references/tensor-cores.md) |
| Bank conflicts in fragment loads | `ld_matrix` + swizzled smem | native | [tensor-cores.md](references/tensor-cores.md) |
| Global-load latency exposed in a K loop | `cp.async` N-stage ring, `async_copy_wait_group` | native, verified | [async-memory-tma.md](references/async-memory-tma.md) |
| Need > 48 KB shared memory | `external_memory` + `shared_mem_bytes=` | native, verified | [async-memory-tma.md](references/async-memory-tma.md) |
| H100 matmul | TMA + mbarrier + `TensorCoreAsync` (wgmma), warp specialization | native; unverified (needs H100) | [tensor-cores.md](references/tensor-cores.md), [async-memory-tma.md](references/async-memory-tma.md) |
| B200 matmul, FP8/FP4 block-scaled | tcgen05/TMEM (`max.gpu.compute.arch`) or copy `linalg/matmul/gpu/sm100` | internal; unverified (needs B200) | [tensor-cores.md](references/tensor-cores.md) |
| Cross-CTA data sharing | clusters, DSMEM (`max.gpu.primitives.cluster`) | native; unverified (needs sm_90) | [async-memory-tma.md](references/async-memory-tma.md) |
| Register spills / occupancy | `@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=...)`, `ptxas -v` | internal | [async-memory-tma.md](references/async-memory-tma.md) |
| "Is my kernel good?" | cuBLAS via `linalg.matmul.vendor.blas.matmul` | internal | [tensor-cores.md](references/tensor-cores.md) |
| Which kernel is slow / why | nsys kernel table, `@__name`, NVTX `Trace`, ncu | external | [profiling-nsight.md](references/profiling-nsight.md) |

## Core patterns (compiled on the pinned toolchain)

Tensor-core fragment loop with per-thread accumulators (from
[examples/tensor_core_bf16_matmul.mojo](examples/tensor_core_bf16_matmul.mojo)):

```mojo
from layout import coord, row_major, stack_allocation
from layout.tensor_core import TensorCore
var mma = TensorCore[DType.float32, DType.bfloat16, coord[16, 8, 16]]()  # [out, in, shape]
var acc = stack_allocation[DType.float32, address_space=.local](
    row_major[MT * NT, 4]()).fill(0)            # 4 fp32 regs per 16x8 tile
comptime for mi in range(MT):
    var a = mma.load_a(a_warp.tile[16, 16](mi, kk))
    comptime for ni in range(NT):
        var b = mma.load_b(b_warp.tile[16, 8](kk, ni))
        var c = acc.tile[1, 4](mi * NT + ni, 0)
        c.copy_from(mma.mma_op(a, b, c))
```

cp.async stage ring (NVIDIA-only overlap; same code is synchronous elsewhere):

```mojo
from max.gpu.memory import async_copy_commit_group, async_copy_wait_group
from layout.tile_io import copy_dram_to_sram_async
copy_dram_to_sram_async[thread_layout=row_major[64, 4](), num_threads=256](
    a_smem.tile[BM, BK](stage, 0).vectorize[1, 8](),   # 8 x bf16 = 16 B
    A.tile[BM, BK](block_idx.y, k).vectorize[1, 8]())
async_copy_commit_group()                      # one group per stage, empty ones at the tail
async_copy_wait_group(Int32(STAGES - 1))       # then barrier() before reading
```

Arch gate inside a kernel (from [examples/arch_dispatch.mojo](examples/arch_dispatch.mojo)):

```mojo
from std.sys.info import CompilationTarget, _is_sm_9x_or_newer
comptime tgt = CompilationTarget.current()
comptime if tgt._has_blackwell_tcgen05():   # sm_100/101/103/107 only
    ...
elif _is_sm_9x_or_newer():                  # Hopper (and sm_12x if not caught above)
    ...
elif tgt._is_sm_8x():                       # sm_80/86/89
    ...
```

## Pitfalls (WRONG → CORRECT)

| WRONG | CORRECT |
|---|---|
| Per-thread `[WM, WN]` local accumulator + `load_c`/`store_d` every MMA (puzzle p33 pattern): spills to local memory, orders of magnitude slower | Only the thread's fragments, `row_major[MT*NT, 4]`, fed straight to `mma_op` (as in `examples/tensor_core_bf16_matmul.mojo`, 46.6 TFLOP/s in the table below) |
| `TensorCore[in_type, out_type, ...]` | `TensorCore[out_type, in_type, shape]` |
| `is_nvidia_gpu["sm_90"]()` to detect H100 | H100/B200 targets compile as `sm_90a`/`sm_100a`; use `_is_sm_9x()` / `_is_sm_100x()` or the `a` string |
| `_is_sm_100x_or_newer()` to gate tcgen05 | `CompilationTarget.current()._has_blackwell_tcgen05()` (the former is true on sm_120/121) |
| `get_gpu_info().sm_count` / `ctx.default_device_info.sm_count` (same table) for grid sizing | `ctx.device().multiprocessor_count()` (3090 resolves to the "A10" table entry: 72 vs 82 SMs) |
| `ctx.name()`, `ctx.arch_name()`, `ctx.get_attribute()` | `ctx.device().get_name()`, `.get_arch()`, `.get_attribute()` (old ones deprecated) |
| 4-stage 128x128x32 BF16 ring in static smem (64 KB) | static smem ≤ 48 KB (ptxas error); use `external_memory` + `shared_mem_bytes=` |
| `func_attribute=FuncAttribute.PREFERRED_SHARED_MEMORY_CARVEOUT(..)` | Not supported (raises); the dynamic-smem cap is lifted automatically |
| `TensorCore[..., float8_e4m3fn]` / fp8 `mma()` on sm_80/86 | fp8 mma needs sm_89+; on sm_86 convert to bf16 |
| Skipping the empty `async_copy_commit_group()` at the pipeline tail | keep one commit per iteration so `wait_group(STAGES-1)` stays correct |
| TMA kernel argument without metadata | `@__llvm_arg_metadata(tma, `nvvm.grid_constant`)` on the kernel |
| Profiling `mojo run` | `mojo build` then profile the binary; name kernels with `@__name(t"...")` |
| `with Trace[...]("x"):` and expecting NVTX | build with `-D MODULAR_ENABLE_GPU_PROFILING=1` |

## Verification workflow

1. **Correctness**: compare to an fp32 CPU reference on the *same rounded
   inputs* (both examples raise on mismatch; BF16→FP32 max rel. err 1e-6).
2. **Static check**: `scripts/nv_kernel_tool.sh ptx sm_86 file.mojo` —
   registers, spills, smem per kernel; repeat with `sm_90a`/`sm_100a` for
   code you cannot run.
3. **Benchmark**: warm up, time N back-to-back launches, one sync; compare
   to cuBLAS. Measured here (RTX 3090, GPU 2, BF16 in/FP32 out, 4096³):

   | Kernel | TFLOP/s |
   |---|---|
   | example, 1 stage (no overlap) | 41.9 |
   | example, 3-stage cp.async | 46.6 |
   | cuBLAS (`linalg.matmul.vendor.blas.matmul`) | 67.1 |

   Command: `CUDA_VISIBLE_DEVICES=2 pixi run mojo run skills/mojo-nvidia-optimization/examples/tensor_core_bf16_matmul.mojo`.
   Remaining gap: no `ldmatrix`/swizzle (scalar fragment loads → smem bank
   conflicts), single output-tile per CTA, BK=32.
4. **Profile**: `scripts/nv_kernel_tool.sh nsys file.mojo` for the kernel
   table; `... ncu <regex> file.mojo` for the why (needs counter permission).

## References

- [references/architectures.md](references/architectures.md) — supported sm list, CLI→arch mapping, detection predicates, cross-compiling, per-arch feature and smem table.
- [references/tensor-cores.md](references/tensor-cores.md) — `TensorCore`/`mma`/`ld_matrix` (sm_80+), `TensorCoreAsync` wgmma (sm_90a), tcgen05/TMEM/UMMA (sm_100a), precision matrix, cuBLAS path.
- [references/async-memory-tma.md](references/async-memory-tma.md) — cp.async pipelines, dynamic smem, cache/L2 hints, launch bounds, TMA + mbarrier, clusters/DSMEM, warp specialization, PDL.
- [references/profiling-nsight.md](references/profiling-nsight.md) — nsys/ncu on Mojo binaries, kernel naming, NVTX via `Trace`, ptxas checks, ncu permissions.

Examples: [tensor_core_bf16_matmul.mojo](examples/tensor_core_bf16_matmul.mojo) (verified),
[arch_dispatch.mojo](examples/arch_dispatch.mojo) (verified; Hopper/Blackwell paths cross-compiled).
Script: [scripts/nv_kernel_tool.sh](scripts/nv_kernel_tool.sh) (`nsys`, `ncu`, `ptx` subcommands; `--help`).

## Related skills

- `mojo-syntax`, `mojo-gpu-fundamentals` (upstream) — language and GPU basics.
- [`mojo-gpu-optimization`](../mojo-gpu-optimization/SKILL.md) — portable GPU optimization (owner of coalescing, tiling, reductions, occupancy).
- `profile-model` (upstream) — profiling MAX models and servers with nsys/ncu.
