---
name: mojo-amd-optimization
description: AMD-specific performance guidance for Mojo GPU kernels on AMD Instinct (MI250X, MI300X, MI325X, MI300A, MI355X, gfx90a/gfx942/gfx950) and Radeon RDNA2-4 GPUs. Covers which AMD GPUs Mojo supports, wavefront 64 vs 32 (WARP_SIZE), MFMA/WMMA matrix cores through mma(), fp8 fnuz vs OCP, LDS size and bank conflicts, AMD buffer loads (AMDBufferResource), async LDS DMA, s_waitcnt, schedule_barrier/sched_group_barrier, s_setprio, VGPR/AGPR occupancy and waves-per-eu, XCD chiplet swizzling, HBM, cross-compiling and reading AMDGCN ISA without an AMD GPU, rocprofv3 and rocprof-compute (Omniperf) on Mojo binaries, and porting HIP kernels to Mojo. Use when writing, tuning, porting or reviewing Mojo kernels for ROCm/HIP targets.
license: Apache-2.0
compatibility: Mojo 1.4.0.dev2026121718 + MAX 27.1 nightly (needs the max package). Cross-compilation checks run on any Linux host; running on AMD needs ROCm/AMD driver 6.3.3+ (7.0+ for MI355X).
metadata:
  version: "0.1.0"
  mojo-version: "1.4.0.dev2026121718"
  verified-on: "RTX 3090 host run + offline codegen for gfx942/gfx950/gfx1100; no AMD hardware"
---

AMD-specific layer on top of portable Mojo GPU code. Pair with `mojo-syntax`
and `mojo-gpu-fundamentals` (APIs) and
[`mojo-gpu-optimization`](../mojo-gpu-optimization/SKILL.md) (portable
techniques: coalescing, tiling, swizzles, reductions, roofline). This skill
only covers what changes on AMD. **Nothing here was executed on AMD
hardware**: Mojo-side claims come from source at `modular/modular@d2c19f4a`
and from cross-compiling to AMDGCN with the pinned toolchain; hardware numbers
are AMD's.

## When to use / when not to

Use for: kernels that will run on MI300X/MI325X/MI355X/MI250X or Radeon;
porting HIP/CK/Triton-on-ROCm kernels; explaining an AMD-only slowdown or
compile error (`only supported on AMD CDNA GPUs`, `requires CDNA4 or newer`).
Not for: generic GPU tuning (`mojo-gpu-optimization`), NVIDIA features (TMA,
WGMMA, clusters, `named_barrier` — all compile-time errors on AMD), MAX model
serving profiling (upstream `profile-model`).

## Decision guide

| Symptom / goal | Technique | Status | Reference |
|---|---|---|---|
| Is my GPU supported, which `--target-accelerator`? | gfx90a, gfx942 (MI300X/MI325X), `mi300a`, gfx950, gfx1250, gfx1030–gfx1201 | native | [support-matrix](references/support-matrix.md) |
| Kernel assumes 32 lanes | Use `WARP_SIZE`: 64 on CDNA2–4, 32 on RDNA and CDNA5 | native | [support-matrix](references/support-matrix.md) |
| Need matrix cores | `mma(d,a,b,c)`; shape chosen by fragment lengths | native | [matrix-cores](references/matrix-cores.md) |
| fp8 numerics wrong across MI300X / MI355X | `get_amd_fp8_dtype()` in device code (fnuz vs OCP) | native | [matrix-cores](references/matrix-cores.md) |
| Tail-guard branches, 32-bit offsets | `AMDBufferResource` loads (OOB lanes read 0) | native, AMD-only | [memory-and-sync](references/memory-and-sync.md) |
| NVIDIA-style `async_copy` pipeline shows no overlap | It is synchronous on AMD; use LDS DMA (`load_to_lds`) + `async_mark`/`wait_async_mark`, or register prefetch | native, low-level | [memory-and-sync](references/memory-and-sync.md) |
| LDS bank conflicts | XOR swizzle sized for 32×4 B banks; measure in rocprof-compute | native | [memory-and-sync](references/memory-and-sync.md) |
| MFMA and loads badly interleaved | `schedule_group_barrier`, `s_setprio`, explicit `s_waitcnt` | native, AMD-only | [matrix-cores](references/matrix-cores.md) |
| Spills / low occupancy | Read VGPR/AGPR counts offline; `MAX_THREADS_PER_BLOCK_METADATA`; `llvm.amdgpu-waves-per-eu` | native / internal | [occupancy-and-chiplets](references/occupancy-and-chiplets.md) |
| Poor L2 hit rate on MI300X/MI355X | XCD-aware block-id remap (8 XCDs, round-robin dispatch) | native (user code) | [occupancy-and-chiplets](references/occupancy-and-chiplets.md) |
| Where does time go? | `rocprofv3 --kernel-trace`, `rocprof-compute` | external | [profiling-and-porting](references/profiling-and-porting.md) |
| Porting HIP builtins | Table of HIP → Mojo equivalents; `llvm_intrinsic["llvm.amdgcn.*"]` escape hatch | native | [profiling-and-porting](references/profiling-and-porting.md) |

## Core patterns

All compiled with Mojo 1.4.0.dev2026121718 for gfx942/gfx950 (and, where
generic, run on an RTX 3090). Full program:
[examples/amd_offline_codegen_check.mojo](examples/amd_offline_codegen_check.mojo).

```mojo
from std.sys.info import is_amd_gpu
from max.gpu import WARP_SIZE
from max.gpu.intrinsics import AMDBufferResource

comptime NUM_WARPS = BLOCK // WARP_SIZE     # 4 on CDNA, 8 on RDNA/NVIDIA/Apple

def kernel(src: ImmPointer[Float32, ImmUntrackedOrigin], ..., n: Int32):
    var i = block_idx.x * BLOCK + thread_idx.x
    var v: Float32
    comptime if is_amd_gpu():
        v = AMDBufferResource(src, Int(n)).load[DType.float32, 1](Int32(i))[0]  # OOB -> 0
    else:
        v = src.unsafe_offset(i)[] if i < Int(n) else 0.0
```

Check AMD codegen on any machine (no ROCm, no AMD GPU):

```mojo
from std.compile import compile_info
from max.gpu.host.info import get_gpu_target

var isa = compile_info[kernel, target=get_gpu_target["gfx942"]()]().asm
# assert "v_mfma" in isa, ".wavefront_size: 64" in isa, "scratch_" not in isa, ...
```

```bash
mojo build --target-accelerator gfx950 --emit asm -o out.s kernel.mojo   # + out_<kernel>.amdgcn
python3 scripts/amdgpu_kernel_resources.py kernel.mojo --arch gfx942 --mojo "pixi run mojo"
```

## Pitfalls

| WRONG | CORRECT |
|---|---|
| `var partial = stack_allocation[BLOCK // 32, ...]` | `BLOCK // WARP_SIZE` — wave64 on CDNA leaves half the array garbage otherwise. |
| `comptime if has_amd_gpu_accelerator():` (still in upstream `mojo-gpu-fundamentals`) | `default_accelerator().is_amd_gpu()` on the host, `is_amd_gpu()` in kernels. Replacement table: [breaking changes](../mojo-code-migration/references/breaking-changes.md). |
| `mma` with NVIDIA fragment sizes (e.g. 8 f16 for A in 16×8×16) | CDNA 16×16×16: 4 elements per lane for A, B, C, D (wave64). |
| f16 accumulator in `mma` on AMD | f32 accumulator; f16·f16+f16 is a compile-time error. |
| `comptime f8 = get_amd_fp8_dtype()` at module scope / host | Evaluate it in device code; on the host it reflects the CPU target. |
| Expecting `async_copy` to overlap loads on AMD | It falls back to synchronous; use LDS DMA or register prefetch. |
| `s_waitcnt[...]()` in a kernel also built for RDNA | Gate with a CDNA check; it asserts `_is_amd_cdna()`. |
| Tile sized for MI355X's 160 KiB LDS run on MI300X | Size from `ctx.default_device_info` (a per-arch table value; conservative, e.g. RDNA 32 KiB) or per-arch `comptime if`. |
| Hard-coding 8 XCDs | MI300A has 6; CPX mode exposes 1 per device. Parameterize. |
| Gating a whole generic kernel to AMD | Gate only the AMD-specific lines; keep a portable fallback (idiomatic-mojo §14). |
| `compile_info[..., emission_kind="llvm"]` to "prove" a kernel builds | Unoptimized IR skips backend checks; use the default `.asm` emission. |

## Verification workflow

1. **Correctness** on whatever GPU you have, against a CPU reference with
   prime/tile-straddling sizes (the example uses N = 100 003).
2. **Codegen offline** for every AMD target you claim: `compile_info` asserts
   (instruction present, wave size, no scratch) +
   `scripts/amdgpu_kernel_resources.py` for VGPR/AGPR/LDS/spills.
3. **On AMD hardware**: rerun the correctness test (wave64 changes reduction
   order, fnuz changes fp8), then time with `ctx.execution_time` /
   `bencher_iter_custom`, then `rocprofv3 --kernel-trace --stats` and
   `rocprof-compute` for LDS conflicts, MFMA utilization, L2 hit rate per XCD.
   Never report numbers that were not measured on the named GPU and ROCm version.

## References

- [references/support-matrix.md](references/support-matrix.md) — supported archs, wave size per family, LDS/CU/cache/HBM facts, feature availability per generation.
- [references/matrix-cores.md](references/matrix-cores.md) — `mma` fragment-length → MFMA/WMMA table, fp8 dtypes, AGPRs, schedule-group interleaving.
- [references/memory-and-sync.md](references/memory-and-sync.md) — LDS banks, buffer loads, async LDS DMA, what `barrier()` emits, `s_waitcnt`, HBM.
- [references/occupancy-and-chiplets.md](references/occupancy-and-chiplets.md) — 512-VGPR budget, waves-per-eu, launch bounds, XCD round-robin and remap.
- [references/profiling-and-porting.md](references/profiling-and-porting.md) — ISA inspection, rocprofv3, rocprof-compute, HIP → Mojo table.
- [scripts/amdgpu_kernel_resources.py](scripts/amdgpu_kernel_resources.py) — cross-compile and tabulate per-kernel register/LDS/spill use (`--help`).

## Related skills

- [`mojo-gpu-optimization`](../mojo-gpu-optimization/SKILL.md) — portable GPU techniques (owner of tiling, swizzle, reductions, roofline reasoning; measurement: `mojo-kernel-benchmarking`).
- [`mojo-metal-optimization`](../mojo-metal-optimization/SKILL.md) — the Apple GPU counterpart.
- `mojo-gpu-fundamentals`, `mojo-syntax` (upstream) — API and syntax.
- `profile-model` (upstream) — `rocprofv3` for `max serve`.
