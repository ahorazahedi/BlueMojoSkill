# AMD matrix cores (MFMA / WMMA) from Mojo

There is no `__builtin_amdgcn_mfma_*` in Mojo. Use the vendor-neutral
`mma(d, a, b, c)` from `max.gpu.compute.mma`; it dispatches at compile time:
RDNA → WMMA, CDNA5 (gfx1250) → WMMA, CDNA2–4 → MFMA. The MFMA/WMMA shape is
selected by **the dtypes and SIMD lengths of the four fragments**, so the
fragment lengths are the API. A shape that the target lacks is a
compile-time error (`no valid implementation of mma for a=...`, or
`MMA shape requires CDNA4 or newer`).

Status: `mma` is **native** (public). `max.gpu.compute.arch.*` (`mma_amd`,
`mma_amd_rdna`) is documented as internal — do not import it.

## Fragment lengths → instruction (per lane)

Lengths are `(len(a), len(b), len(c), len(d))`. CDNA is wave64, so one
16×16×16 tile is 256 A-elements / 64 lanes = 4 per lane — **not** the
NVIDIA `mma.sync` fragment sizes.

| Target | A/B dtype → C/D | Lengths | Instruction | Min arch |
|---|---|---|---|---|
| CDNA2–4 | f16 → f32 | (4,4,4,4) | `v_mfma_f32_16x16x16_f16` | CDNA2 |
| CDNA2–4 | f16 → f32 | (4,4,16,16) | `v_mfma_f32_32x32x8_f16` | CDNA2 |
| CDNA4 | f16 → f32 | (8,8,4,4) | `v_mfma_f32_16x16x32_f16` | gfx950 |
| CDNA4 | f16 → f32 | (8,8,16,16) | `v_mfma_f32_32x32x16_f16` | gfx950 |
| CDNA2–4 | bf16 → f32 | (4,4,4,4) | `v_mfma_f32_16x16x16_bf16` (`.1k` intrinsic) | CDNA2 |
| CDNA2–4 | bf16 → f32 | (4,4,16,16) | `v_mfma_f32_32x32x8_bf16` | CDNA2 |
| CDNA4 | bf16 → f32 | (8,8,4,4) / (8,8,16,16) | `16x16x32` / `32x32x16` bf16 | gfx950 |
| CDNA2–4 | f32 → f32 | (1,1,4,4) | `v_mfma_f32_16x16x4_f32` | CDNA2 |
| CDNA3/4 | fp8/bf8 → f32 | (8,8,4,4) | `16x16x32 fp8.fp8` / `bf8.bf8` | CDNA3 |
| CDNA4 | fp8/bf8 → f32 | (32,32,4,4) / (32,32,16,16) | scaled `16x16x128` / `32x32x64 f8f6f4` | gfx950 |
| RDNA3/4 | f16 or bf16 → f32 | (16,16,8,8) | `v_wmma_f32_16x16x16_{f16,bf16}` | RDNA3 |
| RDNA4 | fp8/bf8 → f32 | – | `wmma ... 16x16x16 fp8/bf8` | RDNA4 |

From `max/mojo/max/gpu/compute/arch/mma_amd.mojo` and `mma_amd_rdna.mojo`.
**f16 accumulation (f16·f16+f16) is rejected on AMD** (`comptime assert`), and
there is no f64 path in `mma`. Verified by cross-compiling: the bf16 (4,4,4,4)
case emits `v_mfma_f32_16x16x16_bf16` for gfx942 and gfx950; the bf16
(8,8,16,16) case emits `v_mfma_f32_32x32x16_bf16` for gfx950.

## FP8 dtype differs by generation

| Arch | fp8 (E4M3) | bf8 (E5M2) |
|---|---|---|
| CDNA2/CDNA3 (gfx90a/gfx942) | `DType.float8_e4m3fnuz` | `DType.float8_e5m2fnuz` |
| CDNA4+ (gfx950), RDNA4 | `DType.float8_e4m3fn` (OCP) | `DType.float8_e5m2` |
| RDNA3 | none (`get_amd_fp8_dtype()` returns `None`) | none |

`get_amd_fp8_dtype()` / `get_amd_bf8_dtype()` read the **current compilation
target**. Evaluated in host code they describe the host, not the GPU (on an
x86 host it returns `float8_e4m3fnuz`, checked here). Call them inside
device code or pass the dtype as a kernel parameter chosen from
`ctx.default_device_info`. The fnuz and OCP formats have different exponent
bias and no shared NaN/Inf encoding: a checkpoint in `e4m3fn` must be
converted for MI300X, not bit-reinterpreted.

## Register placement (AGPRs)

On gfx90a and later the VGPR and AGPR (accumulation) registers share one file,
and MFMA can read/write accumulators in ordinary VGPRs. Whether the compiler
uses AGPRs is its choice; check `.agpr_count` / `.vgpr_count` in the
`.amdgcn` metadata (`scripts/amdgpu_kernel_resources.py`). A 32×32×16 bf16
test kernel compiled for gfx950 kept its 16-register accumulator in VGPRs
(`agpr_count: 0`). Accumulator tiles are the main VGPR consumer in GEMM and
attention; see `occupancy-and-chiplets.md`.

## Feeding the matrix cores

- Keep K-loop operands in LDS with an XOR swizzle (bank conflicts:
  `memory-and-sync.md`). CDNA4 adds transpose-on-read LDS loads
  (`ds_read_tr16_b64`, `ds_read_tr8_b64`, CDNA4-only asserts) so B can stay
  row-major in LDS.
- Interleave MFMA with memory instructions explicitly when the LLVM scheduler
  clusters them badly. Modular's AMD GEMMs emit a sequence of
  `schedule_group_barrier(mask, count, sync_id)` calls after the loop body,
  one per instruction class, e.g.:

  ```mojo
  from max.gpu.sync import AMDScheduleBarrierMask, schedule_group_barrier
  comptime for _ in range(4):
      schedule_group_barrier(AMDScheduleBarrierMask.VMEM_READ, 1, 0)
      schedule_group_barrier(AMDScheduleBarrierMask.MFMA, 1, 0)
  ```

  (Compiled for gfx942 here; the effect on speed is unmeasured — treat it as
  a tuning knob to A/B against the default schedule, never as a default.)
- `s_setprio[n]()` raises this wave's issue priority (0–3) — used around
  MFMA bursts in ping-pong schedules; reset with `s_setprio[0]()`.
- Do not write a MFMA matmul from scratch for production: MAX's AMD GEMMs
  live in `max/kernels/src/linalg/matmul/gpu/amd/` (`amd_ping_pong_matmul.mojo`,
  `amd_4wave_matmul.mojo`, tuning tables for MI355 bf16/fp8). They are
  kernel-library internals (status `internal`), but they are the reference
  for tile shapes and schedules.

## Untested sketch: 16×16×16 bf16 tile per wave

The fragment-to-element mapping (which lane holds which row/column) is fixed
by the MFMA instruction, not by Mojo; take it from AMD's Matrix Instruction
Calculator before writing loads. The call itself is just:

```mojo
# untested on hardware (compiles for gfx942/gfx950; numerics not run)
var a = SIMD[DType.bfloat16, 4](...)   # this lane's 4 A elements
var b = SIMD[DType.bfloat16, 4](...)   # this lane's 4 B elements
var acc = SIMD[DType.float32, 4](0)    # this lane's 4 C/D elements
mma(acc, a, b, acc)                     # whole wave64 executes together
```

## Sources

- `modular/modular@d2c19f4a`: `max/mojo/max/gpu/compute/mma.mojo`, `max/mojo/max/gpu/compute/arch/{__init__,mma_amd,mma_amd_rdna}.mojo`, `max/mojo/max/gpu/intrinsics.mojo` (`ds_read_tr*`), `max/mojo/max/gpu/sync/sync.mojo` (`schedule_group_barrier`, `s_setprio`), `max/kernels/src/linalg/matmul/gpu/amd/amd_matmul.mojo` (schedule-group usage)
- AMD Matrix Instruction Calculator: https://github.com/ROCm/amd_matrix_instruction_calculator
- AMD CDNA 3 ISA reference: https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-mi300-cdna3-instruction-set-architecture.pdf
- AMD CDNA 4 architecture whitepaper: https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-4-architecture-whitepaper.pdf
- Cross-compilation checks: Mojo 1.4.0.dev2026121718, `compile_info[..., target=get_gpu_target["gfx942"|"gfx950"]()]`
