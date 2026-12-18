# Occupancy, register pressure and XCD (chiplet) placement on CDNA

## Register budget

- AMD (MI300X workload guide): each SIMD/EU has **512 VGPRs** per lane,
  allocated in blocks of 16; e.g. 170 VGPRs round to 176 and allow only 2
  waves per EU (3 × 176 > 512). The same 512 budget applies on CDNA3 and CDNA4.
- On gfx90a+ the architectural VGPRs and the AGPRs (MFMA accumulators) share
  that file; the kernel descriptor's `accum_offset` marks where AGPRs start.
- More registers per wave → fewer resident waves → less latency hiding. For
  MFMA-bound kernels the opposite trade is common: Modular's MLA prefill for
  MI355X pins **1 wave per EU** to get the 256-VGPR budget, because the
  default cap spilled its fp32 accumulators.

### Telling the compiler the target occupancy

Mojo passes LLVM function attributes through `@__llvm_metadata`:

```mojo
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA
from std.utils import StaticTuple

@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](256),  # rocdl.flat_work_group_size on AMD
    `llvm.amdgpu-waves-per-eu`=__mlir_attr.`"2,2"`,              # min,max waves per EU
)
def kernel(...): ...
```

- `MAX_THREADS_PER_BLOCK_METADATA` is portable (`nvvm.maxntid` on NVIDIA,
  `rocdl.flat_work_group_size` on AMD, `max_total_threads_per_threadgroup` on
  Apple); it **must equal the real block size**. Without it the AMD backend
  assumes up to 1024 threads (`.max_flat_workgroup_size: 1024` in the default
  metadata), which constrains register allocation.
- `llvm.amdgpu-waves-per-eu` is AMD-only and the spelling Modular's kernels
  use (`mha_prefill_v2.mojo`: `"2,2"`, `mla_prefill_v2.mojo`: `"1,1"`,
  `block_scaled_grouped_matmul_amd.mojo`: `"1,N"`). The value must be a
  string literal. Status: **internal** (an LLVM passthrough, not a documented
  Mojo API).

Compiled here (Mojo 1.4.0.dev2026121718): with the attributes above, gfx942
metadata shows `.max_flat_workgroup_size: 256` (sm_86 PTX shows `.maxntid 256`).
The `llvm.amdgpu-waves-per-eu` attribute has no metadata field — judge its
effect by the VGPR count it produces — and the same source still compiled for
`sm_86` and `apple-m4`, so it does not need a vendor gate. Its effect on AMD
hardware is untested.

### Checking register use without hardware

`scripts/amdgpu_kernel_resources.py kernel.mojo --arch gfx942` cross-compiles
and prints VGPR/AGPR/SGPR counts, spills, LDS and scratch bytes and a
first-order waves-per-SIMD estimate. Rules of thumb:
- `vgpr_spill_count > 0` or `private_segment_fixed_size > 0` → registers went
  to scratch (slow HBM-backed memory). Fix this before any other tuning.
- Re-run after each change to tile sizes / unroll factors; register use jumps
  in steps, and the step that drops occupancy is visible here.

## XCDs (chiplets) — MI300X, MI325X, MI355X

- MI300X/MI325X: 8 XCDs × 38 active CUs = 304 CUs; MI355X: 8 × 32 = 256.
  Each XCD has its own 4 MiB L2; the 256 MiB Infinity Cache is shared.
- In the default (SPX) partition mode, workgroups are dispatched to XCDs
  **round-robin** (AMD's partition-modes blog; also described in Modular's
  `block_scaled_grouped_matmul_amd.mojo`): `block_idx.x` 0,8,16,… land on
  XCD 0, 1,9,17,… on XCD 1. Neighbouring tiles that share operands therefore
  sit on *different* L2s by default.
- Fix: remap the linear block id so that consecutive logical tiles map to the
  same XCD. Modular's version (`to_swizzled_idx`):

  ```mojo
  comptime NUM_XCD = 8
  def xcd_swizzle(linear_idx: Int, wg_per_xcd: Int) -> Int:
      var xcd = linear_idx % NUM_XCD          # which XCD hardware chose
      var slot = linear_idx // NUM_XCD       # position within that XCD
      return xcd * wg_per_xcd + slot         # contiguous logical range per XCD
  ```

  (simplified from the source, which also stripes in blocks of `xcd_stripe`
  to bound load imbalance when the tile count is not a multiple of the grid;
  requires `grid == NUM_XCD * wg_per_xcd`). Combine with the usual
  GROUP_M-style tile swizzle owned by `mojo-gpu-optimization`.
- AMD's guidance: use grid sizes that are multiples of the XCD count, and
  keep data-sharing workgroups on the same XCD. Published results (papers
  citing AMD) report large L2-hit-rate gains for GEMM and attention on
  MI300X from this remap; measure your own kernel with `rocprof-compute`
  (L2 hit rate per XCD) before and after.
- The XCD count of 8 is a property of the part, not of the ISA: gfx942 also
  covers MI300A (6 XCDs × 38 = 228 CUs, AMD table: 24 MiB L2 = 4 per XCD) and
  partitioned modes (CPX exposes each XCD as its own device). Do not
  hard-code 8 for a kernel that may run on MI300A or a partitioned GPU.

## Sources

- https://rocm.docs.amd.com/en/latest/how-to/rocm-for-ai/inference-optimization/workload.html (512 VGPRs, blocks of 16, 170→176 example, XCD guidance, occ_lds)
- https://rocm.docs.amd.com/en/latest/reference/gpu-arch-specs.html (CUs per XCD, L2 per XCD)
- https://rocm.blogs.amd.com/software-tools-optimization/compute-memory-modes/README.html (SPX round-robin dispatch, CPX)
- https://arxiv.org/abs/2511.02132 , https://arxiv.org/html/2508.20258v1 (XCD-aware swizzling results on MI300X; not reproduced here)
- `modular/modular@d2c19f4a`: `max/kernels/src/linalg/matmul/gpu/amd/block_scaled_grouped_matmul_amd.mojo` (`to_swizzled_idx`, `_waves_per_eu_attr`), `max/kernels/src/nn/attention/gpu/amd_structured/{mha_prefill_v2,mla_prefill_v2}.mojo`, `max/mojo/max/gpu/globals.mojo` (`MAX_THREADS_PER_BLOCK_METADATA`)
