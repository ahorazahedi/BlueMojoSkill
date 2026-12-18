# AMD memory, LDS and synchronization in Mojo

Portable shared-memory tiling, coalescing and vectorized loads are owned by
`mojo-gpu-optimization`. This file covers what is different on AMD.

## LDS (`AddressSpace.shared`)

- Same Mojo API as every vendor (`stack_allocation[..., address_space=AddressSpace.shared]`),
  lowered to LDS (`addrspace(3)`); the kernel's static LDS bytes appear as
  `.group_segment_fixed_size` in the `.amdgcn` metadata.
- Capacity per CU: 64 KiB on MI300X/MI325X/MI250X, 160 KiB on MI355X
  (AMD GPU-arch table). A kernel tuned to MI355X LDS will not fit MI300X;
  size tiles from `ctx.default_device_info.shared_memory_per_multiprocessor`
  (a per-arch table value, conservative on RDNA: 32 KiB) or a
  `comptime if _cdna_4_or_newer()` branch, not a literal.
- LDS use caps workgroups per CU: AMD's MI300X guide gives
  `occ_lds = floor(65536 / L)` (MI300X) and `floor(163840 / L)` (MI350X)
  for L bytes per workgroup.

### Bank conflicts

AMD (CK documentation / ROCm blog): MI-series LDS has 32 banks of 4 bytes
(bank = (byte address / 4) mod 32); some architectures have 64. A wave64
access is serviced in phases of a subset of lanes; for `ds_write_b128` the
phases are 8 consecutive lanes. Lane groupings for `ds_read_b128` are not
"consecutive 8" — AMD's own pages show different groupings, so check with a
profiler rather than reasoning from NVIDIA's 32-lane rule.

Mitigations, in AMD's order of preference:
1. XOR swizzle of the column index per row (no extra LDS). In Mojo use the
   `Swizzle` from the `layout` package (portable, see `mojo-gpu-optimization`)
   — the pattern parameters must be chosen for AMD's bank geometry and the
   access width you use.
2. Row padding — works, but AMD notes 12.5–25 % more LDS.

Measure with `rocprof-compute` (LDS bank-conflict metrics in the LDS panel)
or `rocprofv3 --pmc` with the LDS conflict counter listed by
`rocprofv3 --list-avail` on your GPU.

## Buffer loads (`AMDBufferResource`) — status: native, AMD-only

`from max.gpu.intrinsics import AMDBufferResource, CacheOperation`

```mojo
var rsrc = AMDBufferResource(src_ptr, num_elements)   # 128-bit descriptor (SRD)
var v = rsrc.load[DType.bfloat16, 4](Int32(elem_offset))          # buffer_load_dwordx2
var w = rsrc.load[DType.float32, 1, cache_policy=CacheOperation.STREAMING](Int32(i))
rsrc.store(Int32(elem_offset), acc)                                # buffer_store_*
```

Compiled for gfx942 here (emits `buffer_load_dword*` / `buffer_store_dwordx4`).

- Offsets are **32-bit element offsets** from the base; the descriptor's
  `num_records` is a 32-bit byte count, so one SRD covers at most 4 GiB.
- A lane whose offset falls outside `num_records` reads 0 (hardware bound
  check). Modular's conv loader routes out-of-bounds lanes to the
  `num_records` sentinel to get zero padding without a branch
  (`structured_kernels/amd_tile_io_conv.mojo`). That replaces the
  `if i < n` tail guard — but only for loads, and only with an accurate
  `num_records`.
- `scalar_offset=` is a wave-uniform offset kept in an SGPR; put the
  per-block base there and the per-lane part in `vector_offset`.
- `AMDBufferResource` asserts CDNA or RDNA1–4 at compile time.

## Async global→LDS DMA — status: native, AMD-only, low-level

`AMDBufferResource.load_to_lds`, `AMDBufferResourceAsync.load_to_lds` and
`global_load_to_lds_async[width](global_ptr, shared_ptr)` copy straight from
global memory into LDS without passing through VGPRs. Constraints from
source: gfx9 CDNA only (MI250X/MI300X/MI355X; not gfx1250, not RDNA);
1, 2 or 4 bytes per lane (12 or 16 on gfx950); the LDS pointer lowers to M0
and must be wave-uniform; lane `l`'s data lands at `shared_ptr + l * width`.
The async variants are not tracked by LLVM's wait insertion: close each group
with `async_mark()`, wait with `wait_async_mark[n]()`, then `barrier()` before
other waves read. This is AMD's replacement for NVIDIA `cp.async` — the
portable `async_copy` is **synchronous** on AMD.

## Synchronization

| Mojo | AMD lowering | Notes |
|---|---|---|
| `barrier()` | `fence release (workgroup)` + `s_barrier` + `fence acquire` | Release/acquire at workgroup scope; see the ISA check below. |
| `syncwarp()` | `wave.barrier` | Mask ignored. |
| `s_waitcnt[vmcnt=, expcnt=, lgkmcnt=]()` | `s_waitcnt` | CDNA only (asserts on RDNA). Waits until at most N ops remain. |
| `s_waitcnt_barrier[...]()` | `s_waitcnt` + raw `s_barrier` | No fences: you own the memory-ordering argument. |
| `schedule_barrier(mask)` / `schedule_group_barrier(mask, n, id)` | `sched.barrier` / `sched.group.barrier` | Compiler scheduling only; no runtime effect. |
| `s_setprio[level]()` | `s_setprio` | Any AMD GPU. |

What `barrier()` waits for is decided by LLVM's AMDGPU memory model, not by
Mojo. Checked on gfx942 (compile only): a kernel with a pending
`global_load`, an LDS write and then `barrier()` emitted
`s_waitcnt lgkmcnt(0); s_barrier` — the global **load** stayed in flight
across the barrier (its `vmcnt(0)` wait came at first use). So a
register-prefetch of the next tile issued before the barrier is not
serialized by it. Pending global *stores* are a different case under
release semantics; read the ISA (`--emit asm`) for your kernel instead of
assuming.

The HIP plugin also has an experimental define,
`-D USE_EXPERIMENTAL_AMD_BLOCK_SYNC_LDS_WITHOUT_SYNC_VMEM=true`, that replaces
the fences with a raw `s_waitcnt` + `s_barrier` (status: **experimental**;
`max/_plugin/hip/__init__.mojo`). In the test above it produced identical
code. Hand-written `s_waitcnt` counts are easy to get wrong and fail
silently (stale data); keep a correctness test next to every change.

Warp primitives (`warp.sum`, `shuffle_*`) lower to DPP, `ds_swizzle` and
`ds_bpermute` on CDNA (seen in emitted gfx942 ISA). `ds_bpermute` goes through
the LDS hardware, so heavy shuffle use competes with LDS traffic.

## HBM

Peak bandwidth (AMD): MI300X 5.3 TB/s, MI325X 6 TB/s, MI355X 8 TB/s. These
are theoretical; measure achieved bandwidth with a copy kernel on the target
before using them as a roofline ceiling. The 256 MiB Infinity Cache (MALL)
sits in front of HBM on MI300-series and MI355X; L2 is per XCD (4 MiB) — see
`occupancy-and-chiplets.md` for why that matters.

## Sources

- https://rocm.docs.amd.com/projects/composable_kernel/en/latest/conceptual/ck_tile/hardware/lds_bank_conflicts.html
- https://rocm.blogs.amd.com/software-tools-optimization/lds-bank-conflict/README.html
- https://rocm.docs.amd.com/en/latest/how-to/rocm-for-ai/inference-optimization/workload.html (occ_lds formula)
- https://rocm.docs.amd.com/en/latest/reference/gpu-arch-specs.html
- https://rocm.blogs.amd.com/software-tools-optimization/scheduling_memory_ops_gfx942/README.html
- https://llvm.org/docs/AMDGPUAsyncOperations.html (async marks)
- `modular/modular@d2c19f4a`: `max/mojo/max/gpu/intrinsics.mojo` (`AMDBufferResource`, `global_load_to_lds_async`, `_check_async_lds_dma`), `max/mojo/max/gpu/sync/sync.mojo`, `max/mojo/max/_plugin/hip/__init__.mojo` (`_barrier`, `_syncwarp`, shuffle), `max/kernels/src/structured_kernels/amd_tile_io_conv.mojo` (OOB→0, 4 GiB cap), `Mojo/docs/site/releases/v1.0.0b1.md` (async_copy fallback)
