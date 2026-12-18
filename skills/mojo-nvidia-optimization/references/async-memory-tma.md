# Async copies, pipelines, TMA, clusters, warp specialization, launch knobs

Portable tiling/coalescing/bank-conflict basics: see
[`mojo-gpu-optimization`](../../mojo-gpu-optimization/SKILL.md). This file is
the NVIDIA-specific layer on top.

## cp.async (sm_80+) — native, verified on sm_86

| API | Maps to | Notes |
|---|---|---|
| `max.gpu.memory.async_copy[size, fill=, bypass_L1_16B=True, l2_prefetch=, eviction_policy=](src, dst, src_size, predicate)` | `cp.async.{ca,cg}.shared.global` | `size` ∈ {4, 8, 16} bytes; only 16 B uses `.cg` (bypass L1); `l2_prefetch` ∈ {64,128,256}; pointer-level |
| `layout.tile_io.copy_dram_to_sram_async[thread_layout=, num_threads=, swizzle=, masked=, eviction_policy=](dst_smem_tile, src_tile)` | per-thread `cp.async` over a distributed tile | pass `.vectorize[1, 16 // sizeof]()` views so each op is 16 B; `masked=True` zero-fills out-of-range rows |
| `async_copy_commit_group()` | `cp.async.commit_group` | close one group per pipeline stage |
| `async_copy_wait_group(n: Int32)` | `cp.async.wait_group n` | wait until ≤ n groups pending |
| `async_copy_wait_all()` | `cp.async.wait_all` | simplest; serializes the pipeline |

On AMD/Apple `async_copy` silently becomes synchronous loads/stores, and the
commit/wait functions are no-ops via plugin hooks — so the same code runs
everywhere, but the overlap only exists on NVIDIA.

### N-stage ring (the pattern in `examples/tensor_core_bf16_matmul.mojo`)

```text
prologue: issue(tile s) + commit  for s in 0..STAGES-2
loop k:   issue(tile k+STAGES-1) + commit   (or an EMPTY commit past the end)
          async_copy_wait_group(STAGES-1)   # group for tile k has landed
          barrier()                          # other threads' copies visible
          compute on stage k % STAGES
          barrier()                          # stage reused by a later issue
```

Pitfalls: (1) skip the empty commit at the tail and `wait_group(STAGES-1)`
no longer guarantees tile k arrived; (2) `wait_group` is per-thread — the
`barrier()` is still required; (3) static shared memory caps at 48 KB, so
on a 128×128×32 BF16 tile 3 stages (48 KB) is the static maximum (4 stages →
`ptxas error: uses too much shared data (0x10000 bytes, 0xc000 max)`).

Measured (RTX 3090, BF16, 4096³, same kernel): 1 stage 41.9 TFLOP/s, 3 stages
46.6 TFLOP/s; at 1024³: 1 stage 24.0, 2 stages 27.2.

## Dynamic shared memory > 48 KB — verified

```mojo
from max.gpu.memory import external_memory
var smem = external_memory[Float32, address_space=.shared, alignment=16]()  # in kernel
ctx.enqueue_function[k](..., shared_mem_bytes=64 * 1024)                     # host
```

In this nightly the CUDA backend **raises the per-function dynamic-smem cap to
the device opt-in limit automatically** (`device_function.mojo`): a 64 KB
launch on the 3090 succeeded with no attribute. `func_attribute=
FuncAttribute.MAX_DYNAMIC_SHARED_SIZE_BYTES(n)` is accepted but documented as
having no effect. `FuncAttribute.PREFERRED_SHARED_MEMORY_CARVEOUT(...)` is
**rejected at launch**: `the function attribute 'PREFERRED_SHARED_MEMORY_CARVEOUT'
is not currently supported` (verified). Older MAX kernels still pass the
attribute — harmless. Upper bound: `DeviceAttribute.MAX_SHARED_MEMORY_PER_BLOCK_OPTIN`.

## Cache hints and L2 persistence

- `CacheEviction.{EVICT_NORMAL, EVICT_FIRST, EVICT_LAST, EVICT_UNCHANGED, NO_ALLOCATE}`
  (`max.gpu.memory`) on `async_copy`, `copy_dram_to_sram_async`, and TMA
  copies → PTX `.L2::cache_hint` with a `createpolicy` value. `max.gpu.memory.load[...]`
  exposes `ld` cache operators (`CacheOperation` in `max.gpu.intrinsics`). native, effect not measured.
- L2 access-policy window: `attributes=[LaunchAttribute(AccessPolicyWindow(base_ptr=buf.unsafe_ptr(),
  count=n, hit_ratio=1.0, hit_prop=AccessProperty.PERSISTING, miss_prop=AccessProperty.STREAMING))]`
  (`AccessPolicyWindow`, `AccessProperty` from `max.gpu.host._legacy.launch_attribute`).
  Launch accepted and correct on the 3090. **Unverified effect:** persisting
  lines need a non-zero persisting-L2 set-aside (`cudaLimitPersistingL2CacheSize`),
  and no Mojo API to set it was found, so treat this as a no-op unless set
  outside the process. Status internal.

## Launch bounds / register pressure

```mojo
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA
from std.utils.static_tuple import StaticTuple
@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(256)))
def kernel(...): ...
```

Emits `nvvm.maxntid` (= `__launch_bounds__(256)`) — used throughout
`max/kernels` (status internal: `__`-prefixed decorator). No `minBlocksPerSM`
/ `maxnreg` equivalent was found. Check the result with `ptxas -v`
(`scripts/nv_kernel_tool.sh ptx sm_86 file.mojo` prints "Used N registers").
On sm_90a, warp-specialized kernels rebalance registers at run time with
`warpgroup_reg_alloc[count]()` / `warpgroup_reg_dealloc[count]()`
(`setmaxnreg`, count multiple of 8 in [24, 256]) — untested, requires H100.

## TMA + mbarrier (sm_90+) — untested, requires H100

Host: `var tma = create_tma_tile[tileM, tileN](ctx, src_tile_tensor)` (calls
`cuTensorMapEncodeTiled`; descriptor holds a raw pointer, so keep the source
buffer alive past the kernel). Kernel argument type
`TMATensorTile[dtype, tile_shape]`, and the kernel **must** carry
`@__llvm_arg_metadata(tma, `nvvm.grid_constant`)` so the descriptor stays in
param space. Device side (from `test_tma_async_tile_tensor.mojo`):

```mojo
var mbar = unsafe_stack_allocation[1, SharedMemBarrier, address_space=.shared, alignment=8]()
if thread_idx.x == 0:
    mbar[0].init()
    mbar[0].expect_bytes(Int32(tile_bytes))
    tma.async_copy(smem_tile, mbar[0], (col0, row0))   # coords are (x=col, y=row)
barrier()
mbar[0].wait()           # phase-parity wait; use PipelineState[stages] for rings
```

Also: `async_copy_{3,4,5}d`, `async_multicast_load` (cluster multicast),
`async_store` + `cp_async_bulk_commit_group` / `cp_async_bulk_wait_group`
(`max.gpu.sync`) with `fence_async_view_proxy()` before a smem→gmem store,
`prefetch_descriptor()`, swizzled boxes via `TensorMapSwizzle` (needed for
`wgmma` descriptors). Raw forms: `max.gpu.memory.cp_async_bulk_tensor_*`,
`max.gpu.sync.mbarrier_*`.

## Clusters & distributed shared memory (sm_90+) — untested

Launch with `ctx.enqueue_function[k](..., cluster_dim=Dim(2, 1, 1))`.
Device: `max.gpu.primitives.cluster` → `block_rank_in_cluster()`,
`cluster_sync()` / `cluster_arrive()` + `cluster_wait()` (and `_relaxed`,
`_acquire`, `_release` variants), `elect_one_sync()`, DSMEM helpers
`load_cluster_smem` / `store_cluster_smem`, `cluster_allreduce`,
`cluster_allgather`. Each function `comptime assert`s sm_90+.

## Warp specialization / producer–consumer (sm_90+) — pattern

The sm90/sm100 kernels split warpgroups into a TMA **producer** (one elected
thread issues TMA into stage `s`, consumers wait on `full[s]`) and MMA
**consumers** (arrive on `empty[s]` when done), with `PipelineState[stages]`
tracking index/phase, `named_barrier[num_threads](id)` for sub-block sync,
and `setmaxnreg` to shift registers from producer to consumers. Copy the
structure from `max/kernels/src/linalg/matmul/gpu/sm90/matmul_kernels.mojo`
and `sm100/pipeline.mojo` rather than writing it from scratch.

## Programmatic dependent launch (sm_90+) — untested

`max.gpu.primitives.grid_controls`: `launch_dependent_grids()` (early in
kernel N), `wait_on_dependent_grids()` (before kernel N+1 reads N's output),
`pdl_launch_attributes()` to build the launch attribute list.

## Sources

- https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async
- https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-tensor
- https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier
- https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html (TMA, clusters, DSMEM)
- https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html (shared memory limits)
- https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#l2-cache-set-aside-for-persisting-accesses
- modular/modular @ d2c19f4acb126a0de9b2f555aad60716e4d422e7:
  - `max/mojo/max/gpu/memory/memory.mojo` (`async_copy`, `CacheEviction`, `external_memory`, bulk copies)
  - `max/mojo/max/gpu/sync/sync.mojo` (mbarrier, named barriers, bulk groups)
  - `max/mojo/max/gpu/primitives/cluster.mojo`, `grid_controls.mojo`
  - `max/mojo/max/gpu/intrinsics.mojo` (`warpgroup_reg_alloc`, `CacheOperation`)
  - `max/mojo/max/gpu/globals.mojo` (`MAX_THREADS_PER_BLOCK_METADATA` → `nvvm.maxntid`)
  - `max/mojo/max/_driver/max_license/device_context_dispatch/device_function.mojo` (dynamic smem cap)
  - `max/mojo/max/gpu/host/_legacy/{func_attribute,launch_attribute}.mojo`
  - `max/kernels/src/layout/{tile_io,tma_async}.mojo`
  - `max/kernels/test/gpu/layout/test_tma_async_tile_tensor.mojo`
  - `max/kernels/src/linalg/matmul/gpu/sm90/`, `sm100/`
