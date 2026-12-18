# NVIDIA architectures in Mojo: targets, detection, per-arch features

## Supported targets (pinned nightly)

`mojo build --print-supported-accelerators` (verified) lists for NVIDIA:
`sm_52, sm_60, sm_61, sm_75, sm_80, sm_86, sm_87, sm_89, sm_90, sm_90a, sm_100,
sm_100a, sm_103, sm_103a, sm_107, sm_107a, sm_110, sm_110a, sm_120, sm_120a,
sm_121, sm_121a, cuda` (also `nvidia:<arch>` aliases). No sm_70 (Volta).

Each CLI value resolves to **one GPU entry** in
`max/mojo/max/_plugin/cuda/targets.mojo`, and that entry fixes the LLVM arch:

| CLI value | Resolves to | Arch actually compiled |
|---|---|---|
| `sm_80` | A100 | `sm_80` |
| `sm_86` (and every RTX 30xx) | **A10** | `sm_86` |
| `sm_89` (and RTX 40xx) | **L4** | `sm_89` |
| `sm_90`, `sm_90a` | H100 | **`sm_90a` always** |
| `sm_100`, `sm_100a` | B200 | **`sm_100a` always** |
| `sm_103(a)` / `sm_107(a)` | B300 / Rubin | `sm_103a` / `sm_107a` |
| `sm_120(a)` | RTX 5090 | `sm_120a` |
| `sm_121(a)` | DGX Spark | `sm_121a` |

Consequences (all verified on the pinned toolchain):

- `get_gpu_info()` (from `max.gpu.host.info`) returns the *table entry*, not
  the device: on an RTX 3090 it reports `A10 sm_86 sm_count 72` while the
  device has 82 SMs (`ctx.default_device_info` is the same entry). Query
  runtime values via `ctx.device()`; SM count: `ctx.device().multiprocessor_count()`.
- `is_nvidia_gpu["sm_90"]()` is **False** when compiling for H100 (the target
  is `sm_90a`); `is_nvidia_gpu["sm_90a"]()` is True. Use the family helpers.

## Detection predicates (`std.sys.info`)

| Predicate | Kind | True for | Status |
|---|---|---|---|
| `is_nvidia_gpu()` / `is_nvidia_gpu["sm_86"]()` | free fn | any NVIDIA / exact arch string | native |
| `_is_sm_9x()`, `_is_sm_100x()` | free fn | sm_90/90a; sm_100/100a | internal |
| `_is_sm_9x_or_newer()` | free fn | sm_90+ incl. all Blackwell and sm_12x | internal |
| `_is_sm_100x_or_newer()` | free fn | sm_100/101/103/107 **and sm_110, sm_120, sm_121** | internal |
| `CompilationTarget.current()._is_sm_8x()` | method | sm_80, sm_86, sm_89 (**not sm_87**) | internal |
| `CompilationTarget.current()._is_sm_8x_or_newer()` | method | sm_8x + sm_9x-or-newer | internal |
| `CompilationTarget.current()._has_blackwell_tcgen05()` | method | sm_100/101/103/107 (+a) only | internal |
| `CompilationTarget.current()._is_sm_120x_or_newer()` | method | sm_120/121 | internal |
| `default_accelerator().is_nvidia_gpu()` (`from max.gpu.host import default_accelerator`); run time: `ctx.api() == "cuda"` | host | default accelerator target is NVIDIA (`has_nvidia_gpu_accelerator()` was removed, see [breaking changes](../../mojo-code-migration/references/breaking-changes.md)) | native |

`_is_sm_100x_or_newer()` is the trap: it is true on RTX 50xx / DGX Spark
(sm_12x), which have no tcgen05/TMEM. Gate tcgen05 code on
`_has_blackwell_tcgen05()` (that is what `tcgen05.mojo`'s
`check_blackwell_constraint()` asserts). Use `is_*` inside device code only;
in host code the "current target" is the CPU.

Runtime (host) queries — the `DeviceContext` shortcuts (`ctx.name()`,
`ctx.arch_name()`, `ctx.get_attribute()`, `ctx.compute_capability()`) are
deprecated in this nightly; use `ctx.device()`:

```mojo
var dev = ctx.device()
dev.get_arch()                                             # "sm_86"
dev.get_attribute(DeviceAttribute.COMPUTE_CAPABILITY_MAJOR) # 8
dev.get_attribute(DeviceAttribute.MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)  # 101376 on 3090
dev.multiprocessor_count()                                 # 82 on 3090
```

## Cross-compiling for hardware you do not have

```bash
mojo build --target-accelerator sm_90a file.mojo -o out          # verified on a 3090 host
mojo build --target-accelerator sm_100a --emit asm file.mojo -o out.s  # one .ptx per kernel
```

- `comptime` branches and `comptime assert`s are evaluated for the requested
  arch, so arch-gated code really gets type-checked (an assert inside an
  `_is_sm_9x_or_newer()` branch fired at build time).
- For the **native** arch, `mojo run/build` also runs ptxas (a >48 KB static
  shared allocation fails at build time with `ptxas error ... uses too much
  shared data`). For a foreign arch the binary embeds PTX; running it on the
  wrong GPU fails with `CUDA_ERROR_INVALID_PTX`.
- Emitted PTX ISA: 8.1 for sm_86, 8.5 for sm_90a, 8.8 for sm_100a. To
  assemble with `ptxas -arch=sm_100a` you need CUDA ≥ 12.8 ptxas (12.4's
  rejects 8.5). `scripts/nv_kernel_tool.sh ptx <arch> file.mojo` does both
  steps and prints register / smem usage.

## Per-architecture feature map

Hardware rows cite NVIDIA docs; "Mojo API" cites `modular/modular`.

| Feature | First arch | Mojo API | Status |
|---|---|---|---|
| `mma.sync` FP16/BF16/TF32 tensor cores, `ldmatrix` | sm_80 (FP16 since sm_70/75) | `layout.tensor_core.TensorCore`, `max.gpu.compute.mma.mma` / `ld_matrix` | native (verified sm_86) |
| `cp.async` global→shared (4/8/16 B) | sm_80 | `max.gpu.memory.async_copy`, `layout.tile_io.copy_dram_to_sram_async` | native (verified sm_86) |
| FP8 (e4m3/e5m2) `mma.sync` m16n8k32 | sm_89 | `TensorCore` asserts `_has_native_f8_support()` (sm_89 or sm_9x+) | native; unverified here |
| `wgmma` (warpgroup MMA, smem descriptors) | sm_90a | `layout.tensor_core_async.TensorCoreAsync`, `max.gpu.compute.mma.wgmma_async` | native; unverified (needs H100) |
| TMA (`cp.async.bulk.tensor`), mbarrier tx-count | sm_90 | `layout.tma_async.create_tma_tile`, `TMATensorTile`, `SharedMemBarrier` | native; unverified (needs H100) |
| Thread block clusters, DSMEM | sm_90 | `enqueue_function(cluster_dim=...)`, `max.gpu.primitives.cluster` | native; unverified (needs H100) |
| `setmaxnreg` register reallocation | sm_90a | `max.gpu.intrinsics.warpgroup_reg_alloc/dealloc` | native; unverified (needs H100) |
| Programmatic dependent launch (PDL) | sm_90 | `max.gpu.primitives.grid_controls` (`PDL`, `launch_dependent_grids`) | native; unverified (needs sm_90) |
| `tcgen05` MMA (UMMA), TMEM (128 lanes × 512 cols × 32 bit per CTA) | sm_100a | `max.gpu.compute.arch.tcgen05`, `mma_nvidia_sm100` (`UMMAKind`), `layout.TMemEngine` | internal; unverified (needs B200) |
| FP4/FP6, block-scaled (MX, NVFP4) MMA | sm_100a | `UMMAKind.KIND_MXF4NVF4`, `KIND_MXF8F6F4`; `DType.float4_e2m1fn`, `float8_e8m0fnu` | internal; unverified (needs B200) |
| Cluster launch control | sm_100 | `max.gpu.primitives.cluster.clusterlaunchcontrol_*` | internal, untested |

Shared memory limits (CUDA Programming Guide / tuning guides; sm_86 row
verified on the 3090 via `DeviceAttribute`):

| CC | smem per SM | max per block (opt-in) |
|---|---|---|
| 8.0 (A100) | 164 KB | 163 KB |
| 8.6 (RTX 30xx, A10) | 100 KB | 99 KB (101376 B measured) |
| 8.9 (Ada) | 100 KB | 99 KB |
| 9.0 (H100) | 228 KB | 227 KB |
| 10.0 (B200) | 228 KB | 227 KB |
| 12.0 (RTX 50xx) | 128 KB | 99 KB |

Static shared allocations (`stack_allocation[..., address_space=.shared]`)
are capped at 48 KB on every arch. Anything larger must be dynamic; see
[async-memory-tma.md](async-memory-tma.md#dynamic-shared-memory--48-kb).

## Sources

- https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html
- https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html
- https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html
- https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html
- https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (target/arch requirements per instruction)
- modular/modular @ d2c19f4acb126a0de9b2f555aad60716e4d422e7:
  - `Mojo/stdlib/std/sys/info.mojo` (predicates, `_sm_*_archs` lists)
  - `max/mojo/max/_plugin/cuda/targets.mojo` (CLI value → GPU entry → arch)
  - `Mojo/stdlib/std/_plugin/cuda/cuda_cast.mojo` (`_nvptx_has_native_float8`)
  - `max/mojo/max/gpu/compute/arch/tcgen05.mojo`, `max/kernels/src/layout/tmem_engine.mojo`
  - `max/mojo/max/gpu/host/info.mojo` (`get_gpu_info`)
- Verified with `mojo build --print-supported-accelerators`, `examples/arch_dispatch.mojo`.
