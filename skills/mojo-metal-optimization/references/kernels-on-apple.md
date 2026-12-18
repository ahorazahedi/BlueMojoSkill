# Writing fast Mojo kernels for Apple GPUs

Portable techniques (coalescing, tiling, reductions, swizzles) belong to
`mojo-gpu-optimization`. This file covers what Apple GPUs change. Code marked
"compiled" was cross-compiled to Apple AIR on Linux with Mojo
1.4.0.dev2026121718; **nothing was executed on Apple hardware**.

## Execution model mapping

| Mojo | Metal | Apple facts |
|---|---|---|
| block / `block_idx` | threadgroup / `threadgroup_position_in_grid` | ≤ 1024 threads |
| warp / `WARP_SIZE` (= 32), `lane_id()` | SIMD-group / `thread_index_in_simdgroup` | 32 lanes on all M-series |
| `AddressSpace.shared` | `threadgroup` memory (`addrspace(3)`) | 32 KiB per threadgroup |
| `barrier()` | `threadgroup_barrier(mem_threadgroup)` (`air.wg.barrier`) | |
| `syncwarp()` | `simdgroup_barrier(mem_none)` | execution only; no memory ordering |
| `warp.*` reductions / shuffles | `simd_shuffle*` (`air.simd_shuffle_xor` etc.) | |
| `mma()` | `simdgroup_matrix` 16×16×16 | M5+ with `-metal4` target only |

### Threadgroup memory budget

32 KiB is the whole threadgroup budget (static + dynamic `external_memory`),
versus 48–227 KiB per block on NVIDIA (228 KiB per SM on H100) and 64/160
KiB per CU on AMD CDNA. Tile sizes tuned elsewhere usually do not fit: a
128×64 f32 double-buffered A+B tile set is 128 KiB. Size tiles from
`ctx.default_device_info.shared_memory_per_multiprocessor` (a per-arch table
value, not a device query: 32 KiB for every Apple target in Mojo's table) or
a `comptime if is_apple_gpu()` branch, and
prefer f16/bf16 tiles. Apple's guidance is that threadgroup memory use also
limits how many threadgroups run concurrently on a GPU core; profile
occupancy rather than assuming the maximum.

### SIMD-group (warp) primitives

Shuffles and reductions are native. Details from the Metal plugin:
- 64-bit integers are shuffled as two 32-bit halves; `bool` via `int32`;
  `bfloat16` packed into 32-bit words — fine, but 2× the shuffles for 64-bit.
- `warp.vote` uses the 32-bit `simd_ballot` (the 64-bit form crashes the
  Metal shader compiler, per a source comment).
- `syncwarp()` gives no memory ordering: use `barrier()` before reading
  threadgroup memory written by other SIMD-groups.

## Numerics and types

- **No `float64`.** A Float64 load/multiply passes `compile_info(...,
  emission_kind="llvm")` but fails in the Metal IR verifier at build time.
  Accumulate in f32 (Kahan / pairwise for long reductions) and keep f64
  reference checks on the host.
- float32 subnormals flush to zero on Apple GPUs; reference comparisons on
  tiny values need a tolerance that accounts for it.
- Atomic read-modify-write works only on 32-bit types (`Float32`, `Int32`,
  `UInt32`); `Int64` fails to compile. Atomics default to `relaxed` ordering —
  write the `barrier()`/fence you need explicitly.
- `assert` is compiled out on Apple GPUs, so a kernel that "passes" on Apple
  may hide an out-of-bounds index that asserts on NVIDIA/AMD. Validate index
  math on another backend or on the CPU path.

## Host ↔ device memory (unified memory)

Apple silicon GPUs and CPUs share the same physical memory (Apple
documentation). Mojo exposes the same API on every vendor
(`enqueue_create_buffer`, `enqueue_copy`, `map_to_host`,
`enqueue_create_host_buffer`).

> **Unverified:** which Metal storage mode Mojo uses for `DeviceBuffer` and
> whether `enqueue_copy` on Metal is a blit, a `memcpy`, or a no-op is not
> documented and the driver source is not in the repo. The Metal HAL
> advertises host-pointer and host-register extensions
> (`MetalHALExtensions`), which suggests host memory can be shared, but no
> public Mojo API to use it was found. Do not assume copies are free:
> benchmark `enqueue_copy` for your sizes, and keep data resident on the
> device across kernels exactly as you would on a discrete GPU.

Unified memory does mean CPU and GPU compete for the same DRAM bandwidth:
a CPU thread streaming memory while a kernel runs slows both.

## Matrix multiply on Apple

| Path | Generations | API | Status |
|---|---|---|---|
| `mma(d, a, b, c)`, 16×16×16, A/B ∈ {f16, bf16, f32, e4m3, e5m2} → f32, or i8/u8 → i32 | M5, M6 with `-metal4` target | `max.gpu.compute.mma` | native (compiled for `apple-m5-metal4`) |
| `apple_mma_load(ptr, row_stride)` / `apple_mma_store(ptr, row_stride, frag)` — 8-element per-lane fragments of a 16×16 tile | M5+ | `max.gpu.compute.arch.mma_apple` | internal (`arch` is documented as not for user import) |
| `_mma_apple_8x8(d, a, b, c)` — 2 elements per lane, f16/bf16/f32 → f32, no transpose | M1–M5 | same module | internal (`_`-prefixed) |
| Scalar/SIMD FMA tiles in threadgroup memory | all | portable | native |

Compiled here: `apple_mma_load` + `mma` + `apple_mma_store` for
`apple-m5-metal4` (AIR `simdgroup_matrix_16x16x16_multiply_accumulate`), and
`_mma_apple_8x8` for `apple-m1` (AIR `simdgroup_matrix_8x8`). Generic `mma`
fails to compile for `apple-m5` (no `-metal4`) and `apple-m4-metal4`, so a
portable kernel needs a non-MMA fallback:

```mojo
from std.sys.info import CompilationTarget, _is_apple_m5_or_newer, is_apple_gpu

def has_apple_mma() -> Bool:   # mirrors the dispatch in mma.mojo; both helpers are internal
    return _is_apple_m5_or_newer() and CompilationTarget._has_feature["metal4_0"]()

# inside the kernel
comptime if is_apple_gpu() and not has_apple_mma():
    ...                          # FMA / 8x8 fallback for M1-M4 and non-metal4 targets
else:
    mma(d, a, b, c)              # fragment shapes still differ per vendor
```

Compiled for `apple-m1`, `apple-m5` (fallback taken) and `apple-m5-metal4`
(`simdgroup_matrix_16x16x16` emitted). Status: internal (relies on
`_`-prefixed helpers).

For production GEMM on Apple, MAX's own `matmul` is the reference; check that
it supports your dtype/shape on your chip before writing one.

## Bounds-checked vector loads on M5

`max.gpu.memory.masked_load_apple` (`build_edge_mask`, `edge_masked_load`,
`gmem_edge_masked_load`, `smem_edge_masked_load`) does predicated vector
loads that zero masked lanes on M5+ (AGX3) — a way to vectorize boundary
tiles without a scalar tail. Status: internal, M5+ only, untested here.

## Sources

- Apple Metal Shading Language specification: https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf (threadgroup memory, SIMD-group functions, `simdgroup_matrix`)
- Apple Metal feature set tables: https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf (max threads per threadgroup, threadgroup memory)
- Apple, "Choosing a resource storage mode for Apple GPUs": https://developer.apple.com/documentation/metal/choosing-a-resource-storage-mode-for-apple-gpus (unified memory)
- `modular/modular@d2c19f4a`: `max/mojo/max/_plugin/metal/{__init__,targets}.mojo`, `Mojo/stdlib/std/_plugin/metal/metal_plugin.mojo`, `max/mojo/max/gpu/compute/{mma.mojo,arch/mma_apple.mojo}`, `max/mojo/max/gpu/memory/masked_load_apple.mojo`, `max/mojo/max/gpu/sync/sync.mojo`, `max/mojo/max/_driver/max_license/hal/extensions/metal.mojo`
- Toolchain checks: Mojo 1.4.0.dev2026121718 on Linux (`compile_info` for apple-m1/m4/m5/m4-metal4/m5-metal4; `mojo build --emit air`)
