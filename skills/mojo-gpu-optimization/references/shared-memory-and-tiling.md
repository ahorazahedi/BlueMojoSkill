# Shared-memory tiling, bank conflicts, register tiling, async copy

## 1. When shared memory pays

Shared memory (NVIDIA) / LDS (AMD) / threadgroup memory (Apple) helps when:

1. **Reuse**: each global element is needed by many threads of the block
   (GEMM, convolution, stencil). Load once per tile, read many times.
2. **Reshaping access**: one global side would be strided (transpose); a tile
   lets both sides be coalesced.
3. **Communication** between warps of a block (block reductions, scans).

It does *not* help a pure streaming op (saxpy, sum): registers + coalesced
vector loads already hit ~90% of DRAM bandwidth.

Allocation (from `layout`, a TileTensor in `AddressSpace.shared`; see
`mojo-gpu-fundamentals` for the API):

```mojo
var tile = stack_allocation[dtype, address_space=AddressSpace.shared](
    row_major[TILE, TILE + PAD]()
)
comptime assert tile.flat_rank == 2
tile[ty, tx] = rebind[tile.ElementType](src[r, c])   # different layouts -> rebind
barrier()                                            # before any thread reads
```

Capacity limits per block: compute capability 8.6 (RTX 3090) allows 99 KB per
block and 100 KB per SM (NVIDIA Ampere tuning guide). **Static** shared
allocations are capped at 48 KB on NVIDIA — verified: a 64 KB
`stack_allocation` fails at build time with `ptxas error ... uses too much
shared data (0x10000 bytes, 0xc000 max)`. Above 48 KB use dynamic shared
memory (verified with 96 KB on the 3090). The CUDA backend raises the
per-function dynamic cap to the device opt-in limit by itself
(`device_function.mojo`), so `MAX_DYNAMIC_SHARED_SIZE_BYTES` is accepted but
has no effect; passing it is harmless:

```mojo
from max.gpu.memory import AddressSpace, external_memory

# in the kernel
var s = external_memory[Float32, address_space=AddressSpace.shared, alignment=16]()
# at launch
ctx.enqueue_function[k](
    args..., grid_dim=G, block_dim=B,
    shared_mem_bytes=nbytes,
    # func_attribute=FuncAttribute.MAX_DYNAMIC_SHARED_SIZE_BYTES(...) is a no-op
)
```

More shared memory per block means fewer resident blocks per SM; see
[occupancy-launch-and-transfers.md](occupancy-launch-and-transfers.md).

## 2. Bank conflicts

NVIDIA: 32 banks of 4 bytes; successive 32-bit words map to successive banks.
A warp access is conflict-free when its 32 lanes touch 32 different banks (or
the same word — broadcast). Reading a **column** of a `[32][32]` float tile puts
all 32 lanes on one bank → 32-way serialization. Pad by one element:

```mojo
row_major[TILE, TILE + 1]()   # lane k reads word k*33 + j -> bank (k + j) % 32
```

AMD's HIP guide gives the same `[32][33]` padding advice for LDS; Apple's
threadgroup memory banking is not documented in a form checked here.

Measured (RTX 3090, 8192² f32 transpose, 32x8 threads, 32x32 tile):
unpadded 0.685 ms (783 GB/s), padded 0.681 ms (789 GB/s). The difference is
small because the kernel is DRAM-bound and the smem pipe absorbs the 32-way
conflicts; padding matters more once a kernel is shared-memory- or
latency-bound (GEMM inner loops, FFT, scans). Confirm with `ncu` metric
`l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` (needs counter
permission — `ERR_NVGPUCTRPERM` on this machine) or `rocprofv3` on AMD.

Alternatives to padding: XOR swizzling (`layout.swizzle`) keeps the tile
dense — needed when the tile feeds vector loads or tensor-core layouts. Owned
by the vendor skills.

## 3. Register tiling (GEMM ladder)

| Step | Loads per FMA | Measured 2048³ SGEMM (RTX 3090) |
|---|---|---|
| naive: each thread walks K in global | 2 global | 2.37 TFLOP/s |
| 32x32 smem tiles | 2 shared | 3.04 TFLOP/s |
| 64x64 block tile, BK=8, 4x4 per thread | 0.5 shared (8 loads / 16 FMA) | 12.8 TFLOP/s |

The jump comes from the register tile: per k-step a thread loads `TM + TN`
values and performs `TM * TN` FMAs. Code pattern (`examples/matmul_tiling.mojo`):

```mojo
var acc = stack_allocation[dtype](row_major[TM, TN]()).fill(0)  # registers
comptime for k in range(BK):
    comptime for i in range(TM):
        ra[i] = rebind[Sc](sa[k, trow * TM + i])   # A tile stored k-major
    comptime for j in range(TN):
        rb[j] = rebind[Sc](sb[k, tcol * TN + j])
    comptime for i in range(TM):
        comptime for j in range(TN):
            acc[i, j] = acc[i, j] + rebind[acc.ElementType](ra[i] * rb[j])
```

- All indices into the per-thread array must be compile-time (`comptime for`)
  or it spills to local memory.
- Storing the A tile transposed (`sa[k, m]`) makes the inner-loop reads
  contiguous across `i`.
- Next steps (not in the example): vectorized smem loads (`TM = TN = 8`,
  float4), double buffering with async copy, warp tiling, then tensor cores
  — `mojo-nvidia-optimization` / `mojo-amd-optimization`. Compare against
  the library GEMM in `linalg` (vendor BLAS is reachable through MAX's
  `_cublas` / `_rocblas` modules — `internal`, not exercised here).

## 4. Async global→shared copies

| API | Where | Status |
|---|---|---|
| `TileTensor.copy_from_async(src)` | `layout` | native |
| `copy_dram_to_sram_async[thread_layout=...]` | `layout.tile_io` | native (used by GPU puzzle 28) |
| `async_copy[size](src_ptr, dst_ptr)` | `max.gpu.memory` | native, raw pointers, 4/8/16 bytes |
| `async_copy_commit_group()` / `async_copy_wait_group(n)` / `async_copy_wait_all()` | `max.gpu.memory` | native |

Portability (from `max/mojo/max/gpu/memory/memory.mojo` @ pinned commit):

- NVIDIA sm_80+: `cp.async` — truly asynchronous; overlap a stage's load with
  the previous stage's math (double buffering), then
  `async_copy_wait_group(n)` / `wait_all` **and** `barrier()` before reading.
- AMD and Apple: `async_copy` is implemented as plain loads and stores
  (`TODO(KERN-1249)`), and the wait functions compile to nothing when the
  target plugin has no hook. Code stays correct and portable, but there is no
  overlap — expect no speedup from pipelining on those targets.
- Always keep the `barrier()`: the wait only covers the calling thread's
  copies.

## Sources

- NVIDIA CUDA C++ Programming Guide, "Shared Memory" (banks, compute capability 8.x) — https://docs.nvidia.com/cuda/cuda-c-programming-guide/
- NVIDIA Ampere GPU Architecture Tuning Guide (8.6: 100 KB smem/SM, 99 KB/block, 48 warps/SM, 16 blocks/SM) — https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html
- NVIDIA Developer Blog, "An Efficient Matrix Transpose in CUDA C/C++" — https://developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc/
- AMD HIP "Performance guidelines" (LDS banks, `[32][33]` padding) — https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/performance_guidelines.html
- Mojo GPU Puzzles 16 (tiled matmul), 28 (async copy), 32 (bank conflicts) — https://puzzles.modular.com/ ; source at `.research/mojo-gpu-puzzles` (commit 04581bf, current `def`/`max.gpu` syntax)
- `max/mojo/max/gpu/memory/memory.mojo` (`async_copy`, wait functions), `max/kernels/src/layout/tile_tensor.mojo`, `max/kernels/src/layout/tile_io.mojo` — modular/modular @ d2c19f4acb126a0de9b2f555aad60716e4d422e7
- Measurements: `examples/transpose_smem_tiling.mojo`, `examples/matmul_tiling.mojo` (RTX 3090, Mojo 1.4.0.dev2026121718)
