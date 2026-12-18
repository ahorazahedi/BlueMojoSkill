# Occupancy, divergence, launch overhead, fusion, host transfers, streams

## 1. Occupancy: what limits it and how to read it in Mojo

Resident blocks per SM = min over: max blocks/SM, max warps/SM ÷ warps per
block, register file ÷ (registers/thread × threads/block), shared memory/SM ÷
smem per block. Compute capability 8.6 (RTX 3090): 16 blocks, 48 warps
(1536 threads), 64 K 32-bit registers, 100 KB shared memory per SM.

Read the kernel's resources (`internal`: the underscore parameter may change):

```mojo
from max.gpu.host import dump_kernel
dump_kernel[my_kernel, _ptxas_info_verbose=True]()   # prints "Used N registers, M bytes smem"
dump_kernel[my_kernel, asm=True]()                   # PTX / AMDGCN to stdout
```

Ask the driver (`native`; raises if the backend has no occupancy query):

```mojo
var f = ctx.compile_function[my_kernel]()
var blocks = f.occupancy_max_active_blocks_per_multiprocessor(256, 0)  # block size, dyn smem bytes
```

Measured on the RTX 3090 for `examples/matmul_tiling.mojo`:

| Kernel | Registers | Static smem | Block | Blocks/SM (query) | Warps/SM |
|---|---|---|---|---|---|
| `mm_naive` | 40 | 0 | 256 | — | — |
| `mm_smem` | 36 | 8 KB | 1024 | 1 | 32 / 48 |
| `mm_regtile` | 48 | 4 KB | 256 | 5 | 40 / 48 (register-limited: 48×256 = 12 288 regs/block) |

Occupancy is a means, not a goal: `mm_regtile` has lower parallelism per SM
than a 1024-thread block would, and is 4.2x faster than `mm_smem` because
each thread does more independent work (ILP) from registers. Raise occupancy
when the kernel is latency-bound with little ILP (streaming with dependent
loads, gathers); trade it away for register tiles in compute-bound kernels.

Block size guidance (vendor docs): a multiple of the warp/wavefront size
(`WARP_SIZE`: 32 NVIDIA / RDNA / CDNA5, 64 CDNA2–4); 128–256 threads is the usual
starting point (AMD HIP guide); tune with a sweep, not by reasoning alone.

Device facts at runtime: SM count from `ctx.device().multiprocessor_count()`;
other limits from `ctx.device().get_attribute(DeviceAttribute.X)`
(`MAX_SHARED_MEMORY_PER_BLOCK_OPTIN`, `MAX_REGISTERS_PER_MULTIPROCESSOR`, ...).
Not `ctx.default_device_info.sm_count`: it is a compile-target table value
(see the SKILL.md pitfalls).

## 2. Divergence

Lanes of a warp that take different branches execute both paths serially.

- Boundary checks (`if i < N`) diverge only in the last warp — harmless.
- Thread-index-dependent work splits (`if tid % 2 == 0`) waste half the warp;
  remap so whole warps take the same branch (`if tid < active` in a tree
  reduction keeps active lanes contiguous).
- Data-dependent loops (variable-length rows): assign one warp per row or sort
  work by length.
- `comptime if` costs nothing at run time; prefer it for target/shape cases.

## 3. Launch overhead and fusion

Measured on the RTX 3090 (`../mojo-kernel-benchmarking/examples/gpu_bench_iter_custom.mojo`):
a 1 MiB saxpy takes 2.6 µs per launch back-to-back in a loop but 7 µs when
each launch is followed by `ctx.synchronize()`; the very first launch of a
kernel took 96 µs (module load).

- Back-to-back launches on one stream pipeline; a host `synchronize()` per
  launch adds round-trip latency. Synchronize once per batch.
- Fuse elementwise chains (`y = act(a*x + b)`) into one kernel: each unfused
  stage re-reads and re-writes the whole tensor from DRAM.
- Fuse the epilogue of a reduction/GEMM (bias, activation, cast) into the
  final store.
- Many tiny launches: batch work so each launch runs ≥ tens of µs, or capture
  a graph (`DeviceGraph`/`DeviceGraphBuilder` exist in `max.gpu.host`;
  **Unverified** here — not exercised).

## 4. Host↔device transfers

- `ctx.enqueue_create_host_buffer[dtype](n)` returns **page-locked (pinned)**
  memory (documented in `device_context.mojo`): DMA can read it directly, and
  it is required for copies to be truly asynchronous with respect to the host.
  Pageable sources (`List`) are staged by the driver.
  > **Unverified:** pinned vs pageable bandwidth was not measured here;
  > direction from NVIDIA's best-practices guide (pinned is faster).
- Pinned memory is a scarce OS resource; allocate once and reuse.
- Prefer one large copy to many small ones; keep data resident on the device
  across kernels; generate inputs on device (`enqueue_fill`, init kernels)
  when possible.
- Keep host buffers alive until the copy that reads them has completed
  (`ctx.synchronize()` then `_ = buf^`) — mojo-syntax "Heap buffers".

## 5. Streams and events (overlap)

`DeviceContext` is one stream of execution. For more queues on the same
device (verified to compile and run on the 3090):

```mojo
var s2 = ctx.create_stream()            # DeviceStream (priority= optional)
var ev = ctx.create_event()
ctx.stream().record_event(ev)           # default stream marks a point
s2.enqueue_wait_for(ev)                 # s2 waits for it on the device
var f = ctx.compile_function[kernel]()  # streams launch compiled functions
s2.enqueue_function(f, args..., grid_dim=G, block_dim=B)
s2.synchronize()
```

`DeviceStream.enqueue_function[kernel](...)` with the kernel as a parameter
does **not** resolve for a plain kernel; compile first, as above. Copies are
issued through a `DeviceContext` (`enqueue_copy`); a second
`DeviceContext(device_id=0)` gives another context on the same GPU.

> **Unverified:** actual copy/compute overlap was not traced with nsys here.
> `DeviceEvent` exposes `synchronize()` but no elapsed-time query, so events
> are for ordering, not timing (time with `Bench`, see the benchmarking skill).

## Sources

- NVIDIA Ampere GPU Architecture Tuning Guide (8.6 limits) — https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html
- NVIDIA CUDA C++ Best Practices Guide (occupancy, pinned memory, async transfers, divergence) — https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/
- AMD HIP "Performance guidelines" (wavefront 64/32, 128–256 threads, occupancy) — https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/performance_guidelines.html
- `max/mojo/max/_driver/max_license/device_context_dispatch/device_context.mojo` (`create_stream`, `create_event`, `enqueue_create_host_buffer` pinned docstring, `compile_function`), `device_function.mojo` (`occupancy_max_active_blocks_per_multiprocessor`), `host_types.mojo` (`DeviceStream`, `DeviceEvent`), `max/mojo/max/gpu/host/_dump.mojo` (`dump_kernel`), `max/mojo/max/gpu/host/_legacy/device_attribute.mojo` — modular/modular @ d2c19f4acb126a0de9b2f555aad60716e4d422e7
- Mojo GPU Puzzles 22 (fusion), 31 (occupancy) — https://puzzles.modular.com/
- Measurements: `examples/matmul_tiling.mojo` + scratch `dump_kernel`/occupancy query, `../mojo-kernel-benchmarking/examples/gpu_bench_iter_custom.mojo` (RTX 3090, Mojo 1.4.0.dev2026121718)
