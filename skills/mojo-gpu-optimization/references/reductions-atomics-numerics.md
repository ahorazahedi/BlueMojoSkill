# Reductions, atomics contention, mixed-precision accumulation

## 1. Primitive ladder (all `native`, `max.gpu.primitives`)

| Level | Call | Notes |
|---|---|---|
| thread | `acc += v` on `SIMD[dtype, W]`, then `acc.reduce_add()` | do as much work as possible here (grid-stride) |
| warp | `warp.sum(v)`, `warp.max`, `warp.min`, `warp.reduce[warp.shuffle_down](v, fn)`, `warp.prefix_sum` | result broadcast to all lanes; width = `WARP_SIZE` of the target |
| sub-warp | `warp.lane_group_sum[num_lanes=...]`, `lane_group_max/min` | groups smaller than a warp (e.g. rows of 8 lanes) — check signature in `warp.mojo` |
| block | `block.sum[block_size=TPB, broadcast=False](v)`, `block.max`, `block.min`, `block.broadcast`, `block.prefix_sum` | uses warp ops + one smem slot per warp internally; 2-D/3-D overloads take `block_dim_x/y/z` |
| grid | write one partial per block, second launch reduces partials | deterministic; no float atomics |

`from max.gpu.primitives import warp, block` then `warp.sum(...)`,
`block.sum[...](...)`. `block.sum` needs the block size as a **compile-time**
parameter that matches the launch `block_dim`.

## 2. Measured progression (RTX 3090, 32 Mi float32 = 128 MiB)

`examples/reduction_progression.mojo`, both passes timed, Bench mean:

| Variant | Time | GB/s |
|---|---|---|
| shared-memory tree, 1 element/thread, grid = N/256 | 0.468 ms | 287 |
| grid-stride (82x8 blocks) + vec4 loads + `warp.sum` + per-warp smem | 0.157 ms | 858 |
| same loop + `block.sum` | 0.156 ms | 858 |

The library `block.sum` is as fast as the hand-written warp version; use it.
The tree version loses because each thread loads one scalar, half the threads
idle per level, and it issues `log2(256) = 8` barriers per 1 KB of input.

## 3. Float atomics are a CAS loop on NVIDIA (measured)

`Atomic.fetch_add` on `Float32` emitted (PTX via `dump_kernel[..., asm=True]`):

```text
default ordering (sequential):  fence.sc.sys; atom.relaxed.sys.global.cas.b32 ...; fence.acq_rel.sys
Ordering.relaxed:               atom.relaxed.sys.global.cas.b32 ...
Atomic[Float32, scope="device"]: same, with .gpu instead of .sys
Int32 fetch_add, relaxed:       atom.relaxed.sys.global.add.u32   (native add, no CAS)
```

Microbenchmark, 65 536 threads adding to **one** address (RTX 3090):

| Op | ns per atomic (amortized) |
|---|---|
| Float32, default (seq_cst, system scope) | ~3600 |
| Float32, relaxed, `scope="device"` | ~4100 |
| Int32, relaxed, `scope="device"` | 0.14 |

So per-element float atomics on a hot address are ~10⁴x slower than integer
ones; at ~3.6 µs each, a 4 Mi-element "one atomic per element" sum would
take about 15 s (4 Mi × 3.6 µs; an estimate, not a measured run).

Rules:

- Never reduce with per-element float atomics. Privatize: reduce in
  registers → warp → block, then one write per block (and a second pass), or
  one atomic per block if the number of blocks is small (hundreds).
- Defaults: `Atomic.fetch_add` uses `Ordering.sequential` on CUDA/HIP
  plugins (`relaxed` on Metal) and system scope. Pass
  `fetch_add[ordering=Ordering.relaxed]` when you only need the sum, and
  `Atomic[T, scope="device"]` for device scope. `scope="gpu"` is rejected by
  the NVPTX backend (`does not support syncscope "gpu"`).
- Histograms with many bins: privatize per block in shared memory
  (`Atomic` on an `AddressSpace.shared` pointer), then merge.
- Atomic float sums are order-nondeterministic; two-pass partials are
  deterministic for a fixed grid.

> **Unverified:** AMD and Apple lowering of float `fetch_add` (not run here;
> AMD has native float atomics on CDNA, so the CAS cost may not apply).

## 4. Mixed precision: narrow storage, fp32 accumulation

Formats, tolerances and stable summation algorithms are owned by
`mojo-numerical-computing`; this section covers only the GPU kernel pattern.

- Load `float16`/`bfloat16` (twice the elements per 16-byte vector: `simd_width_of`
  gives 8 on sm_86), convert, accumulate in `float32`, cast once on store:

  ```mojo
  var acc = SIMD[.float32, W](0)
  acc += rebind[SIMD[.bfloat16, W]](xv[i]).cast[.float32]()
  ...
  out[j] = rebind[out.ElementType](total.cast[.bfloat16]())
  ```

- fp16 has an 11-bit significand: a running fp16 sum stops growing once it
  reaches 2048 × the addend size; bf16 (8-bit significand) much earlier. Even
  fp32 sequential accumulation drifts for long sums — tree / pairwise order
  (what warp/block reductions do) keeps the error small: the reduction example
  shows relative error ≈ 4e-8 vs a float64 reference for 32 Mi values.
- Softmax/norm style kernels: also subtract the max before `exp`, and keep the
  running max and sum in fp32.
- Check numerics against float64 on the CPU with a relative tolerance chosen
  from the accumulation length, not `==`.

## Sources

- `max/mojo/max/gpu/primitives/warp.mojo`, `primitives/block.mojo` (signatures of `sum`, `max`, `lane_group_*`, `prefix_sum`) — modular/modular @ d2c19f4acb126a0de9b2f555aad60716e4d422e7
- `Mojo/stdlib/std/atomic/atomic.mojo` (`fetch_add`, `Ordering`, `scope`), `Mojo/stdlib/std/_plugin/_trait.mojo` (`default_atomic_ordering = Ordering.sequential`), `_plugin/metal/metal_plugin.mojo` (relaxed) — same commit
- Mark Harris, "Optimizing Parallel Reduction in CUDA", NVIDIA — https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf
- NVIDIA CUDA C++ Programming Guide, atomic functions and memory scopes — https://docs.nvidia.com/cuda/cuda-c-programming-guide/
- IEEE 754 binary16 / bfloat16 formats; Higham, "The accuracy of floating point summation", SIAM J. Sci. Comput. 1993 — https://doi.org/10.1137/0914050
- Mojo GPU Puzzles 12, 24–27 (warp/block primitives) — https://puzzles.modular.com/
- Measurements: `examples/reduction_progression.mojo`; atomics microbenchmark (throwaway scratch file, kernel bodies shown above), RTX 3090, Mojo 1.4.0.dev2026121718
