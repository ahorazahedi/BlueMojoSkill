# Apple silicon GPU (Metal) support matrix in Mojo/MAX

Checked against the pinned toolchain (Mojo 1.4.0.dev2026121718) and
`modular/modular@d2c19f4a`. **No Mac was used**: Apple-target claims come
from source, changelogs and cross-compiling to Apple AIR on Linux.

## Hardware and software

| Item | Value | Source |
|---|---|---|
| Chips you can program | M1–M5 (Modular compatibility page); the toolchain also has `apple-m6` targets (added in 1.3) | hardware-compatibility.mdx, `--print-supported-accelerators` |
| Arch targets | `apple-m1` … `apple-m6`, each also as `apple-mN-metal4` | `--print-supported-accelerators` |
| Metal 4 targets | need macOS 26+; required for `mma()` (see below) | same |
| OS / tools | macOS 15 (Sequoia)+, Xcode 16+; after an OS/Xcode upgrade you may need `xcodebuild -downloadComponent MetalToolchain` | hardware-compatibility.mdx |
| M1 caveat | "general GPU programming and many basic models work, but some kernels that work on later Apple silicon fail" | hardware-compatibility.mdx |
| Detection | Metal framework, no extra driver; `ctx.api() == "metal"` | same; `DeviceContext.api()` |
| Default target | the detected chip; targets prefer the `-metal4` variant when the installed toolchain supports it | v1.0.0b1 changelog |
| Building | the in-tree metallib writer is now the default (set `MODULAR_METAL_INTREE_METALLIB=0` to use `xcrun metal`); Apple kernels can be built on hosts without the Metal toolchain (1.3) | nightly changelog, v1.3.0 |

Target properties Mojo compiles against (`AppleMetalFamily` in
`max/_plugin/metal/targets.mojo`): SIMD-group (`WARP_SIZE`) 32, max 1024
threads per threadgroup, 32 KiB threadgroup memory, triple
`air64-apple-macosx`. These match Apple's Metal feature-set tables for
Apple-family GPUs. `GPUInfo.sm_count` (what `ctx.default_device_info` and
`get_gpu_info()` return) is a fixed table value (8 for M1, 10 for M2–M6) and
does **not** describe Pro/Max/Ultra parts; do not size persistent grids from
it. The device query is `ctx.device().multiprocessor_count()` (not run on
Apple hardware here).

## What works, what doesn't (Mojo API level)

| Feature | Apple GPU status | Evidence |
|---|---|---|
| Kernels, `DeviceContext`, buffers, `TileTensor`, `barrier()` | native | example compiles for apple-m1/m4 |
| `warp.sum/max/min/shuffle_{idx,up,down,xor}`, `warp.vote` | native (AIR `simd_shuffle*`, 32-bit `simd_ballot`); `bfloat16` is shuffled as packed 32-bit | `max/_plugin/metal/__init__.mojo` |
| `syncwarp()` | execution barrier only (no memory fence); lane masks ignored | same; v0.25.7 changelog |
| Threadgroup memory (`AddressSpace.shared`), `external_memory` (dynamic) | native (dynamic since 1.0.0b1) | changelog; AIR `addrspace(3)` |
| `float64` | **unsupported** — rejected when the Metal IR is verified | `supports_float64 = False`; tested: `LLVM ERROR: Failed to verify LLVM IR for Metal` |
| Atomic RMW (`Atomic.fetch_add`, …) | **32-bit types only**; 64-bit fails to compile ("Atomic operation is not supported for this type on Apple GPU") | `supports_atomic_rmw`; tested with Int64 |
| Atomic default ordering | `relaxed` (Metal has no release ordering) | `default_atomic_ordering`; v1.0.0b1 |
| float32 subnormals | flushed to zero | `flushes_subnormals` |
| `bfloat16` math | `sqrt/rsqrt/sin/cos/pow` use AIR intrinsics via an f32 round-trip (no AIR bf16 overloads) | `metal_plugin.mojo` |
| `assert` / `debug_assert` in kernels | **disabled** on Apple (FIXME MSTDL-1888) | `supports_assertions = False` |
| `abort(msg)` | message silently suppressed | v1.0.0b1 changelog |
| `print()` | works via `os_log`, Float32-only formatter; `_printf` prints the format string only | v1.0.0b1 changelog |
| Prefetch hints | dropped (no Metal prefetch) | `_drop_prefetch` |
| Generic address space | **none** — pointers must carry their real address space | `has_generic_address_space = False` |
| `async_copy`, `GenericToSharedAsyncTileCopier` | falls back to synchronous loads/stores | v1.0.0b1 changelog |
| `mma()` (portable matrix MMA) | only `apple-m5-metal4` / `apple-m6-metal4`; 16×16×16; fails to compile on `apple-m5` and `apple-m4-metal4` (tested) | `mma.mojo` dispatch |
| 8×8 `simdgroup_matrix` | all generations, via internal `_mma_apple_8x8` | `mma_apple.mojo` |
| Edge-masked vector loads | M5+ only, `max.gpu.memory.masked_load_apple` | internal |
| Cluster ids, TMA, WGMMA, `named_barrier`, `mbarrier`, AMD `s_waitcnt`… | **unsupported** (NVIDIA/AMD-only asserts) | sync.mojo |
| `MAX_THREADS_PER_BLOCK_METADATA` | maps to Metal `max_total_threads_per_threadgroup` | `max/gpu/globals.mojo` |
| MAX graphs | initially "not yet enabled" (0.25.6); the current compatibility page says compatible GPUs run "your own Mojo GPU code, MAX graphs, and many models", with incomplete kernel coverage | changelog vs hardware-compatibility.mdx |

`grid_dim` on Apple is derived as `threads_per_grid / threads_per_threadgroup`
(Metal reports threads, not threadgroups); it is correct for launches made
through `enqueue_function`.

## Sources

- `modular/modular@d2c19f4a`: `max/docs/site/gpu/hardware-compatibility.mdx`, `Mojo/docs/site/requirements.mdx`, `Mojo/docs/site/releases/{v0.25.6,v0.25.7,v1.0.0b1,v1.2.0,v1.3.0}.md`, `Mojo/docs/site/nightly-changelog.md`, `Mojo/stdlib/std/_plugin/metal/metal_plugin.mojo`, `max/mojo/max/_plugin/metal/{__init__,targets}.mojo`, `max/mojo/max/gpu/compute/{mma.mojo,arch/mma_apple.mojo}`, `max/mojo/max/gpu/memory/masked_load_apple.mojo`, `max/mojo/max/gpu/globals.mojo`, `Mojo/stdlib/std/sys/info.mojo`
- https://max.modular.com/gpu/hardware-compatibility/ (published version of the compatibility page)
- https://mojolang.org/releases/
- Apple Metal feature set tables: https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf
- Toolchain checks (Mojo 1.4.0.dev2026121718, Linux): `--print-supported-accelerators`; `compile_info` / `mojo build --emit air` for apple-m1/m4/m5/m5-metal4/m4-metal4 (float64, Int64 atomic, `mma`)
