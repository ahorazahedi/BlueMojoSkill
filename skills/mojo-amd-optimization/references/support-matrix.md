# AMD support matrix in Mojo/MAX

What Mojo can target on AMD, and what each target implies for kernel design.
Everything below was checked against the pinned toolchain
(`mojo build --print-supported-accelerators`, Mojo 1.4.0.dev2026121718) and
the `modular/modular` source at `d2c19f4a`. **No AMD hardware was used**; the
Mojo-side facts are from source and cross-compilation, and the hardware
columns are from AMD documents.

## Targets Mojo accepts

`--target-accelerator` value → Mojo family → wave size Mojo compiles for.

| Arch target (alias) | Product | Mojo family / `GPUInfo.version` | Wave (`WARP_SIZE`) | Listed on Modular's compatibility page |
|---|---|---|---|---|
| `gfx90a` (`mi250x`) | MI250X | CDNA2 | 64 | yes |
| `gfx942` (`mi300x`) | MI300X, MI325X | CDNA3 | 64 | yes (MI300X, MI325X) |
| `mi300a` (explicit only) | MI300A APU | CDNA3, 228 CUs | 64 | no (target exists) |
| `gfx950` (`mi355x`) | MI355X | CDNA4 | 64 | yes |
| `gfx1250` (`mi455x`) | MI455X | CDNA5 | **32** | no (target exists) |
| `gfx1030`, `gfx1033` | RX 6900, Van Gogh/Steam Deck | RDNA2 | 32 | yes |
| `gfx1100`–`gfx1103` | RX 7900/7800/7600, 780M | RDNA3 | 32 | yes |
| `gfx1150`–`gfx1152` | 880M/890M, 8060S, 860M | RDNA3.5 | 32 | yes |
| `gfx1200`, `gfx1201` | RX 9060, RX 9070 | RDNA4 | 32 | yes |

Key consequences:

- Wave size is chosen per target by the MAX HIP plugin: `64 if arch.startswith("gfx9") else 32`.
  So CDNA2–4 are wave64, **RDNA and CDNA5 are wave32**. RDNA hardware can run
  wave64 too (AMD lists "32 or 64"), but Mojo compiles RDNA for wave32.
  Verified: the `.amdgcn` metadata says `.wavefront_size: 64` for gfx942/gfx950
  and `32` for gfx1100.
- `gfx942` resolves to the MI300X `GPUInfo` (304 CUs). MI325X has the same CU
  count, so that is harmless; MI300A (228 CUs, unified HBM) is only selected by
  the explicit `mi300a` value because the ISA is identical.
- Software: AMD GPU driver 6.3.3+; MI355X needs ROCm 7.0+ (Modular
  hardware-compatibility page). Mojo finds the GPU by loading `libamdhip64.so`.
- Modular's note: "No GPU has full kernel coverage" — your own kernels run on
  every listed GPU, but some built-in MAX kernels may not.

## Hardware facts that change kernel design

From AMD's ROCm GPU-architecture table (not measured here):

| | MI355X (gfx950) | MI325X / MI300X (gfx942) | MI250X (gfx90a) | RX 7900 XTX (gfx1100) | RX 9070 XT (gfx1201) |
|---|---|---|---|---|---|
| CUs | 256 (32/XCD) | 304 (38/XCD) | 220 (110/GCD) | 96 | 64 |
| LDS per CU | **160 KiB** | 64 KiB | 64 KiB | 128 KiB | 128 KiB |
| L2 | 32 MiB (4/XCD) | 32 MiB (4/XCD) | 16 MiB (8/GCD) | 6 MiB | 8 MiB |
| Infinity Cache | 256 MiB | 256 MiB | – | 96 MiB | 64 MiB |
| VRAM | 288 GiB HBM3E | 256 GiB HBM3E / 192 GiB HBM3 | 128 GiB | 24 GiB | 16 GiB |
| Peak memory BW (AMD) | 8 TB/s | 6 TB/s / 5.3 TB/s | – | – | – |

Mojo's own `GPUInfo` table (`max._plugin.hip.targets`) is what
`ctx.default_device_info` / `get_gpu_info[...]()` return and what MAX kernels
size themselves against: CDNA2/3 64 KiB shared memory per CU, CDNA4 160 KiB,
CDNA5 320 KiB, RDNA 32 KiB (smaller than AMD's 128 KiB figure — treat
Mojo's RDNA number as a conservative default, not a hardware limit), max
1024 threads per block for every family.

## Feature availability by family (Mojo API level)

| Feature | CDNA2 | CDNA3 | CDNA4 | CDNA5 | RDNA3/3.5 | RDNA4 | Status |
|---|---|---|---|---|---|---|---|
| `mma()` f16/bf16→f32 | MFMA | MFMA | MFMA (+K=32 shapes) | WMMA | WMMA | WMMA | native |
| `mma()` fp8 | – | `float8_e4m3fnuz`/`e5m2fnuz` | OCP `e4m3fn`/`e5m2` | yes | none | OCP | native; pick dtype with `get_amd_fp8_dtype()` |
| `AMDBufferResource` buffer load/store | yes | yes | yes | not verified (gets the gfx9 descriptor word) | yes | yes | native, AMD-only low-level (`max.gpu.intrinsics`) |
| Async global→LDS DMA (`load_to_lds`, `global_load_to_lds_async`) | yes | yes | yes, 12/16 B | no (TDM instead) | no | no | native, AMD-only low-level |
| `s_waitcnt`, `s_waitcnt_barrier` | yes | yes | yes | – | **no** (CDNA-only assert) | **no** | native, AMD-only |
| `schedule_barrier`, `schedule_group_barrier`, `s_setprio` | yes | yes | yes | yes | yes | yes | native, AMD-only |
| `ds_read_tr16_b64`, `permlane_swap`, `cvt_pk_fp8_f32_raw` | – | – | yes | – | – | – | native, CDNA4-only low-level |
| `s_wait_*cnt`, `s_barrier_signal/wait`, `s_setprio_inc_wg`, TDM | – | – | – | yes | – | – | native, CDNA5-only (emulator-validated per source comments) |
| `named_barrier`, TMA, WGMMA, clusters, `mbarrier` | – | – | – | – | – | – | unsupported (NVIDIA-only asserts) |
| `async_copy` / `GenericToSharedAsyncTileCopier` | sync fallback | sync fallback | sync fallback | | sync fallback | sync fallback | native, but not async on AMD |

`async_copy` falling back to synchronous loads/stores on AMD (and Apple) is
stated in the v1.0.0b1 changelog: a "cp.async-style" pipeline written for
NVIDIA gives no overlap on AMD. Use the AMD async LDS DMA path or
register double-buffering instead (see `memory-and-sync.md`).

## Verifying without hardware

```bash
mojo build --print-supported-accelerators          # the table above
mojo build --target-accelerator gfx942 --emit asm -o out.s kernel.mojo
#   -> out.s plus one <out>_<kernel>.amdgcn sidecar per kernel (ISA + metadata)
```

or, inside a program, `compile_info[kernel, target=get_gpu_target["gfx950"]()]().asm`
(from `std.compile` and `max.gpu.host.info`). Both work on a Linux box with no
ROCm install; `examples/amd_offline_codegen_check.mojo` and
`scripts/amdgpu_kernel_resources.py` use them.

## Sources

- https://rocm.docs.amd.com/en/latest/reference/gpu-arch-specs.html (CUs, LDS, caches, VRAM, wave size)
- https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html , https://amd.com/en/products/accelerators/instinct/mi300/mi325x.html , https://amd.com/en/products/accelerators/instinct/mi300.html (peak memory bandwidth)
- https://rocm.docs.amd.com/en/latest/release/gpu_os_support.html (linked by Mojo's arch error message)
- `modular/modular@d2c19f4a`: `max/docs/site/gpu/hardware-compatibility.mdx`; `max/mojo/max/_plugin/hip/targets.mojo` (targets, `GPUInfo` families); `max/mojo/max/_plugin/hip/__init__.mojo` (wave size rule, barrier); `Mojo/stdlib/std/sys/info.mojo` (`_is_amd_*`, `_cdna_version`); `max/mojo/max/gpu/compute/mma.mojo` (`get_amd_fp8_dtype`); `max/mojo/max/gpu/sync/sync.mojo`; `max/mojo/max/gpu/intrinsics.mojo`; `Mojo/docs/site/releases/v1.0.0b1.md` (async_copy fallback)
- Toolchain: `mojo build --print-supported-accelerators`, Mojo 1.4.0.dev2026121718
