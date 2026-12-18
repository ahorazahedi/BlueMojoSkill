# Verifying and profiling Mojo kernels for Apple GPUs

## 1. Build for Apple on any host (verified on Linux)

| Goal | Command / API | Notes |
|---|---|---|
| Per-kernel AIR bitcode + host bitcode | `mojo build --target-accelerator apple-m4 --emit air -o k.air k.mojo` | Runs the Metal IR verifier: catches `float64` and other Metal-illegal IR. |
| Readable IR per kernel | `mojo build --target-accelerator apple-m4 --emit llvm -o k.ll k.mojo` → `k_<kernel>.metal.ll` | **Unoptimized; skips the Metal verifier** (a Float64 kernel passed this). |
| In-program check | `compile_info[kernel, target=get_gpu_target["apple-m4"]()]().asm` | Default `.asm` emission is optimized AIR text and does run the verifier. `emission_kind="llvm"` does not. |
| Dump at launch on a Mac | `mojo run -D DUMP_GPU_VENDOR_IR=true k.mojo` (AIR), `-D DUMP_GPU_LLVM=true` | Apple has no `asm` form (`_dump.mojo`). Untested on a Mac. |

What to check in the AIR text: `air.simd_shuffle*` for warp ops,
`air.wg.barrier` for `barrier()`, `addrspace(3)` for threadgroup memory,
`air.simdgroup_matrix_*` for MMA, absence of `double`, and the kernel's
`air.max_*` / `metal.*` attributes. The emitted module declares
`air64-apple-macosx15.0.0` and Metal language 3.2 for non-metal4 targets
(observed with `apple-m4`).

## 2. Run-time capture: Metal GPU trace (`.gputrace`)

MAX's driver exposes Metal's programmatic capture. Status: **internal**
(underscore names in `max.gpu.host`), present at the pinned commit and covered
by Modular's `test_metal_capture.mojo`:

```mojo
from max.gpu.host import (
    DeviceContext, _start_metal_trace_capture, _end_metal_trace_capture,
    _set_metal_gpu_print_enabled,
)

if ctx.api() == "metal":
    _start_metal_trace_capture(ctx, "run.gputrace")   # raises unless MTL_CAPTURE_ENABLED=1 at launch
    ctx.enqueue_function[kernel](...)
    _end_metal_trace_capture(ctx)                      # finalizes the trace
```

```bash
MTL_CAPTURE_ENABLED=1 ./app       # then open run.gputrace in Xcode
```

- Metal refuses to overwrite an existing trace; use a fresh path.
- GPU `print` (os_log) state makes captures non-replayable; while a capture
  is active print output is suppressed. `_set_metal_gpu_print_enabled(ctx,
  False)` also removes per-command-buffer log state, which the source says
  avoids `os_log` overhead **during performance measurement** — turn it off
  when timing kernels that contain `print`.
- On non-Metal contexts these calls raise (checked on an RTX 3090 in
  `examples/metal_offline_codegen_check.mojo`). The capture itself is
  untested here (no Mac).

The `.gputrace` opens in Xcode's Metal debugger, which shows per-dispatch
GPU time and shader performance counters.

## 3. Timeline profiling with Instruments

> **Unverified (no Mac available):** Apple's `xctrace` CLI records any
> process with the Metal System Trace template:
>
> ```bash
> pixi run mojo build -o app kernel.mojo
> xcrun xctrace record --template 'Metal System Trace' --output app.trace --launch -- ./app
> open app.trace        # Instruments
> ```
>
> A `mojo build` binary is an ordinary macOS executable that drives Metal
> through the framework, so it should appear like any Metal app, but this
> was not tried. Profile the built binary, not `mojo run`, so JIT compilation
> is not in the trace.

## 4. Timing

Use `ctx.execution_time` / `max.benchmark.bencher_iter_custom` (see
`mojo-gpu-fundamentals`), warm up first (the first launch compiles the
metallib and creates the pipeline state), disable GPU print, and report chip
(including core count: M4 vs M4 Pro/Max), macOS and Xcode versions with every
number. Apple GPUs throttle under sustained load on fanless machines; repeat
runs and report the spread.

## Sources

- `modular/modular@d2c19f4a`: `max/mojo/max/gpu/host/_legacy/_metal_capture.mojo`, `max/mojo/max/_driver/max_license/device_context_dispatch/metal_capture.mojo`, `max/mojo/test/gpu/host/test_metal_capture.mojo`, `max/mojo/max/gpu/host/_dump.mojo`, `Mojo/docs/site/releases/v1.2.0.md` (`--emit air`)
- Apple, "Capturing a Metal workload programmatically": https://developer.apple.com/documentation/xcode/capturing-a-metal-workload-programmatically
- Apple, "Analyzing the performance of your Metal app": https://developer.apple.com/documentation/xcode/analyzing-the-performance-of-your-metal-app
- `xctrace` man page (`man xctrace` on macOS with Xcode installed)
- Toolchain checks: Mojo 1.4.0.dev2026121718 on Linux (`--emit air`, `--emit llvm`, `compile_info` for Apple targets; capture helpers raise on CUDA)
