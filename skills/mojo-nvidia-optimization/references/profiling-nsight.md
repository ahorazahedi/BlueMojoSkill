# Profiling standalone Mojo GPU programs with Nsight Systems / Compute

Upstream `profile-model` covers `max generate --profile`, serving, and the
generic `nsys`/`ncu` workflow. This file covers what differs for a plain
`mojo build` binary. Both tools are `external`.

## Build first, profile the binary

`mojo run` JIT-compiles inside the profiled process and pollutes the trace.
Build once, then profile the executable:

```bash
pixi run mojo build --debug-level=line-tables my_kernel.mojo -o my_kernel   # line tables → ncu source view
nsys profile --trace=cuda,nvtx -o prof --force-overwrite=true ./my_kernel
nsys stats --report cuda_gpu_kern_sum --timeunit msec prof.nsys-rep
```

`scripts/nv_kernel_tool.sh nsys|ncu|ptx ...` wraps these (run with `--help`).

## Kernel names

Default symbol: `<module>_<function>_<mangled comptime params>_<hash>`, e.g.
`tc_tc_matmul_SIMD_DType_int6A6AcB6A6AcBuAsAgA_0987091d1381bb8c`. Different
instantiations of the same generic kernel differ **only in the hash**, so a
`cuda_gpu_kern_sum` table cannot tell them apart. Fix: name the kernel with
an interpolated t-string (internal, `__`-prefixed, used across `max/kernels`):

```mojo
@__name(t"tc_matmul_bf16_{M}x{N}x{K}_s{STAGES}")
def tc_matmul[M: Int, N: Int, K: Int, STAGES: Int](...): ...
```

Verified: nsys then shows `tc_matmul_bf16_4096x4096x4096_s3_278feeee`
(a short hash is still appended). Filter ncu with `-k regex:tc_matmul_bf16_4096`.

## NVTX ranges from Mojo host code — verified

```mojo
from max.runtime.tracing import Trace, TraceLevel
with Trace[TraceLevel.OP]("my_region"):
    ctx.enqueue_function[k](...)
    ctx.synchronize()
```

Ranges are emitted **only when compiled with a define**:
`mojo build -D MODULAR_ENABLE_GPU_PROFILING=1` (or
`-D MODULAR_ENABLE_GPU_PROFILING_DETAILED=1` to append the `detail` string),
and `libnvToolsExt.so` must be loadable (searched in
`/usr/local/cuda/lib64` etc.). Verified: `nsys stats --report nvtx_sum`
lists `my_region`. Without `-D` the `with` block costs nothing and shows
nothing. (`MODULAR_ENABLE_PROFILING=detailed` from `profile-model` is a
runtime switch for MAX graphs, not for these compile-time Mojo ranges.)
`profiling_range.Range` emits libkineto spans, not NVTX.

## ncu

```bash
ncu -k regex:tc_matmul_bf16_4096 -c 1 --set full --import-source yes -f -o tc ./my_kernel
ncu --import tc.ncu-rep --page details
```

- `ERR_NVGPUCTRPERM ... does not have permission to access NVIDIA GPU
  Performance Counters` (what our workstation returned) → needs admin:
  `options nvidia NVreg_RestrictProfilingToAdminUsers=0` or run as root.
  nsys timelines do **not** need counter access and still work.
- Tensor-core usage check (Ampere names): `--metrics
  sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active,
  sm__inst_executed_pipe_tensor_op_hmma.sum` (names checked with
  `ncu --query-metrics --chip ga102`; that query needs no counter access). On Hopper wgmma/Blackwell
  tcgen05 kernels the pipe metric names differ — list with `ncu --query-metrics | grep tensor`.
- Read in this order for a matmul: *GPU Speed Of Light* (tensor pipe vs DRAM
  %), *Memory Workload Analysis* (shared-memory bank conflicts from
  non-`ldmatrix`/unswizzled fragment loads), *Warp State* (`Stall Long
  Scoreboard` = waiting on global/local loads → pipeline deeper or
  spills; `Stall Barrier` → too few stages or imbalanced warps),
  *Launch Statistics / Occupancy* (registers, smem per block).

## Static checks without a profiler

`mojo build --emit asm` writes one `.ptx` per kernel next to the output;
`ptxas -arch=<sm> -v file.ptx` reports registers, spills (`bytes spill
stores`), and shared memory — the fastest way to catch the accumulator-spill
bug (`references/tensor-cores.md`). Works for archs you don't have
(`--target-accelerator sm_90a`), given a ptxas new enough for the PTX ISA
version (CUDA ≥ 12.8 for sm_100a).

## Timing hygiene

Warm up (first launch includes module load), launch N times back-to-back,
`ctx.synchronize()` once, divide. For cuBLAS comparisons time the library
call the same way. On a shared node pick an idle GPU via
`CUDA_VISIBLE_DEVICES` and report it.

## Sources

- https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html
- https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html
- https://docs.nvidia.com/nsight-systems/UserGuide/index.html
- https://developer.nvidia.com/ERR_NVGPUCTRPERM
- modular/modular @ d2c19f4acb126a0de9b2f555aad60716e4d422e7:
  - `max/docs/kernel-profiling.md` (`--debug-level=line-tables`, `--import-source`)
  - `max/mojo/max/runtime/tracing.mojo` (`Trace`), `max/mojo/max/gpu/host/_legacy/_tracing.mojo` (`MODULAR_ENABLE_GPU_PROFILING` defines, NVTX library paths)
  - `max/kernels/src/profiling_range/range.mojo`
  - `max/kernels/src/linalg/matmul/gpu/_multistage_gemm_gpu.mojo` (`@__name` usage)
- mojo-gpu-puzzles @ 04581bf9684c5a3f3a3ed25fee6ba2e9b5abc49c: `solutions/p33/p33.mojo` (hmma ncu metrics)
- Upstream skill `profile-model` (`references/nsys.md`, `references/ncu.md`)
- Verified with nsys 2023.4.4 / ncu from CUDA 12.4 on RTX 3090.
