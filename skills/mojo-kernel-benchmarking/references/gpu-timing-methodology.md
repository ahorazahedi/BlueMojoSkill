# GPU timing methodology: what you measure, noise, statistics, cross-checks

## 1. What the number means

`bencher_iter_custom(b, launch, ctx)` → `ctx.execution_time(launch, n)`:
n launches enqueued back-to-back on one stream, one timer around all of them,
`Report` stores total / n per batch. So "met (ms)" is **steady-state
throughput time per launch** — it includes the gap between consecutive kernels
but hides per-launch host latency. That is what you want for kernels that run
in a pipeline; for a latency number (launch + complete + host sees it), time
`launch(ctx); ctx.synchronize()` per call instead. Measured on the RTX 3090,
saxpy on 2 x 1 MiB: 2.6 µs per launch in the Bench loop vs 7 µs launch+sync.

Never time `enqueue_*` with `perf_counter_ns` without a `synchronize()`
inside the timed region: launches are asynchronous, you would time the
enqueue.

Everything inside `launch` is timed: memsets, `enqueue_fill`, copies, multiple
kernels. That is correct when the operation really needs them (e.g. zeroing
an accumulator) — say so next to the number. Allocation, host init and
correctness checks belong outside.

## 2. Warmup and first launch

- The first launch of each kernel in a process loads its module: 96 µs vs
  7 µs (1 MiB saxpy) and 1.6 ms vs 0.98 ms (256 MiB) on the RTX 3090.
  `mojo run` also compiles the whole program before `main` runs; neither cost
  is in Bench numbers as long as you launch once before benchmarking and keep
  `num_warmup_iters > 0`.
- Use `mojo build` + run the binary when wall time of the whole process
  matters or for profilers (`nsys`, `ncu` profile binaries, not `mojo run`).

## 3. Caches: cold vs warm

Repeated launches on the same buffers keep them in L2 (RTX 3090: 6 MB).
A 2 MiB-working-set saxpy reported 1.2 TB/s — above the 936 GB/s DRAM peak.
Options:

- Size inputs ≫ L2 (several × L2) for DRAM numbers — simplest.
- Rotate among K buffer sets with the `def(DeviceContext[], Int)` overload of
  `bencher_iter_custom` (`launch(ctx, i)` gets the iteration index), K × set
  size ≫ L2.
- Report the warm-cache number deliberately when the kernel really runs on
  cache-resident data in production (e.g. a fused small op), and label it.

## 4. Clocks, power and thermals

GPU boost clocks move with temperature and power; consecutive runs drift.

- Check state: `nvidia-smi --query-gpu=clocks.sm,clocks.mem,persistence_mode,power.limit,clocks_event_reasons.sw_power_cap,temperature.gpu --format=csv`.
- Lock (root): `sudo nvidia-smi -pm 1` (persistence), `sudo nvidia-smi -lgc <min>,<max>` (SM clock range), release with `-rgc`.
  Modular's `kernel-benchmarking.md` warns that on a board at its software
  power cap, `-ac` application clocks are refused by recent drivers (exit 0
  anyway) and only locking *below* the sustainable clock works; kbench's
  `check_gpu_clock()` aborts unless persistence is on and `sw_power_cap` is
  inactive.
- AMD: `rocm-smi --setperfdeterminism <sclk>` / `amd-smi` equivalents
  (**Unverified** here — no AMD GPU available).
- The numbers in this repo were taken with **unlocked** clocks (persistence
  off, no power cap active, SM ~1.8 GHz idle query) — expect a few % spread.
- Interleave A and B (A, B, A, B) rather than all A then all B, so drift hits
  both; use a 2–3% "same" threshold unless clocks are locked.

## 5. Statistics

- Bench's `min`/`max` are over batch means; `met` is the mean. With the
  default config there may be only one batch (see bench-api.md).
- For A/B: run each side with `-r 5..10` and compare **medians** across
  repetitions (`scripts/bench_compare.py` does this from the CSVs). Report
  min as "best case" separately if you want it; min is the most stable
  estimator of the noise-free kernel time, median of what users see.
- A difference smaller than the spread between repetitions of the same
  binary is not a result. Measured CPU example: 4% between two runs.
- For a confidence interval: bootstrap or t-interval over the `-r` rows (not
  provided by Bench; do it in Python).

## 6. Cross-checks

- **nsys** (works without special permissions here):
  `nsys profile -o prof --force-overwrite true ./binary` then
  `nsys stats --report cuda_gpu_kern_sum --format csv prof.nsys-rep` —
  per-kernel avg/median/min/max/stddev. Bench means matched within 0.3% for
  the transpose example. Kernel names are mangled
  (`transpose_smem_tiling_transpose6A6A_<hash>`): distinguish variants by
  order or duration. Details: upstream `profile-model/references/nsys.md`.
- **ncu** gives per-kernel DRAM bytes, achieved occupancy, bank conflicts, but
  needs GPU performance-counter access; on this machine it fails with
  `ERR_NVGPUCTRPERM` (admin must enable). See upstream
  `profile-model/references/ncu.md` and Modular's `kernel-profiling.md`
  (`mojo build --debug-level=line-tables`, `ncu --set full --import-source yes`).
- **Roofline sanity**: anything above datasheet DRAM bandwidth is cache or a
  byte-counting error; `scripts/roofline.py` warns.

## 7. Comparing against vendor libraries

- Inside Mojo: MAX ships `linalg` matmul and the vendor BLAS wrappers
  (`_cublas`, `_rocblas` modules are present in the nightly package); their
  APIs are `internal` and were not exercised here.
- Outside Mojo: PyTorch (`torch.matmul` under `torch.cuda.Event` timing, with
  `torch.backends.cuda.matmul.allow_tf32 = False` for a true FP32 comparison)
  on the same GPU — `external`; make sure both sides use the same dtype,
  shape, layout, and warm cache state.

> **Unverified:** no cuBLAS/PyTorch baseline numbers were recorded for this
> skill; do not quote one without measuring it.

## 8. Roofline helper

`scripts/roofline.py --bytes B --flops F --time-ms T --device rtx3090`
(or `--peak-gbs/--peak-gflops`) prints achieved GB/s, GFLOP/s, arithmetic
intensity, the bound and % of it. Example (reduction, 128 MiB, 0.1565 ms):
857.6 GB/s = 91.6% of 936 GB/s, memory-bound. Which bytes and flops to count
and how to read the result for a kernel: `mojo-gpu-optimization`
[roofline-and-memory §1](../../mojo-gpu-optimization/references/roofline-and-memory.md).

## 9. Reporting checklist

GPU model + driver, toolchain version, clock state, exact command, input
sizes and dtype, what is inside the timed region, statistic (mean/median/min,
how many repetitions), working set vs L2, correctness check passed.

## Sources

- `max/mojo/max/benchmark/bencher.mojo`, `max/mojo/max/_driver/max_license/device_context_dispatch/device_context.mojo` (`execution_time`, `execution_time_iter`) — modular/modular @ d2c19f4acb126a0de9b2f555aad60716e4d422e7
- `max/docs/kernel-benchmarking.md` (clock pinning notes), `max/docs/kernel-profiling.md` (ncu workflow), `max/kernels/benchmarks/autotune/utils.py` (`check_gpu_clock`) — same commit; https://github.com/modular/modular/blob/main/max/docs/kernel-benchmarking.md
- NVIDIA System Management Interface (`nvidia-smi -lgc/-rgc/-pm`) — https://docs.nvidia.com/deploy/nvidia-smi/index.html
- NVIDIA Nsight Systems user guide (`nsys stats` reports) — https://docs.nvidia.com/nsight-systems/UserGuide/index.html
- NVIDIA CUDA C++ Best Practices Guide, "Performance Metrics / Timing" — https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/
- Hoefler & Belli, "Scientific Benchmarking of Parallel Computing Systems", SC'15 — https://doi.org/10.1145/2807591.2807644
- Measurements: `examples/gpu_bench_iter_custom.mojo`, `examples/cpu_bench_basics.mojo`, `../mojo-gpu-optimization/examples/transpose_smem_tiling.mojo` + nsys 2023.4.4 (CUDA 12.4) on RTX 3090, Mojo 1.4.0.dev2026121718
