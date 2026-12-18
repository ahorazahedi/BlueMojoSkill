# Profiling Mojo kernels on AMD, and porting from HIP

Model-level profiling of `max serve` with `rocprofv3` (three-pass capture,
Perfetto output) is owned by upstream `profile-model`
([rocprofv3.md](../../../upstream/modular-skills/profile-model/references/rocprofv3.md)).
This file covers a standalone Mojo program. **None of the profiler commands
below were run here (no AMD GPU)**; flags are from the ROCm docs cited.

## 1. Read the ISA first (no GPU needed)

| Goal | Command / API | Status |
|---|---|---|
| ISA + metadata per kernel, any AMD arch | `mojo build --target-accelerator gfx942 --emit asm -o out.s k.mojo` → `out_<kernel>.amdgcn` | native, verified |
| Same, from inside a program | `compile_info[kernel, target=get_gpu_target["gfx950"]()]().asm` | native, verified |
| Dump at launch time, on the real GPU | `mojo run -D DUMP_GPU_ASM=true k.mojo` (or `=./path.s`; `DUMP_GPU_LLVM` for IR) | native; `DUMP_GPU_LLVM` verified on NVIDIA, AMD asm untested |
| Register/LDS/spill table + occupancy estimate | `scripts/amdgpu_kernel_resources.py k.mojo --arch gfx942` | external (python), verified |

What to look for in the `.amdgcn` file:
- `.vgpr_count`, `.agpr_count`, `.vgpr_spill_count`, `.private_segment_fixed_size`
  (scratch), `.group_segment_fixed_size` (LDS), `.wavefront_size`,
  `.max_flat_workgroup_size`.
- Instruction mix: `v_mfma_*` present where expected; `global_load_dwordx4` /
  `buffer_load_dwordx4` (vectorized) vs many `_dword`; `scratch_*` (spills);
  `s_waitcnt vmcnt(0)` right after each load (no latency hiding);
  `ds_bpermute` storms from shuffle-heavy code.

Kernel symbols in Mojo binaries are mangled as
`<module>_<function>_<argument-types>_<hash>` (e.g.
`k1_k_TileTensor_False_0_Imm..._86685eed2eeeb78a`). Filter profiler output by
the `<module>_<function>` prefix.

## 2. Timeline / per-kernel time: `rocprofv3`

Profile a built binary rather than `mojo run`, so the trace contains your
program and not the JIT compile:

```bash
pixi run mojo build -o app kernel.mojo
rocprofv3 --kernel-trace --stats --output-format csv -d prof -- ./app
rocprofv3 --kernel-trace --output-format pftrace -d prof -- ./app   # open in ui.perfetto.dev
rocprofv3 --pmc SQ_WAVES SQ_WAVE_CYCLES -- ./app                    # hardware counters
rocprofv3 --list-avail                                              # counters on this GPU
```

The ROCm docs state that `rocpd` is now the default output format and direct
CSV/pftrace output is deprecated (convert with `rocpd convert`); check
`rocprofv3 --help` on your ROCm version. Repeat `--pmc` for multiple passes.

## 3. Bottleneck analysis: `rocprof-compute` (formerly Omniperf)

```bash
rocprof-compute profile --name mykernel -k <module>_<function> -- ./app
rocprof-compute analyze -p workloads/mykernel/<gpu_model>
rocprof-compute profile --name mykernel --roof-only -- ./app        # roofline only
```

Panels to read for Mojo kernels: LDS (bank conflicts), Compute/MFMA
utilization, L2 per-channel hit rate (XCD locality), wavefront occupancy and
VGPR/AGPR use (compare with step 1), and "Speed of Light".
`rocprof-compute` covers gfx9 CDNA (MI100–MI300 series in its examples) and
lists RDNA3+ in its docs; check its compatible-accelerator page for your GPU.

## 4. Benchmark harness

Time kernels with `max.benchmark.bencher_iter_custom` (see
`mojo-gpu-fundamentals`) or `ctx.execution_time`, not host wall-clock around
`synchronize()`. Report the ROCm version, GPU, partition mode (SPX/CPX) and
clock settings with every number.

## Porting from HIP

| HIP / clang builtin | Mojo | Notes |
|---|---|---|
| `warpSize` (runtime 64/32) | `WARP_SIZE` (comptime) | Size shared arrays with it; never `32`. |
| `__launch_bounds__(256)` | `@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](256))` | Must match the launched block. |
| `__attribute__((amdgpu_waves_per_eu(2,2)))` | `@__llvm_metadata(\`llvm.amdgpu-waves-per-eu\`=__mlir_attr.\`"2,2"\`)` | internal passthrough |
| `__shared__ T s[N]` / `extern __shared__` | `stack_allocation[..., address_space=AddressSpace.shared]` / `external_memory` | |
| `__syncthreads()` | `barrier()` | Workgroup fences + `s_barrier`. |
| `__shfl_xor(v, m)`, `__shfl_down` | `warp.shuffle_xor(v, UInt32(m))`, `warp.shuffle_down` | Offsets are `UInt32`. |
| `__ballot(p)` | `warp.vote[DType.uint64](p)` | Use a 64-bit result on wave64. |
| `__builtin_amdgcn_readfirstlane` | `readfirstlane` (`max.gpu.intrinsics`) | Moved from `std.sys.intrinsics` in 1.3. |
| `__builtin_amdgcn_mfma_f32_16x16x16bf16_1k` | `mma(d, a, b, c)` with lengths (4,4,4,4) | See `matrix-cores.md`. |
| `__builtin_amdgcn_s_waitcnt(imm)` | `s_waitcnt[vmcnt=, lgkmcnt=]()` | CDNA only. |
| `__builtin_amdgcn_sched_group_barrier(m, n, id)` | `schedule_group_barrier(AMDScheduleBarrierMask.X, n, id)` | |
| `__builtin_amdgcn_s_setprio(n)` | `s_setprio[n]()` | |
| `__builtin_amdgcn_raw_buffer_load_*` | `AMDBufferResource(ptr, n).load[dtype, width](off)` | |
| Any other `__builtin_amdgcn_*` | `llvm_intrinsic["llvm.amdgcn.<name>", RetType](args...)` from `std.sys` | native escape hatch; what the stdlib itself uses |
| `hipMalloc` / `hipMemcpyAsync` / `<<<>>>` | `enqueue_create_buffer` / `enqueue_copy` / `enqueue_function` | `mojo-gpu-fundamentals` |
| Inline `asm volatile` | avoid; prefer `llvm_intrinsic` | Idiomatic-Mojo rule: intrinsics over inline asm. |

Porting traps:
- HIP code written for wave64 often hard-codes `64` lane masks or
  `uint64_t` ballots; the same Mojo source compiled for RDNA (wave32) or
  NVIDIA must use `WARP_SIZE` and a result type wide enough for it.
- HIP's default fp8 on MI300 is the fnuz variant; MI355X uses OCP fp8.

## Sources

- https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-rocprofv3.html
- https://rocm.docs.amd.com/projects/rocprofiler-compute/en/latest/how-to/profile/mode.html
- https://ui.perfetto.dev
- `modular/modular@d2c19f4a`: `max/mojo/max/gpu/host/_dump.mojo` (`DUMP_GPU_*`, `dump_kernel`), `Mojo/stdlib/std/compile/compile.mojo` (`compile_info`), `max/mojo/max/gpu/primitives/warp.mojo` (`vote`), `Mojo/docs/site/releases/v1.3.0.md` (`readfirstlane` move), `max/mojo/max/_plugin/hip/__init__.mojo` (`llvm_intrinsic` usage), `upstream/modular-skills/profile-model/references/rocprofv3.md`
- Toolchain checks: Mojo 1.4.0.dev2026121718 (`--emit asm` sidecars, `compile_info` cross-target, `-D DUMP_GPU_LLVM=true` on RTX 3090)
