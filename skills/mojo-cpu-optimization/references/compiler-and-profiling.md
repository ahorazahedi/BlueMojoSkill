# Compiler flags, inspecting codegen, profiling

All flags verified with `mojo build --help` / `--help-hidden` on Mojo
1.4.0.dev2026121718.

## Build flags that affect CPU performance

| Flag | Default | Notes |
|---|---|---|
| `-O0`..`-O3`, `--optimization-level N`, `--no-optimization` | **3** | `mojo run` also optimizes; there is no separate "release" flag |
| `--target-cpu <cpu>` | host CPU (`raptorlake` here) | e.g. `x86-64-v3` for portable AVX2, `sapphirerapids` to cross-compile AVX-512 (verified: emits `zmm`, `simd_width_of[f32]` becomes 16) |
| `--target-features +f,-g` | host features | LLVM feature string |
| `--mcpu`, `--march`, `--mtune` | — | also accepted; `--mcpu X` printed the same effective target as `--target-cpu X` |
| `--target-triple` | host | cross-compilation |
| `--print-effective-target` | — | shows the triple, CPU and full feature list actually used |
| `--print-supported-cpus --target-triple x86_64-unknown-linux-gnu` | — | CPU names |
| `--fp-mode contract=fast\|off` | `fast` | FMA contraction of `a*b+c`, see simd-and-vectorize.md |
| `-D ASSERT=none\|safe\|all\|warn` | `safe` | `none` removes bounds checks (memory-and-cache.md) |
| `-g` / `--debug-level line-tables` | none | add for `perf annotate` / symbolized stacks; doesn't lower `-O` |
| `--emit asm\|llvm\|llvm-bitcode\|object\|shared-lib` | `exe` | **`--emit llvm` is unoptimized IR** — read the asm to judge codegen |

There is no `-ffast-math`/reassociation flag: the only FP mode knob is
`contract`.

Portability: because the default target is the build host, ship binaries
built with an explicit `--target-cpu` baseline, or select kernels with
`comptime if CompilationTarget.has_avx512f()` and build one binary per target.

## Mojo does not auto-vectorize

Verified: a plain `for i in range(n): c[i] = a[i] + b[i]` over pointers and a
plain `Int32` sum loop both compile to scalar code (`vaddss`, `addl`) at -O3.
Clang/GCC `-O3` would vectorize the integer sum (and the add loop, with
runtime alias checks); Rust likewise. In Mojo, vectorize **explicitly**:
`SIMD` types, `vectorize`, or `unsafe_load[width=W]`. FP reductions are not
reassociated (no fast-math), so they also need explicit multi-accumulator
code.

## Inlining

`@inline(.always)`, `@inline(.never)`, `@inline(.nodebug)` (mojo-syntax).
Closures passed to `vectorize`/`parallelize` are already inlined by those
`@inline(.always)` helpers. Use `.always` on small helpers called in hot
loops when the asm shows a `call`; use `.never` to keep a function visible as
a symbol for `perf annotate` / asm reading. `@export def f(...) abi(.c)` also
gives an unmangled symbol name you can find in the asm.

## Reading the assembly

```bash
mojo build --emit asm -o out.s file.mojo
grep -nE 'vfmadd|%ymm|%zmm' out.s | head
# or the skill helper:
skills/mojo-cpu-optimization/scripts/asm_summary.sh --mojo "pixi run mojo" file.mojo [--fp-mode contract=off]
```

What to look for (x86): packed ops (`...ps`/`...pd`) on `ymm`/`zmm` in the hot
loop, not `ss`/`sd` on `xmm`; `vfmadd*ps` where you expect FMAs; no `call` in
the inner loop; `vgather` means a strided/indirect access you may be able to
remove. `llvm-mca` (if installed) on an extracted loop body estimates
throughput per iteration.

## Profiling (`external`)

| Tool | Use | Note |
|---|---|---|
| `perf stat -e cycles,instructions,cache-misses,branch-misses ./bin` | IPC, miss rates | needs `kernel.perf_event_paranoid <= 2` (it is 4 on the test box → perf refused); on hybrid CPUs events are reported per PMU (`cpu_core/cycles/`, `cpu_atom/cycles/`) |
| `perf record -g ./bin && perf report` / `perf annotate` | hot functions & instructions | build with `-g` (line tables) for source mapping |
| Intel VTune Profiler | microarchitecture analysis, memory access, threading | Intel CPUs |
| AMD uProf | same for AMD | AMD CPUs |
| `taskset -c 0-11` | pin to P-cores (this machine) | reduces variance on hybrid CPUs |

Mojo symbols are mangled; `mojo demangle <name>` decodes them.

Workflow: correctness check → `std.benchmark` timing (see
`../../mojo-kernel-benchmarking/SKILL.md` for methodology) → compare against
roofline (FLOP/s peak = cores × FMA ports × 2 × lanes × GHz; bandwidth from
STREAM-like copy) → `perf`/VTune to explain the gap → asm to confirm the
fix.

## Sources

- `mojo build --help`, `mojo build --help-hidden`, `mojo --help` (Mojo 1.4.0.dev2026121718)
- `Mojo/docs/site/releases/v1.0.0.md` (`--fp-mode`) at modular/modular@d2c19f4acb126a0de9b2f555aad60716e4d422e7
- perf wiki: https://perf.wiki.kernel.org/index.php/Tutorial
- perf_event_paranoid: https://www.kernel.org/doc/html/latest/admin-guide/sysctl/kernel.html#perf-event-paranoid
- Intel VTune Profiler: https://www.intel.com/content/www/us/en/developer/tools/oneapi/vtune-profiler.html
- AMD uProf: https://www.amd.com/en/developer/uprof.html
- llvm-mca: https://llvm.org/docs/CommandGuide/llvm-mca.html
- x86-64 micro-architecture levels: https://gitlab.com/x86-psABIs/x86-64-ABI
