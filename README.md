<p align="center">
  <img src="docs/assets/banner.svg" alt="BlueMojoSkill — expert Mojo, HPC and GPU skills for AI coding agents" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ahorazahedi/BlueMojoSkill/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/ahorazahedi/BlueMojoSkill/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/license-Apache%202.0-blue.svg"></a>
  <a href="https://agentskills.io/specification"><img alt="Agent Skills standard" src="https://img.shields.io/badge/Agent%20Skills-standard-0b3d91"></a>
  <img alt="Mojo 1.4 nightly" src="https://img.shields.io/badge/Mojo-1.4.0.dev2026121718-ff4c1f">
  <img alt="MAX 27.1 nightly" src="https://img.shields.io/badge/MAX-27.1%20nightly-1e6bff">
  <img alt="Skills" src="https://img.shields.io/badge/skills-11%20custom%20%2B%2011%20official-3fa9ff">
</p>

<p align="center">
  <b>Make your AI coding agent write Mojo like an experienced Mojo and HPC engineer.</b><br>
  Works with Claude Code, OpenCode, Codex, Gemini CLI, GitHub Copilot, Cursor, and any agent that reads <code>SKILL.md</code>.
</p>

---

## Why

Mojo moves fast, and what models learned during pretraining is mostly out of
date. `fn`, `alias`, `UnsafePointer`, `from gpu import ...` and
`from std.algorithm import parallelize` no longer compile. Agents still
write them, then guess at performance.

BlueMojoSkill gives the agent **verified, current** guidance:

- ✅ **Checked against the compiler.** Every API was compiled with
  Mojo 1.4.0.dev2026121718 / MAX 27.1 nightly, or traced to the Modular source
  at a pinned commit.
- 📏 **Measured, not guessed.** Performance numbers name the hardware and the
  command. Hardware we couldn't run on is labelled *compile-only*.
- 🏷️ **Status on every technique**: `native` · `internal` · `external` ·
  `experimental` · `unsupported`.
- 🪶 **Light on context.** A short `SKILL.md` that corrects what agents get
  wrong; the depth lives in `references/` and loads only when needed.

## The skills

### BlueMojoSkill

| | Skill | What your agent learns |
|---|---|---|
| 🖥️ | [**mojo-cpu-optimization**](skills/mojo-cpu-optimization/SKILL.md) | SIMD widths, `vectorize`, `parallelize` (now in `max.algorithm`), multiple accumulators, cache blocking, hybrid P/E cores, reading the asm |
| 🧮 | [**mojo-numerical-computing**](skills/mojo-numerical-computing/SKILL.md) | dtypes and float8 saturation, `std.math` edge cases (`exp(NaN)` = inf), measured ULP error, Kahan/Welford/logsumexp, RNG, tolerances |
| 🚀 | [**mojo-gpu-optimization**](skills/mojo-gpu-optimization/SKILL.md) | Roofline reasoning, coalescing, shared-memory tiling, bank conflicts, register tiling, occupancy, warp reductions: portable across vendors |
| 🟩 | [**mojo-nvidia-optimization**](skills/mojo-nvidia-optimization/SKILL.md) | sm_80 → sm_100a dispatch, tensor cores (mma/ldmatrix, wgmma, tcgen05), cp.async pipelines, TMA, clusters, Nsight |
| 🟥 | [**mojo-amd-optimization**](skills/mojo-amd-optimization/SKILL.md) | MI300X/MI355X/RDNA support matrix, wave64 vs wave32, MFMA/WMMA, LDS, buffer loads, rocprofv3 |
| 🍎 | [**mojo-metal-optimization**](skills/mojo-metal-optimization/SKILL.md) | Apple M1–M5: what Metal supports and what it doesn't (no fp64, 32-bit atomics), SIMD-groups, unified memory |
| ⏱️ | [**mojo-kernel-benchmarking**](skills/mojo-kernel-benchmarking/SKILL.md) | `Bench`/`bencher_iter_custom` used correctly, GPU timing traps, statistics, roofline and A/B scripts, kbench |
| 🦀 | [**mojo-rust-interop**](skills/mojo-rust-interop/SKILL.md) | Rust ↔ Mojo over the C ABI in both directions: link flags, structs, strings, callbacks, ownership, panics |
| 🔁 | [**mojo-code-migration**](skills/mojo-code-migration/SKILL.md) | Release-by-release breaking-change table plus a legacy-syntax scanner; porting from Python, C++, CUDA and Rust |
| 🧩 | [**mojo-max-custom-ops**](skills/mojo-max-custom-ops/SKILL.md) | Mojo kernels as MAX graph / eager / PyTorch custom ops: `@extensibility.register`, parameters, shape functions, fusion |
| 🧬 | [**mojo-bioinformatics**](skills/mojo-bioinformatics/SKILL.md) | FASTQ/FASTA at GB/s, 2-bit k-mers, minimizers, Myers edit distance, striped SIMD Smith-Waterman |

### Official Modular skills (included)

Vendored unchanged from [modular/skills](https://github.com/modular/skills) in
[`upstream/modular-skills/`](upstream/modular-skills/):
`mojo-syntax` · `mojo-gpu-fundamentals` · `mojo-python-interop` ·
`new-modular-project` · `import-model` · `migrate-max-v2-to-v3` ·
`debug-model` · `serve-model` · `benchmark-model` · `profile-model` ·
`eval-model`.

> Always pair our skills with **`mojo-syntax`**, and GPU work with
> **`mojo-gpu-fundamentals`**. [REGISTRY.md](REGISTRY.md) shows who owns which
> topic and how the skills depend on each other.

## Install

### Claude Code

```text
/plugin marketplace add ahorazahedi/BlueMojoSkill
/plugin install bluemojoskill@bluemojoskill
```

| Plugin | Contains |
|---|---|
| `bluemojoskill` | Everything: official + custom |
| `bluemojoskill-mojo` | Official Mojo skills + custom skills (no MAX model lifecycle) |
| `bluemojoskill-custom` | Custom skills only; use next to Modular's `skills@modular` |

### OpenCode, Codex, Gemini CLI, Copilot, Cursor, and 40+ more

```bash
npx skills add ahorazahedi/BlueMojoSkill                 # choose agents and skills
npx skills add ahorazahedi/BlueMojoSkill -a opencode -g  # all skills, user-wide, OpenCode
```

### By hand (any agent)

```bash
git clone https://github.com/ahorazahedi/BlueMojoSkill
cd BlueMojoSkill && ./scripts/install.sh            # symlinks every skill into ~/.claude/skills
./scripts/install.sh --target ~/.agents/skills      # Codex, OpenCode, Gemini CLI, Copilot, Cursor
```

Per-agent skill directories are listed in
[docs/compatibility.md](docs/compatibility.md#agent-compatibility).

### The toolchain the generated code needs

```bash
pixi init myproj -c https://conda.modular.com/max-nightly/ -c conda-forge && cd myproj
pixi add max   # includes mojo, plus max.gpu, max.algorithm, layout, extensibility
```

## Try it

```text
Vectorize and parallelize this Mojo loop for AVX2 and check the asm.
My Mojo reduction kernel only reaches 30% of memory bandwidth on an RTX 3090. Why?
Port this CUDA tensor-core GEMM to Mojo for sm_90a.
Will this kernel run on an M4 Mac? What breaks?
Call my Rust crate's `score(&[f32]) -> f32` from Mojo.
Upgrade this 2024 Mojo project to the current nightly.
Register this Mojo kernel as a PyTorch custom op.
Write a FASTQ parser in Mojo that streams a 50 GB file.
```

## Measured while writing the skills

| Workload | Hardware | Result |
|---|---|---|
| Sum reduction: shared-mem tree → warp shuffle + 16-byte loads | RTX 3090 | 287 → **858 GB/s** (92% of peak) |
| Matrix transpose 8192²: naive → shared-mem tiled | RTX 3090 | 286 → **783 GB/s** |
| SGEMM 2048³: naive → 4×4 register tile | RTX 3090 | 2.37 → **12.8 TFLOP/s** |
| BF16 tensor-core matmul 4096³, 3-stage cp.async (cuBLAS: 67.1) | RTX 3090 | **46.6 TFLOP/s** |
| Matmul 480³: naive → tiled + `parallelize` | i5-13400 | 2.4 → **248–282 GFLOP/s** |
| FASTQ parsing, chunked reader + SIMD newline search | i5-13400, 1 thread | **≈2 GB/s** |
| Striped Smith-Waterman, int16 | i5-13400, 1 thread | **≈4.1 GCUPS** |

Each skill's `examples/` contains the code, which checks its own results
before timing. Commands and caveats are in the skill. Numbers vary with
clocks and drivers.

## What we found along the way

Facts the skills teach that pretrained models get wrong, each confirmed on
the pinned toolchain:

- `parallelize` moved to `max.algorithm`, so a `mojo`-only install can't use it. GPU code also needs the `max` package (`layout`, `max.gpu`).
- `exp(NaN)` returns `inf`, `tanh(NaN)` returns `1.0`, and `min`/`max` silently drop NaN.
- `sm_86` maps to the A10 target profile, so the built-in SM count reads 72 on an 82-SM RTX 3090.
- A Float32 `Atomic.fetch_add` compiles to a CAS loop costing about 3.6 µs per op under contention.
- Static shared memory above 48 KB fails in ptxas; dynamic shared memory works because the CUDA backend raises the cap itself.
- Mojo shared libraries are not self-contained: they need the Mojo runtime libraries.
- Upstream issues we found are listed in [docs/upstream-analysis.md](docs/upstream-analysis.md#upstream-issues-found).

## Repository layout

```text
skills/                 BlueMojoSkill skills (SKILL.md + references/ + examples/ + scripts/)
upstream/modular-skills Official Modular skills, vendored unchanged
REGISTRY.md             Topic owners and dependency map
docs/                   Authoring guide, compatibility, upstream analysis and sync
scripts/                validate_skills.py · test_examples.sh · sync_upstream.sh · install.sh
.claude-plugin/         Claude Code marketplace
skills.sh.json          Discovery paths for `npx skills`
```

## Develop and verify

```bash
pixi install
pixi run validate        # Agent Skills spec + repo rules
pixi run test-examples   # compile and run every example (GPU examples need a GPU)
pixi run test-cpu        # CPU-only machines
pixi run test-interop    # build and run the Rust <-> Mojo crates (needs cargo)
pixi run sync-upstream   # refresh upstream/modular-skills
```

CI validates every skill and runs the CPU examples on each push and weekly
against the latest Mojo nightly. Contributions are welcome; read
[CONTRIBUTING.md](CONTRIBUTING.md) and the
[authoring guide](docs/authoring-guide.md). Reports of stale or wrong claims
are the most valuable contribution.

## License and acknowledgments

BlueMojoSkill is licensed under the [Apache License 2.0](LICENSE).
`upstream/modular-skills/` is © Modular Inc. under the Apache License v2.0
with LLVM Exceptions ([LICENSE](upstream/modular-skills/LICENSE)); see
[NOTICE](NOTICE). Mojo, MAX and Modular are trademarks of Modular Inc.
BlueMojoSkill is a community project, not affiliated with or endorsed by
Modular.

Built on Modular's [docs](https://mojolang.org/docs/),
[open-source stack](https://github.com/modular/modular),
[GPU puzzles](https://puzzles.modular.com/) and
[skills](https://github.com/modular/skills), and on documentation from
NVIDIA, AMD, Apple, Intel, ARM, LLVM and the Rust project.
