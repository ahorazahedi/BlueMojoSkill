# Upstream analysis: Modular agent skills

Study of [modular/skills](https://github.com/modular/skills) at the commit
pinned in [`upstream/modular-skills/UPSTREAM_COMMIT`](../upstream/modular-skills/UPSTREAM_COMMIT)
(`6bf04290`, 2026-12-16), done before writing BlueMojoSkill's own skills.

## What upstream contains

| Skill | Scope | Size |
|---|---|---|
| `mojo-syntax` | Correction layer for current Mojo syntax (removed keywords, origins, pointers, closures, `match`), plus `references/idiomatic-mojo.md` (review rules) | 785 + 794 lines |
| `mojo-gpu-fundamentals` | GPU programming model in Mojo: CUDA→Mojo mapping, `DeviceContext`, `TileTensor`, shared memory, warps, launch, basic benchmarking | 630 lines |
| `mojo-python-interop` | Python from Mojo, Mojo extension modules for Python | 290 lines |
| `new-modular-project` | pixi / uv / pip / conda setup, nightly vs stable | 239 lines |
| `import-model`, `migrate-max-v2-to-v3`, `debug-model`, `serve-model`, `benchmark-model`, `profile-model`, `eval-model` | MAX model lifecycle: porting HF models, serving, measuring, profiling | ~2.1k lines + scripts |

## Conventions we adopt

- **Correction layer.** Each file is loaded into context, so it states only what
  a model would otherwise get wrong. Tables and WRONG/CORRECT pairs over prose
  (the editorial header in `mojo-syntax/SKILL.md`).
- **Point, don't copy** (`REVIEW.md` §3): link to the source of truth instead
  of restating it; avoid `file:line` snapshots that go stale.
- **Fewer instructions** (`REVIEW.md` §4): no procedure for things agents
  already do well.
- **Cheapest-first workflows** (`profile-model`): utilization → breakdown →
  single-kernel deep dive.
- **Hand-offs between skills** name the state each skill expects.
- Skills target the **nightly** toolchain; stable may lag.

## Gaps BlueMojoSkill fills

| Gap in upstream | BlueMojoSkill skill |
|---|---|
| No CPU performance guidance (SIMD widths, `vectorize`/`parallelize`, cache blocking, threads on hybrid CPUs) | `mojo-cpu-optimization` |
| GPU skill teaches the API, not how to make kernels fast (coalescing, bank conflicts, occupancy, register tiling) | `mojo-gpu-optimization` |
| No vendor-specific depth (tensor cores, TMA, MFMA, wave64, Apple GPU limits) | `mojo-nvidia-optimization`, `mojo-amd-optimization`, `mojo-metal-optimization` |
| Interop covers Python only; no C ABI / Rust | `mojo-rust-interop` |
| No numerics guidance (precision, stable algorithms, tolerances) | `mojo-numerical-computing` |
| Benchmarking covers MAX serving endpoints, not kernels/functions | `mojo-kernel-benchmarking` |
| Syntax skill shows the *current* form but not a migration procedure for old code, nor Python/C++/CUDA/Rust → Mojo porting | `mojo-code-migration` |
| No domain skill for scientific workloads | `mojo-bioinformatics` |

## Upstream issues found

These are reported here rather than patched, because the vendored copy is kept
byte-identical to upstream (see [upstream-sync.md](upstream-sync.md)).

- `benchmark-model/SKILL.md` links `../../serve-model/references/engine-selection.md`,
  which resolves outside the repository; the intended target is
  `../serve-model/references/engine-selection.md`.
- `mojo-syntax` (782 body lines) and `mojo-gpu-fundamentals` (627) exceed the
  spec's 500-line recommendation for `SKILL.md`.
- `mojo-gpu-fundamentals`' examples import `layout` and `max.gpu`; these come
  from the `max` package. A project created with only `pixi add mojo` fails
  with `unable to locate module 'layout'`. Verified with Mojo
  1.4.0.dev2026121718: `pixi add max` fixes it.
- `mojo-gpu-fundamentals` ("Architecture detection") imports
  `has_nvidia_gpu_accelerator`, `has_amd_gpu_accelerator` and
  `has_apple_gpu_accelerator` from `std.sys.info`. They no longer exist:
  `error: module 'info' does not contain 'has_nvidia_gpu_accelerator'`
  (Mojo 1.4.0.dev2026121718). Use `has_accelerator()` plus
  `default_accelerator().is_nvidia_gpu()` (etc.) or `ctx.api()`; see
  `skills/mojo-amd-optimization` and `skills/mojo-metal-optimization`.
- `mojo-gpu-fundamentals` ("Benchmarking GPU kernels") declares the launch
  closure as `def launch(ctx: DeviceContext) raises {imm}`. With Mojo
  1.4.0.dev2026121718 this fails with
  `no matching function in call to 'bencher_iter_custom'`; the parameter must
  be `ctx: DeviceContext[]`. See `skills/mojo-kernel-benchmarking`.
- `sm_86` targets resolve to the A10 profile (`max/_plugin/cuda/targets.mojo`),
  so `get_gpu_info().sm_count` reports 72 on an RTX 3090 (82 SMs). Not an
  upstream-skill bug, but it affects grid sizing on consumer Ampere; see
  `skills/mojo-nvidia-optimization`.
