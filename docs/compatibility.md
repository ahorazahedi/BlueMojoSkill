# Compatibility

## Toolchain

| Component | Version verified | Notes |
|---|---|---|
| Mojo | `1.4.0.dev2026121718` (nightly) | `pixi run mojo --version` |
| MAX | `27.1.0.dev2026121718` (nightly) | Provides `max.gpu`, `max.algorithm` (incl. `parallelize`), `layout`, `extensibility` |
| modular/modular source | `d2c19f4acb126a0de9b2f555aad60716e4d422e7` (2026-12-17) | Source cited by `references/*.md` |
| modular/skills (vendored) | see [`upstream/modular-skills/UPSTREAM_COMMIT`](../upstream/modular-skills/UPSTREAM_COMMIT) | |
| Rust (interop skill) | rustc 1.100.1, edition 2024 | |
| Python | 3.13 (pixi env), NumPy 2.x | validation only |

Skills target the **nightly** channel, like the upstream Modular skills.
Stable releases can lag; if a construct fails on stable, check
`mojo-code-migration`'s breaking-change table for the release it landed in.

**Install `max`, not only `mojo`.** GPU code (`max.gpu`, `layout`), CPU
`parallelize` (`max.algorithm`), and custom ops (`extensibility`) all live in
the `max` package. A `mojo`-only environment fails with
`unable to locate module 'layout'` or
`package 'algorithm' does not contain 'parallelize'`.

## Hardware verification matrix

| Target | Status | Where |
|---|---|---|
| x86-64 AVX2 (Intel i5-13400, 6P+4E) | run | CPU, numerical, bio, interop, migration, custom ops |
| x86-64 AVX-512 | cross-compiled, asm inspected | CPU |
| ARM64 NEON | cross-compiled | CPU (claims from source) |
| NVIDIA sm_86 (RTX 3090) | run | GPU, NVIDIA, benchmarking, custom ops, AMD/Metal portable paths |
| NVIDIA sm_90a / sm_100a / sm_120a | cross-compiled; PTX assembled with CUDA 12.9 ptxas | NVIDIA |
| AMD gfx942 / gfx950 / gfx1100 | cross-compiled, asm inspected | AMD |
| Apple apple-m1 / m4 / m5-metal4 | cross-compiled (AIR), inspected | Metal |
| macOS (any) | not tested | Rust interop macOS notes are from docs |

Each example's header records where it was verified. Anything not run is
labelled in the skill text.

### Hardware caveats found during verification

- `sm_86` resolves to Mojo's A10 target profile, so `get_gpu_info().sm_count`
  is 72 on an RTX 3090 (which has 82 SMs).
- On a hybrid Intel CPU, `parallelism_level()` counts performance cores only
  (6 on the i5-13400).
- `ncu` counter collection and Linux `perf` were blocked by permissions on the
  verification machine; their commands are documented, not exercised.

## Agent compatibility

The skills follow the [Agent Skills specification](https://agentskills.io/specification)
(`name`/`description` frontmatter, `references/` one level deep,
`SKILL.md` under 500 lines). `pixi run validate` checks this.

| Agent | Skill locations it reads (per its docs, 2026-12) |
|---|---|
| Claude Code | `~/.claude/skills/`, `.claude/skills/`, plugins (`/plugin marketplace add`) |
| OpenAI Codex | `.agents/skills/` (repo), `~/.agents/skills/` (user); `~/.codex/skills/` is legacy |
| OpenCode | `.opencode/skills/`, `.claude/skills/`, `.agents/skills/`; `~/.config/opencode/skills/`, `~/.claude/skills/`, `~/.agents/skills/` |
| Gemini CLI | `.gemini/skills/`, `.agents/skills/`; `~/.gemini/skills/`, `~/.agents/skills/` |
| GitHub Copilot | `.github/skills/`, `.claude/skills/`, `.agents/skills/`; `~/.copilot/skills/`, `~/.agents/skills/` |
| Cursor | `.cursor/skills/`, `.agents/skills/` (and reads `.claude/skills/`) |

Sources: <https://code.claude.com/docs/en/skills>,
<https://learn.chatgpt.com/docs/build-skills>, <https://opencode.ai/docs/skills/>,
<https://geminicli.com/docs/cli/skills/>,
<https://docs.github.com/en/copilot/concepts/agents/about-agent-skills>,
<https://github.com/vercel-labs/skills>. Cursor's documentation URL
redirected to a page branded "Grok Build" at the time of writing; treat its
row as lower confidence.
