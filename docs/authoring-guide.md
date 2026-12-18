# BlueMojoSkill authoring guide

Rules every custom skill in `skills/` follows. Reviewers check new and changed
skills against this file.

## 1. Layout

```text
skills/<name>/
├── SKILL.md        # required; < 300 lines preferred, < 500 hard limit
├── references/     # deep material, one topic per file, loaded on demand
├── examples/       # optional: a few high-value, compiled-and-run examples
└── scripts/        # optional reusable utilities (bash/python), with --help
```

- `name` in frontmatter == directory name; lowercase, digits, single hyphens,
  ≤ 64 chars.
- `description` ≤ 1024 chars: what the skill does **and** when to activate it,
  with the keywords a user would type ("AVX-512", "tensor core", "FASTQ", ...).
- Optional frontmatter: `license: Apache-2.0`, `compatibility` (≤ 500 chars:
  toolchain and hardware the skill assumes), `metadata` (string → string:
  `version`, `mojo-version`, `verified-on`).
- References are linked one level deep from `SKILL.md` with relative paths.
  No reference-to-reference chains the agent must follow to act.

## 2. Content rules

1. **Correction layer, not a textbook.** State what an agent would otherwise
   get wrong or not know. Skip what a competent engineer already does.
2. **Never duplicate upstream.** Syntax belongs to `mojo-syntax`, basic GPU
   API to `mojo-gpu-fundamentals`, Python interop to `mojo-python-interop`.
   Say "pair with `mojo-syntax`" and link; do not restate their tables.
3. **Cross-reference, don't copy, between our skills.** Each topic has one
   owner skill (see `REGISTRY.md`).
4. **Every API claim is verified** against the pinned toolchain (§4) by
   compiling, or against the source in `modular/modular` at a named path.
   Unverifiable claims are either dropped or marked
   `> **Unverified:** ...` with the reason.
5. **Label status** of every technique in tables or inline:
   - `native` — public Mojo/MAX API, compiled here.
   - `internal` — works but lives in `_`-prefixed modules or kernel-library
     internals; may break without notice.
   - `external` — needs another tool/library (nsys, cargo, rocprof, numpy).
   - `experimental` — documented as unstable by Modular.
   - `unsupported` — not possible today; say what to do instead.
6. **Hardware claims** cite the vendor document (NVIDIA/AMD/Apple/Intel/ARM).
   Mark which were exercised on real hardware (`verified-on`).
7. **Benchmarks**: never invent numbers. Only report numbers measured by our
   scripts, with hardware, toolchain version, and command. Otherwise describe
   the expected *direction* and *why*.
8. **Correctness before speed**: every optimization example checks its result
   against a simple reference implementation before timing it.
10. **Code only where it pays.** Guidance and references come first. Ship an
    example only when it teaches something prose can't (1-3 per skill).
    Compile throwaway snippets to check uncertain claims; don't ship them.
9. Sources: each `references/*.md` ends with a `## Sources` list of URLs (and
   repo paths with the pinned commit) used for that file.

## 3. SKILL.md shape

```markdown
---
name: mojo-xyz
description: ...
license: Apache-2.0
compatibility: ...
metadata:
  version: "0.1.0"
  mojo-version: "1.4.0.dev2026121718"
---

<one-paragraph scope + "pair with mojo-syntax">

## When to use / when not to
## Decision guide (table: symptom/goal → technique → status → reference)
## Core patterns (short, compiled code)
## Pitfalls (WRONG → CORRECT)
## Verification workflow (correctness → benchmark → profile)
## References (list of references/*.md with one-line purpose)
## Related skills
```

## 4. Pinned toolchain

Examples are compiled with the nightly channel recorded in
`docs/compatibility.md`:

```bash
pixi run mojo --version        # Mojo 1.4.0.dev2026121718
pixi run mojo run skills/<name>/examples/<file>.mojo
```

GPU code needs the `max` package (it provides `max.gpu` and `layout`), not
only `mojo`.

## 5. Example file header

Every `examples/*.mojo` starts with:

```mojo
# BlueMojoSkill example: <one line>
# Skill: <skill-name>
# Status: verified | untested (<why>)
# Verified-on: <hardware>, Mojo <version>
# Requires: cpu | gpu | gpu (nvidia sm_80+) | ...
# Run: pixi run mojo run skills/<skill>/examples/<file>.mojo
```

and exits non-zero (raises) if its correctness check fails.
`scripts/test_examples.sh` reads this header: it skips `Status: untested`,
skips `Requires: ...gpu...` when `GPU_EXAMPLES=0`, and runs a `Run:` line
that names a `.sh` script instead of `mojo run` (for FFI examples that need
a build step).
