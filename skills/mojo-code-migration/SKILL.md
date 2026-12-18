---
name: mojo-code-migration
description: Migrate code to current Mojo (1.x nightly). Use it to upgrade OLD Mojo (fn, alias, @parameter, inout/owned/borrowed/read, __copyinit__/__moveinit__, __del__, @value, @register_passable, Stringable, UnsafePointer, constrained, imports without std., mojo test, DLHandle) using a release-by-release breaking-change table and a read-only legacy-construct scanner script. Also use it to port Python, C/C++, CUDA or Rust code to Mojo (ownership vs origins, traits, enum/union/match, Result vs raises, Option, iterators, Box/Arc). Covers incremental migration with a kept reference implementation, differential testing and before/after benchmarking. Use when a user says "upgrade my Mojo code", "this old Mojo doesn't compile", "fn was removed", "port this Rust/C++/Python/CUDA to Mojo", "rewrite in Mojo", or pastes code from pre-1.0 Mojo blog posts or tutorials. Not for calling an existing Rust/C library without porting it (use mojo-rust-interop).
license: Apache-2.0
compatibility: Mojo 1.4 nightly via pixi (1.4.0.dev2026121718). Scanner needs Python 3.8+. CPU-only verification; CUDA mapping defers to mojo-gpu-fundamentals.
metadata:
  version: "0.1.0"
  mojo-version: "1.4.0.dev2026121718"
  verified-on: "x86-64 Linux CPU, Mojo 1.4.0.dev2026121718"
---

Two jobs: **(a)** bring old Mojo up to the current language, and **(b)**
port other languages to Mojo without breaking behavior. This skill says
*what changed, when, and how to migrate safely*. Write the new code by the
rules in **`mojo-syntax`** (pair with it always). This skill does not repeat
its removed-syntax table.

## When to use / when not to

- Use for: code from Mojo ≤ 0.26 / 24.x / 25.x tutorials, compile errors that
  name removed constructs, and planning a port from Python, C++, CUDA or Rust.
- Not for: writing new Mojo from scratch (`mojo-syntax`), GPU API details
  (`mojo-gpu-fundamentals`), keeping Rust and calling it over FFI instead of
  porting (`mojo-rust-interop`), or MAX graph API v2 → v3 (`migrate-max-v2-to-v3`).

## Decision guide

| Situation | Technique | Status | Reference |
|-----------|-----------|--------|-----------|
| Old Mojo codebase, unknown age | run `scripts/check_legacy_mojo.py`, fix ERROR rows, then `mojo build` | native + script | [breaking-changes](references/breaking-changes.md) |
| A compiler error with a misleading message (`'None' has no attributes`, `did you mean 'std'?`, `expected ')' in argument list`) | look up the construct in the table | native | [breaking-changes](references/breaking-changes.md) |
| "When did X change?" | release table with evidence | — | [breaking-changes](references/breaking-changes.md) |
| Python hot loop → Mojo | Python stays as the harness; move one function at a time into a Mojo extension | native | [from-other-languages](references/from-other-languages.md), `mojo-python-interop` |
| C/C++ module → Mojo | port leaf functions; call any C library left over through `external_call` | native | [from-other-languages](references/from-other-languages.md) |
| CUDA kernels → Mojo | gpu-fundamentals table + the gaps listed here | native | [from-other-languages](references/from-other-languages.md) |
| Rust crate → Mojo | concept map; Rust stays as the FFI reference during the port | native + external | [from-other-languages](references/from-other-languages.md), `mojo-rust-interop` |

## Core pattern 1: upgrading old Mojo (mechanical checklist)

1. Pin the target toolchain (`pixi run mojo --version`) and keep the old
   output of the code (test logs, sample outputs) as the reference.
2. `scripts/check_legacy_mojo.py src/ tests/ pixi.toml .github/`. It is
   read-only. Exit code 1 means ERROR findings. `--json` gives the output as a
   worklist, and `--no-checks` hides the heuristic hits.
3. Fix the findings in this order. Each step unblocks the parser for the
   next one:
   1. imports → `std.` prefix (GPU: `max.gpu`)
   2. `fn` → `def` + `raises` (non-raising is the default, and a missing `raises` is an error)
   3. `alias` → `comptime`; `@parameter if/for` → `comptime if/for`
   4. conventions: `inout`→`mut`, `owned`→`var`, `borrowed`/`read`→ nothing, `inout self` in `__init__` → `out self`
   5. lifecycle: `@value` → `@fieldwise_init` + `(Copyable, Movable)`; `__copyinit__`/`__moveinit__` → `__init__(out self, *, copy: Self)` / `(…, *, deinit move: Self)`; `__del__` → `__deinit__(deinit self)`; `@register_passable` → traits
   6. types: `Stringable` → `Writable`; `UnsafePointer` → `Pointer`/`MutPointer`/`ImmPointer` + `unsafe_*` methods; `InlineArray` → `Array`; `str()` → `String()`
   7. closures: `capturing`/`escaping`/`@parameter` closures → capture lists
4. `mojo build` every file. Most leftovers are now *semantic*: implicit copies
   (`.copy()` / `^`), `var` on first assignment, `s[byte=i]`, `Int(py=...)`.
5. Replace `mojo test` in CI with `mojo run` on a `TestSuite` runner.
6. Re-run the old tests and compare outputs with the reference from step 1.

The scanner never rewrites code. The compiler's own fix-its
(`--experimental-fixit`, labelled "may result in irreversible data loss")
cover only a few rules. Use them on a clean git tree, and only for the
diagnostics that print a fix-it in the table (`fn`, `read`, `__del__`,
`StringSlice`, ALL-CAPS constants).

## Core pattern 2: porting another language (strategy)

1. **Keep the reference running.** Leave the original (Python, C++, CUDA or
   Rust) callable from the new world: Python interop, `external_call`, or
   the Rust C ABI (`mojo-rust-interop`).
2. **Port leaf-first.** Start with pure functions on buffers. Move the
   orchestration and I/O last, or never.
3. **Differential test.** Feed identical random and edge-case inputs to both
   implementations and compare exactly (integers) or with a stated tolerance
   (floats: FMA contraction is on by default, `--fp-mode contract=off`).
   Include the empty input, length 1, odd sizes, and NaN/inf.
4. **Benchmark before/after** on the same data, only after the differential
   test passes (`../mojo-kernel-benchmarking/SKILL.md`).
5. **Delete the reference last.** Keep it as a test oracle as long as you can.

`examples/rust_concepts.mojo` compiles and checks the Rust → Mojo idioms in
the reference (union + match, trait-bounded generics, typed `raises`, `guard`
on `Optional`, `mut`/`var`/`^`, a comprehension instead of an iterator
chain).

## Pitfalls

| WRONG | CORRECT |
|-------|---------|
| Trusting a fix-it that says `did you mean 'std'?` for `str(x)` | `String(x)` |
| Reading `'None' has no attributes` on a struct with `__copyinit__` as a type bug | rename to `__init__(out self, *, copy: Self)` |
| `expected ')' in argument list` → hunting for a syntax typo | an old convention keyword (`inout`/`owned`/`borrowed`) is in that argument list |
| Renaming `__del__is_trivial` and moving on | the old names are **silently ignored**. Use `__unsafe_is_trivially_deinitable` |
| `Optional.Some(x)` / `case .None` | `.some` / `.none` (1.3.0, no alias) |
| `var xs = [1, 2, 3]; xs.append(4)` (from Python) | `var xs: List[Int] = [1, 2, 3]`. An unannotated literal is a fixed `Array` |
| Porting `a / b` on Python ints | Mojo `Int / Int` truncates (`-7 / 2 == -3`). Use `//` for floor division |
| Porting Rust code that relies on overflow panics | Mojo `Int` wraps silently. Add explicit checks |
| `try: f_raising_E(); raise Error("x") except e: e.field` | keep one error type per `try`. Mixing types changes `e` to `Error` (compile error) |
| Porting a Rust `enum` with data to a Mojo `enum` | Mojo `enum` = fieldless. Data-carrying → `union` (1.3.0+) |
| Porting everything at once, then testing | leaf-first with a differential test per function |

## Verification workflow

1. **Correctness:** the scanner reports zero ERROR findings → `mojo build` is
   clean, with warnings reviewed → the old test suite passes →
   differential tests against the kept reference pass.
2. **Benchmark:** the reference against the port on identical inputs
   (`mojo-kernel-benchmarking`). Never report numbers you didn't measure.
3. **Profile** only if the port is slower than expected (`mojo-kernel-benchmarking`).

## References

- [references/breaking-changes.md](references/breaking-changes.md): construct → replacement → deprecated/removed release → nightly diagnostic, with release-note evidence.
- [references/from-other-languages.md](references/from-other-languages.md): Python, C/C++, CUDA-gap and Rust → Mojo concept maps, with traps confirmed by probes.
- `scripts/check_legacy_mojo.py --help`: read-only scanner for removed constructs (`.mojo` sources plus CI/pixi files for `mojo test`, `mojo package`, `magic`).
- `examples/rust_concepts.mojo`: Rust idioms in current Mojo, compiled and self-checking.
- Official: https://mojolang.org/releases/ and https://mojolang.org/docs/manual/python-to-mojo/

## Related skills

- `mojo-syntax`: the current syntax you migrate *to* (always pair).
- `mojo-python-interop`: keeping Python callable during a port.
- `mojo-gpu-fundamentals`: CUDA → Mojo core mapping.
- `mojo-rust-interop`: keeping the Rust crate as an FFI reference.
- `mojo-kernel-benchmarking`: before/after measurements.
