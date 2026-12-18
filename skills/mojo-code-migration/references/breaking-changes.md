# Mojo breaking changes by release (old Mojo → 1.4 nightly)

Releases, oldest first, with dates from the release notes: v24.1 (2024-02),
v24.2, v24.3, v24.4, v24.5 (2024-09), v24.6 (2024-12), v25.1 (2025-02) … v25.5
(2025-08), v0.25.6 (2025-09), v0.25.7 (2025-11), v0.26.1 (2026-01), v0.26.2
(2026-03), 1.0.0b1 (2026-05), 1.0.0b2 (2026-06), 1.0.0 (2026-08-11), 1.1.0
(2026-09), 1.2.0 (2026-10), 1.3.0 (2026-12-17), then nightly 1.4.0.dev.

Note the version-scheme jump. "v25.x" and "v0.25.x" are the same line.
1.0.0b1 → 1.1.0 is where most removals landed: **1.1.0 "completes the removal
of APIs deprecated during the v1.0 cycle"**.

How to read the table: *Deprecated* is the first release that warned, *Gone*
is the first that rejected it. *Nightly* is the result of compiling a probe
with `mojo build` on 1.4.0.dev2026121718, with the first line of the
diagnostic. "unverified" means the release notes don't say.

## Declarations and conventions

| Old | New | Deprecated | Gone | Nightly diagnostic |
|-----|-----|-----------|------|--------------------|
| `fn f()` | `def f()` (+ `raises` if it can raise) | warn 1.0.0b1 | error 1.0.0b2; keyword removed 1.1.0 | ERROR `'fn' has been removed; use 'def' instead` (fix-it) |
| `alias X = …` | `comptime X = …` | warn v0.26.1 | 1.1.0 | ERROR `use of unknown declaration 'alias'` |
| `@parameter if/for` | `comptime if/for` | (new form v0.26.2) | 1.1.0 | ERROR `'if' statement does not support decorators` |
| `let x = …` | `var x = …` | v0.7.0 | error v24.2 | ERROR `use of unknown declaration 'let'` |
| `x = 0` (implicit decl) | `var x = 0` | warn 1.0.0 | 1.1.0 | ERROR `implicit declaration of 'x' is not allowed; add 'var'` (fix-it) |
| `inout x` / `inout self` in `__init__` | `mut x` / `out self` | warn v25.1 | v25.2 | ERROR `expected ')' in argument list` (**no hint**) |
| `borrowed x` | (nothing; `imm` is the default) | warn v25.1 | v25.2 | ERROR `expected ')' in argument list` |
| `read x` | `imm x` (rarely written) | 1.0.0 (soft) | 1.1.0 | ERROR `'read' was removed; use 'imm'` (fix-it) |
| `owned x` | `var x` (args), `deinit self` (destructors) | warn v0.25.6 | v0.26.2 | ERROR `expected ')' in argument list` |
| `__copyinit__(inout self, existing: Self)` | `__init__(out self, *, copy: Self)` | rename v0.26.2 | 1.0.0b1 | ERROR, **misleading**: `'None' has no attributes`, and `.copy()` is missing |
| `__moveinit__(inout self, owned existing: Self)` | `__init__(out self, *, deinit move: Self)` | rename v0.26.2 (`take`→`move` 1.0.0b2) | 1.0.0b1 | parse error. `deinit take:` → WARN `does not define a move constructor` |
| `__del__(owned self)` | `__deinit__(deinit self)` | `deinit` v0.25.6; `__del__` warn 1.0.0 | `owned` v0.26.2 | `__del__`: WARN `'__del__' is deprecated; use '__deinit__'` (fix-it) |
| `@value` | `@fieldwise_init` + `(Copyable, Movable)` | warn v25.5 | v0.25.6 | ERROR `use of unknown declaration 'value'` |
| `@register_passable("trivial")` / `@register_passable` | `TrivialRegisterPassable` / `RegisterPassable` trait | v0.26.2 | 1.0.0b1 | ERROR `decorator @register_passable("trivial") is removed, conform to TrivialRegisterPassable trait instead` |
| `Stringable` / `__str__` | `Writable` / `write_to` | v0.26.2 | unverified (gone in nightly) | ERROR `use of unknown declaration 'Stringable'` |
| `CollectionElement` | `Copyable & Movable` | unverified | v25.4 | ERROR `unknown declaration` |
| `ImplicitlyDestructible` | `Deinitable` | 1.0.0 | 1.1.0 | ERROR `unknown declaration` |
| implicit copies of `List`/`Dict`/structs | `.copy()` or `^`; opt in with `ImplicitlyCopyable` | default flipped v0.25.6 | — | ERROR `cannot be implicitly copied, it does not conform to 'ImplicitlyCopyable'` |
| `@explicit_destroy("msg")` | `(not Deinitable else "msg")` conformance | 1.3.0 | bare form error 1.0.0 | ERROR with fix-it |
| `constrained[c, msg]()` | `comptime assert c, msg` | unverified | 1.0.0b2 | ERROR `use of unknown declaration 'constrained'` |
| `__comptime_assert` | `comptime assert` | v0.26.2 | 1.1.0 | ERROR |
| `escaping` closures | unified closures `def(...) -> T` | — | 1.0.0b1 | ERROR `the 'escaping' function effect is no longer supported` |
| `capturing` / `@parameter` nested closures | capture lists `{var x}` / `{mut x}` / `{imm}` | 1.0.0 | 1.3.0 | ERROR `... use a closure capture list like '{var}' or '{mut x}' instead` |
| `async`/`await` | `__async def` / `__await` (unstable: avoid) | 1.2.0 | — | WARN (fix-it) |
| `Optional` cases `.Some` / `.None` | `.some` / `.none` | — | 1.3.0 (no alias) | ERROR `has no attribute 'None'` |
| `Int.MAX`, `AddressSpace.SHARED`, ALL-CAPS constants | `Int.max`, `.shared` | 1.3.0 | hard error in `match` patterns and keyword params | WARN (fix-it) |
| `__del__is_trivial` & co. | `__unsafe_is_trivially_deinitable` & co. | — | 1.3.0 | **silently ignored**, no diagnostic |

## Imports, packages, tooling

| Old | New | Deprecated | Gone | Nightly diagnostic |
|-----|-----|-----------|------|--------------------|
| `from collections import List` (any stdlib module) | `from std.collections import List` | unverified | 1.0.0b2 | ERROR `unable to locate module 'collections'` |
| `from gpu import …` / `std.gpu.host` | `from max.gpu import …`, `max.gpu.host` (GPU API moved into the `max` package) | — | 1.0.0 | ERROR `unable to locate module 'gpu'` + note `try from max.<module>` |
| `has_nvidia_gpu_accelerator()`, `has_amd_gpu_accelerator()`, `has_apple_gpu_accelerator()` (`std.sys`) | host: `comptime if default_accelerator().is_nvidia_gpu():` (`from max.gpu.host import default_accelerator`; `is_amd_gpu()`, `is_apple_gpu()`), or `ctx.api()` (`"cuda"`, `"hip"`, `"metal"`) at run time; device code: `is_nvidia_gpu()` etc. | — | 1.2.0 (`default_accelerator` itself left `std.sys` in 1.3.0) | ERROR `package 'sys' does not contain 'has_nvidia_gpu_accelerator'` |
| `from algorithm import vectorize` | `from std.algorithm import vectorize`; `parallelize` is in `max.algorithm` | — | — | `std.algorithm.vectorize`: OK; `max.algorithm.parallelize`: OK |
| `from python import Python` | `from std.python import Python` | — | 1.0.0b2 | ERROR |
| `alloc` / `Layout` / `dealloc` / `OpaquePointer` from the prelude | `from std.memory import …` | — | 1.3.0 | ERROR unknown declaration |
| `mojo test` | `mojo run` a file whose `main` runs `TestSuite.discover_tests[__functions_in_module()]().run()` | — | v0.25.7 | — |
| `mojo package` / `.mojopkg` | `mojo precompile` / `.mojoc` | 1.0.0b2 | `.mojopkg` 1.1.0 | — |
| `magic` CLI | `pixi` | unverified (not in release notes) | — | — |
| `@export(ABI="C")` | `@export` + `abi(.c)` effect (`abi("C")` still accepted) | 1.0.0b2 | — | WARN `ABI="C" is deprecated`; a missing `abi` → WARN `@export requires an explicit 'abi()' effect` |

## Types and memory

| Old | New | Deprecated | Gone | Nightly diagnostic |
|-----|-----|-----------|------|--------------------|
| `DynamicVector[T]` | `List[T]` | renamed v24.2 | v24.2 | ERROR |
| `InlinedFixedVector`, `InlineList` | `List` / `Array` | — | v25.2 | ERROR |
| `InlineArray[T, N]` | `Array[T, N]` | 1.0.0 | 1.1.0 | ERROR |
| stdlib `Tensor` | `List`/`Span`, or `TileTensor` (layout pkg) for kernels | — | v24.5 | ERROR `unable to locate module 'tensor'` |
| `StringRef` | `StringSpan` | v24.6 | v25.1 | ERROR |
| `StringSlice` | `StringSpan` | 1.3.0 | — | WARN (fix-it) |
| `str(x)`, `int(x)`, `float(x)`, `bool(x)` | `String(x)`, `Int(x)`, `Float64(x)`, `Bool(x)` | v25.1 | gone | ERROR `use of unknown declaration 'str'; did you mean 'std'?` (**misleading**) |
| `s[i]`, `s[a:b]` on `String` | `s[byte=i]`, `s[byte=a:b]` | v0.26.2 | unverified | ERROR naming `s[byte=i]` |
| `len(s)` on strings | `s.byte_length()` / `s.count_codepoints()` | 1.0.0b1 | unverified | ERROR `len(String/StringSpan) is not supported...` |
| `x[-1]` on `List` | `x[len(x) - 1]` | — | 1.0.0b1 | ERROR (constraint) |
| `Int(pyobj)` | `Int(py=pyobj)` | — | v0.26.1 | — |
| `UnsafePointer[T]` | `Pointer[T, origin]` / `MutPointer` / `ImmPointer` | 1.0.0 | 1.3.0 (`Mut/ImmUnsafePointer`, `OptionalUnsafePointer`: 1.1.0) | ERROR `use of unknown declaration 'UnsafePointer'` |
| `OptionalPointer` | `Optional[Pointer[T, o]]` | 1.3.0 | — | WARN |
| `p.load()/store()/free()/bitcast()/take_pointee()` | `unsafe_load/unsafe_store`, `dealloc(allocation^)`, `unsafe_bitcast` | 1.0.0 | 1.3.0 | ERROR `value has no attribute 'load'` |
| `init_pointee_move/copy`, `destroy_pointee` | `unsafe_write(v)` / `unsafe_write(copy=v)` / … | 1.0.0 | 1.1.0 | ERROR |
| `p[i]`, `p + i` | `p.unsafe_offset(i)[]`, `p.unsafe_offset(i)` | 1.0.0 | still deprecated | WARN |
| `alloc[T](n)` | `alloc(Layout[T](length=n))`, or just a `List` | unverified | 1.3.0 | ERROR `cannot be converted from 'IntLiteral[4]' to 'Layout[Int]'` |
| `memcpy`, `memset` … | `unsafe_`-prefixed names | 1.0.0 | 1.1.0 (`memmove` 1.3.0) | ERROR |
| `ImmutableOrigin`/`MutableOrigin` → `ImmutOrigin` | `ImmOrigin` / `MutOrigin` | v0.25.7 | `Immut*` 1.1.0 | ERROR |
| `ExternalOrigin` → `MutUntrackedOrigin` | `MutUnsafeUntrackedOrigin` (old `Untracked` names still OK) | 1.0.0b2 / 1.3.0 | `External*` 1.1.0 | OK (no warning yet) |
| `DLHandle` | `OwnedDLHandle`; `get_function[ReturnType](name)` (return type only, since 1.0.0) | private v0.25.7 | — | ERROR `package 'ffi' does not contain 'DLHandle'` |
| `.size` (SIMD, layouts) | `.length` / width | 1.0.0 | aliases 1.1.0 | ERROR `no attribute 'size'` |
| `NDBuffer` | `TileTensor` | — | 1.0.0b1 | ERROR |
| GPU `thread_idx.x` etc. typed `UInt` | now `Int`; scalar kernel args: see [gpu-fundamentals](../../../upstream/modular-skills/mojo-gpu-fundamentals/SKILL.md) | — | 1.0.0b1 / 1.0.0 | type errors |

## Additions you should migrate *to* (not breaking)

`match` (1.2.0); `enum`, `union`, `guard` (1.3.0); typed `raises T`
(v0.26.1); `comptime` declarations (v0.25.7); `Writable` default reflection;
t-strings. `enum` and `union` are now **keywords**, so rename identifiers
with those names.

## Gotchas when migrating

- `@always_inline` still compiles with no warning, and `@inline(.always)` is
  the spelling `mojo-syntax` uses. Neither appears in the release notes.
- Some diagnostics point somewhere else: `__copyinit__` reports
  `'None' has no attributes`, and `str()` reports "did you mean 'std'?".
  Use the table, not the fix-it.
- A probe file named after a stdlib module (`math.mojo`) fails with
  `module 'math' cannot import itself`. Rename test files.

## Sources

- https://mojolang.org/releases/ (repo `Mojo/docs/site/releases/v0.24.1.md` … `v1.3.0.md`, `Mojo/docs/site/nightly-changelog.md` @ d2c19f4acb126a0de9b2f555aad60716e4d422e7). Key lines: v1.0.0b2 "`fn` is now an error"; v1.2.0 removal of `has_nvidia_gpu_accelerator()` and the AMD/Apple variants; v1.1.0 "Removed the legacy constructs … `fn`, `alias`"; v0.25.7 "The `mojo test` command has been removed"; v1.3.0 removal of `UnsafePointer` and the `Pointer.load/store/free` methods.
- Compiler probes: Mojo 1.4.0.dev2026121718 on x86-64 Linux (one file per construct, `mojo build`).
- `upstream/modular-skills/mojo-syntax/SKILL.md` (removed-syntax table, kept consistent with this file).
