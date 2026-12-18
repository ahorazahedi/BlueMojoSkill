# Rust and Mojo: C ABI vs Python bridge vs porting

## Three ways to connect Rust and Mojo

| Route | How | Status | Choose when |
|-------|-----|--------|-------------|
| Direct C ABI (this skill) | `extern "C"` + `external_call` / `@export abi(.c)` | native + external (cargo) | Hot calls, no Python runtime wanted, a single binary |
| Through Python | Rust → PyO3 extension module, Mojo → `Python.import_module` (see `mojo-python-interop`). Or Mojo → `PythonModuleBuilder` extension, Rust → PyO3 embedding | external (PyO3, CPython) | Both sides already have Python bindings and calls are coarse (one call per large batch) |
| Port to Mojo | rewrite the Rust kernel in Mojo | native | The boundary sits inside a hot loop, or you want Mojo SIMD/GPU on that code (see `mojo-code-migration`) |

Going through Python adds CPython object boxing, GIL acquisition and dynamic
dispatch to every call, plus a CPython dependency at run time. The C ABI path
adds only an indirect call. Use Python only as glue that already exists.

## Performance: what to expect (direction, not numbers)

> No timings are reported here. None were measured by this skill's scripts.

- **Per-call cost:** a direct `external_call` into a linked `.so` is an
  ordinary call through the PLT. `OwnedDLHandle.get_function` adds a
  function-pointer load. Both are tiny next to the work in any loop over a
  buffer, and they dominate only for per-element calls. Batch the work:
  pass `(ptr, len)` and loop on the far side.
- **No inlining across the boundary.** Mojo compiles with its own LLVM
  pipeline. Rust's cross-language LTO (`-Clinker-plugin-lto`) needs both
  sides to emit LLVM bitcode for a compatible LLVM version into one LTO link.
  Mojo offers `--emit llvm-bitcode`, but no documented route feeds it into
  rustc's LTO.
  > **Unverified:** cross-language LTO between Mojo and Rust was not
  > attempted. Treat every call as an opaque, non-inlined call: the compiler
  > can't vectorize across it, hoist out of it, or constant-fold through it.
- **Aliasing:** both sides see raw pointers. Rust can't assume `noalias` on
  data Mojo also holds, and the reverse also holds. Keep buffers exclusively
  owned during a call.
- **Callbacks per element** (`rs_for_each` calling back into Mojo) are the
  slowest shape, at two non-inlinable calls per element. Use them for control
  (progress, logging), not for arithmetic.
- **Benchmark both sides** with the same input. Check correctness against the
  Rust reference first, then time it (see `../mojo-kernel-benchmarking/SKILL.md`).

## When to port Rust code to Mojo instead

Port when **most** of these hold:

1. The Rust function is a numeric kernel (loops over slices, SIMD, maybe
   rayon) called in a hot loop from Mojo, or you want it on a GPU.
2. It uses few Rust crates. Its dependencies are `std` + `rayon` +
   `ndarray`-style code, not `tokio`, `serde` or a large crate ecosystem.
3. Its ownership model is simple: buffers in, buffers out, no long-lived
   graphs of `Rc<RefCell<..>>`.

Keep Rust behind the C ABI when the code is I/O, async, parsing, crypto,
or depends on mature crates. Also keep it when correctness relies on Rust's
borrow checker over complex shared state. Mojo origins don't cover every
pattern the borrow checker does. Keep it, too, when another team owns the
crate.

Migration recipe: keep the Rust function as the reference implementation and
call it from Mojo through this skill's FFI. Then write the Mojo port and
differential-test the two on random inputs. Switch over once they agree and
the benchmark shows a win. See `../mojo-code-migration/SKILL.md`.

## Sources

- https://mojolang.org/docs/manual/interop/interoperability/ (repo `Mojo/docs/site/manual/interop/interoperability.mdx` @ d2c19f4acb126a0de9b2f555aad60716e4d422e7)
- https://doc.rust-lang.org/rustc/linker-plugin-lto.html (cross-language LTO requirements)
- https://pyo3.rs/ (Rust↔Python bindings)
- `mojo build --help` (`--emit llvm-bitcode`, `--emit object` EXPERIMENTAL), Mojo 1.4.0.dev2026121718
