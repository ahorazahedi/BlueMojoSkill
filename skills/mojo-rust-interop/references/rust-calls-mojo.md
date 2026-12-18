# Rust calling Mojo

Mojo exports C-ABI functions with `@export` and `abi(.c)`. You build them as a
shared library (or an object file) and link that into a Cargo crate from
`build.rs`. Verified end to end by `examples/rust_calls_mojo/`.

## Mojo side

```mojo
comptime RO[T: AnyType] = Pointer[T, ImmUntrackedOrigin]   # caller-owned, read-only
comptime RW[T: AnyType] = Pointer[T, MutUntrackedOrigin]

@export("mojo_dot")
def mojo_dot(a: RO[Float64], b: RO[Float64], n: c_size_t) abi(.c) -> Float64:
    var sa = Span(unsafe_ptr=a, length=Int(n))
    ...
```

| Rule | Why |
|------|-----|
| Always write `abi(.c)` on an export | Without it you only get a warning, and the function uses the Mojo ABI, so Rust calls it with the wrong convention |
| An `abi(.c)` function can't `raises` | Use `try/except` inside and return a status code (`mojo_parse_positive` in the example) |
| Exported arguments are untracked pointers (`*UntrackedOrigin`), not `_` | Foreign memory has no Mojo owner. The `_` origin rule in `mojo-syntax` covers Mojo-to-Mojo helpers |
| Export only C types | An export taking `String`/`List` compiles, but Rust can't build those values |
| No `main()` in the file | `--emit shared-lib` rejects it |
| `initialize_runtime()` first in any export that uses `parallelize` or other runtime worker threads | Verified: omitting it **segfaults** a Rust host (no Mojo `main` ran). The call is idempotent and cheap. `from std.runtime import initialize_runtime` |
| Return new memory with `alloc(...).unsafe_leak()` plus an exported `*_free` that rebuilds the `Allocation` | Rust must never `free()`/`drop` Mojo memory |
| Pointer arguments are non-null | Rust must not pass a null where Mojo declared `Pointer`. An empty `Vec`'s `as_ptr()` is dangling-but-non-null, which is fine when `n == 0` and Mojo doesn't read |

Callbacks from Rust: declare `comptime MapFn = def(Float64) thin abi(.c) -> Float64`
and take `f: MapFn`. Rust passes an `extern "C" fn(f64) -> f64`. Verified. The
Rust callback must not panic. A panic would abort, because it cannot unwind
through Mojo frames.

## Rust side

```rust
#[repr(C)] #[derive(Clone, Copy)] struct Vec3 { x: f64, y: f64, z: f64 }

unsafe extern "C" {                        // edition 2024: `unsafe extern` required
    fn mojo_dot(a: *const f64, b: *const f64, n: usize) -> f64;
    fn mojo_vec3_add(a: Vec3, b: Vec3) -> Vec3;      // 24-byte struct by value: verified
    fn mojo_upper(s: *const c_char) -> *mut c_char;
    fn mojo_string_free(s: *mut c_char);
}
```

Wrap each call in a safe Rust function that owns the conversion
(`CString::new`, `CStr::from_ptr(..).to_string_lossy().into_owned()`) and the
matching free. Nothing checks these declarations against the Mojo file, so
review them as a pair, or generate both from one table.

### build.rs (the verified version is in the example)

```rust
let mojo = env::var("MOJO").unwrap_or_else(|_| "mojo".into());  // e.g. "pixi run --manifest-path ... mojo"
let mut w = mojo.split_whitespace();
let ok = Command::new(w.next().unwrap()).args(w)
    .args(["build", src, "--emit", "shared-lib", "-o"]).arg(out.join("libmojo_kernels.so"))
    .status().unwrap().success();
assert!(ok);
println!("cargo:rerun-if-changed={src}");
println!("cargo:rustc-link-search=native={}", out.display());
println!("cargo:rustc-link-lib=dylib=mojo_kernels");
println!("cargo:rustc-link-arg=-Wl,-rpath,{}", out.display());
```

- The `mojo` binary only works inside its environment. Running
  `.pixi/envs/default/bin/mojo` directly without activation fails with
  `unable to locate module 'std'`. So `build.rs` takes the full command from
  `$MOJO` (`pixi run ... mojo`), or `cargo` is run from `pixi shell`.

## Runtime dependencies and distribution (important)

A Mojo `--emit shared-lib` is not self-contained. On this nightly,
`libmojo_kernels.so` has `NEEDED libKGENCompilerRTShared.so` and
`libAsyncRTMojoBindings.so`, which pull in `libAsyncRTRuntimeGlobals`,
`libMSupportGlobals`, `libLLVMSupport`, `libMDriver` and others. It also
carries an **absolute `RUNPATH` into the pixi env that built it** (check
with `readelf -d`). Consequences:

- It works on the build machine with no `LD_LIBRARY_PATH`. On another
  machine, or after the env is deleted, loading fails.
- To ship it, copy those runtime libs next to your binary and point an rpath
  at them (`-Wl,-rpath,$ORIGIN/lib`), or install the same `mojo` conda
  package on the target and set `LD_LIBRARY_PATH`.
  > **Unverified:** whether Modular's license allows redistributing those
  > libs. Check the `mojo` package license before you vendor them.

### Static alternative: `--emit object` (experimental)

`mojo build k.mojo --emit object -o k.o` (`--help` labels it EXPERIMENTAL)
leaves `KGEN_CompilerRT_*` / `AsyncRT_*` symbols undefined. Verified link:

```bash
ar rcs libmk.a k.o
rustc --edition 2024 -O main.rs -L . -l static=mk \
  -L "$ENV/lib" -l dylib=KGENCompilerRTShared -l dylib=AsyncRTMojoBindings \
  -C link-arg=-Wl,-rpath,"$ENV/lib"
```

The Mojo code is now inside the Rust binary, but the runtime `.so` files are
still needed. This method has the same distribution problem as the shared
library.

## Threads

Verified: 8 Rust `std::thread`s calling `mojo_dot` and the `parallelize`-based
`mojo_parallel_square` at the same time all returned correct results.
`initialize_runtime()` covers every thread in the process.

## macOS

> **Unverified here (Linux only):** the official docs use `.dylib`,
> `install_name_tool -id @rpath/libX.dylib`, and `-Wl,-rpath,@loader_path`
> in place of `$ORIGIN`.

## Sources

- https://mojolang.org/docs/manual/interop/passing-data-to-mojo/ , https://mojolang.org/docs/manual/interop/interoperability/ , https://mojolang.org/docs/manual/interop/safety/ (repo `Mojo/docs/site/manual/interop/*.mdx` and `Mojo/docs/site/code/manual/interop/passing-data-to-mojo/exports_c_host.mojo` @ d2c19f4acb126a0de9b2f555aad60716e4d422e7)
- `Mojo/stdlib/std/runtime/__init__.mojo` (`initialize_runtime`) @ d2c19f4
- `max/mojo/max/algorithm/backend/cpu/parallelize.mojo` (`parallelize`) @ d2c19f4
- https://doc.rust-lang.org/cargo/reference/build-scripts.html (`rustc-link-lib`, `rustc-link-search`, `rustc-link-arg`)
- https://doc.rust-lang.org/edition-guide/rust-2024/unsafe-extern.html
- https://docs.rs/crate/pyroxide/latest (community Rust↔Mojo bridge: Rust-owned buffers, `catch_unwind` around calls; Mojo 0.26 era)
