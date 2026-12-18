# Mojo calling Rust

The Rust crate exposes a C ABI. Mojo calls it with `external_call` (the library
is linked at build time) or with `OwnedDLHandle` (the library is loaded at run
time). Every row here was compiled and run with
`examples/mojo_calls_rust/` unless it is marked otherwise.

## Rust side: the export template (edition 2024)

```rust
// Cargo.toml: [lib] crate-type = ["cdylib", "staticlib"]
#[unsafe(no_mangle)]                       // edition 2024: `unsafe(...)` is required
pub unsafe extern "C" fn rs_dot(a: *const f64, b: *const f64, n: usize) -> f64 {
    if n == 0 { return 0.0; }              // from_raw_parts needs non-null, even for len 0
    let (a, b) = unsafe { (std::slice::from_raw_parts(a, n),
                           std::slice::from_raw_parts(b, n)) };
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
```

- `#[no_mangle]` without `unsafe(...)` and `extern "C" { ... }` blocks without
  `unsafe` are errors in edition 2024. Edition 2021 still accepts the old forms.
- `pub extern "C" fn` with no `unsafe` is fine when the function takes no raw
  pointers it must trust. Mark pointer-taking exports `unsafe extern "C" fn`
  so Rust callers see the contract too.
- Use `cdylib` for a `.so`/`.dylib` and `staticlib` for a `.a`. A `lib`/`rlib`
  crate exports nothing C can link.
- `cbindgen` turns the crate into a C header. It emits C, C++ or Cython, not
  Mojo, so translate the header into Mojo by hand. The header is still the best
  contract to review against.

## Type map

| Rust (`repr(C)` side)                   | Mojo declaration                                           | Notes |
|-----------------------------------------|------------------------------------------------------------|-------|
| `i8..i64`, `u8..u64`                    | `Int8..Int64`, `UInt8..UInt64`                             | exact widths |
| `i32` used as C `int`                   | `c_int`                                                    | pass `c_int(5)`, not a bare `5`. A bare literal is a 64-bit `Int` |
| `usize` / `isize`                       | `c_size_t` (= `UInt`) / `c_ssize_t` (= `Int`)              | |
| `f32` / `f64`                           | `Float32` / `Float64`                                      | |
| `bool`                                  | `Bool`                                                     | 1 byte on both sides (std.ffi docs). Not exercised in the example |
| `char` (Rust)                           | `UInt32`                                                   | a Rust `char` is a 4-byte Unicode scalar, **not** C `char`. For bytes use `u8` / `c_char` |
| `*const T` / `*mut T` (non-null)        | pass `Pointer(to=x)`, `list.unsafe_ptr()`, `span.unsafe_ptr()` | `external_call` infers argument types from the values you pass |
| nullable `*mut T` returned              | `Optional[Pointer[T, MutUntrackedOrigin]]`           | unwrap with `guard case .some(p) = r else: ...` |
| `*mut c_void` / opaque `Box` handle     | `Optional[MutOpaquePointer[MutUntrackedOrigin]]`     | `from std.memory import MutOpaquePointer` |
| `#[repr(C)] struct` (by value)          | `@fieldwise_init struct S(RegisterPassable)`, same field order | `RegisterPassable` is needed only to *return* it through `external_call`/`get_function` |
| fieldless `#[repr(i32)] enum`           | `comptime` `c_int` constants                               | a Mojo `enum` has no stable layout (1.3.0 notes) |
| `extern "C" fn(f64, *mut c_void)`       | `def cb(v: Float64, ctx: MutOpaquePointer[MutUntrackedOrigin]) abi(.c)` | thin (no captures). Pass the function name |
| `Option<extern "C" fn>` (nullable)      | not representable                                          | an `Optional` of a function type isn't pointer-sized (Mojo data-types docs). Always pass a real function |
| `&str`, `String`, `Vec<T>`, `Result`, trait objects, `Option<T>` by value | do not cross | use ptr+len, C strings, status codes and handles |

Name collisions: the symbol namespace is flat. A Rust export named like a
libc symbol (`free`, `div`) clashes with libc. If the Mojo stdlib also
declares that symbol through `external_call` with different types, the build
fails with a conflicting-signature error. Prefix every export (`rs_`).

## Linking: verified recipes (Linux x86-64)

| Mode | Command | Status |
|------|---------|--------|
| Shared library, build time | `mojo build app.mojo -Xlinker -L$DIR -Xlinker -lrustlib -Xlinker -rpath -Xlinker $DIR` | native, verified |
| Same, under `mojo run` | `mojo run -Xlinker -L$DIR -Xlinker -lrustlib app.mojo` (flags **before** the file) | native, verified; rpath not needed |
| Static library | `mojo build app.mojo -Xlinker $DIR/librustlib.a` | native, verified. Mojo already links `-lc -lm -ldl -lpthread`, so the libs that `cargo rustc -- --print native-static-libs` lists were not needed for this crate. Add them with more `-Xlinker` flags if the link fails |
| Load at run time | `var lib = OwnedDLHandle("./librustlib.so")` then `lib.get_function[RetT]("rs_x")(args...)` | native, verified, including 24-byte structs by value in and out |

- Every linker argument needs its own `-Xlinker`. `mojo build -lfoo` and
  `-L.` are not mojo flags. `-Xlinker -rpath -Xlinker '$ORIGIN'` makes the
  binary relocatable together with the `.so`.
- `OwnedDLHandle`: a relative path is resolved against the **working
  directory**, not the executable's directory. `get_function` takes **only
  the return type**, so it does not check argument types. Keep the handle
  alive and never reassign it while a callable from it is in use, because
  reassigning closes the library. `get_function` cannot call variadic
  functions. Missing libraries and symbols raise errors you can catch.
- Larger `#[repr(C)]` structs: the old bug where structs over 16 bytes passed
  by value were corrupted (modular/modular #3144, #5846) is closed. In the
  example, a 24-byte `Vec3` passes correctly as an argument and as a return
  value through both `external_call` and `get_function` on this nightly.
  > **Unverified:** AArch64 / Apple silicon struct passing was not exercised.
  > If one side's results look wrong, pass large structs by pointer instead
  > (`rs_vec3_cross_ptr` in the example).

## Strings

| Direction | Rust | Mojo |
|-----------|------|------|
| Mojo → Rust, borrowed, NUL-terminated | `CStr::from_ptr(p)` | `s.as_c_string_span()`. `s` must be a `var`, because Mojo may append the NUL. Take a fresh span right before each call |
| Mojo → Rust, borrowed, ptr+len (no NUL) | `slice::from_raw_parts(p, len)` then `str::from_utf8` | `var b = s.as_bytes()`, then pass `b.unsafe_ptr(), c_size_t(len(b))` |
| Rust → Mojo, new string | `CString::new(..)?.into_raw()` | `RustStr = Optional[Pointer[c_char, MutUntrackedOrigin]]`. Copy it with `String(from_utf8=CStringSpan(unsafe_from_ptr=p).as_bytes())`, then call **`rs_string_free(p)`** |

`external_call` rejects a raw `String` argument at compile time. A callable
from `get_function` does **not**: it passes the `String` struct's bytes,
which is undefined behavior. Free Rust memory with the Rust function that
matches its allocation (`CString::from_raw`, `Box::from_raw`). Never use
libc `free` and never Mojo `dealloc`.

## Callbacks (Mojo function → Rust)

This works and is verified. Write a thin top-level function with `abi(.c)`
and pass it by name, with a context pointer for state:

```mojo
comptime Ctx = MutOpaquePointer[MutUntrackedOrigin]
def on_value(v: Float64, ctx: Ctx) abi(.c):      # can't `raises`
    var st = ctx.unsafe_bitcast[SumState]()
    st[].total += v
external_call["rs_for_each", NoneType](buf.unsafe_ptr(), c_size_t(n), on_value, Pointer(to=st))
```

- `external_call` accepts **any** argument, so a capturing closure also
  compiles there. Nothing protects you, so keep callbacks top-level and thin.
- If Rust *stores* the callback or context (a registry, a thread), keep the
  Mojo state alive past its last visible use. Mojo destroys values ASAP
  (after their last use), so add `_ = st^` after the last callback.
- An `abi(.c)` callback cannot raise. Record errors in the context.
- If Rust runs the callback on its own threads, the callback must be
  thread-safe. A callback that uses Mojo's runtime (`parallelize`) must call
  `initialize_runtime()` first (see `rust-calls-mojo.md`).

## Errors and panics

- Return a status code (`i32`) plus an out-pointer (`Pointer(to=result)` on
  the Mojo side), or return null. Convert to `raise` in a small Mojo wrapper.
- **A panic must not leave an `extern "C"` function.** Since Rust 1.81 an
  unwind out of `extern "C"` aborts the process. Verified: `mojo run` exits
  134 with "panic in a function that cannot unwind". Wrap any body that can
  panic, including integer `/`, slice indexing, `unwrap` and allocation, in
  `std::panic::catch_unwind(AssertUnwindSafe(|| ...))` and map `Err` to a
  status code. The default panic hook still prints to stderr. Install
  `std::panic::set_hook` to silence or redirect it.
- `catch_unwind` does nothing under `panic = "abort"`. Keep the default
  `panic = "unwind"` in the cdylib profile when you rely on it.
- Using `extern "C-unwind"` lets panics cross the boundary. Mojo cannot catch
  a Rust panic, so don't use it here.

## Ownership rules

| Data | Allocated by | Freed by |
|------|--------------|----------|
| Buffers Mojo passes (`List.unsafe_ptr()`) | Mojo | Mojo, automatically. Valid only during the call, and only until the next `append` |
| `Box`/`CString` Rust returns | Rust | Rust's exported `*_free` |
| Handle (`Box::into_raw`) | Rust | `rs_*_free(handle)` exactly once. Wrap it in a Mojo struct whose `__deinit__` calls the free |
| Callback context | Mojo | Mojo, after the last callback |

## Thread safety

An exported Rust function may be called from Mojo `parallelize` workers at
the same time. If it touches globals, use `static` atomics or `Mutex`. Never
use `static mut`. A handle used from several Mojo threads needs interior
locking on the Rust side, because Mojo cannot see what a `*mut Counter`
aliases.

## Sources

- https://mojolang.org/docs/manual/interop/libraries/ and https://mojolang.org/docs/manual/interop/data-types/ (repo: `Mojo/docs/site/manual/interop/{libraries,data-types,passing-data-to-c,safety}.mdx` @ d2c19f4acb126a0de9b2f555aad60716e4d422e7)
- `Mojo/stdlib/std/ffi/__init__.mojo` (`external_call`, `OwnedDLHandle`, `_DLCallable`, the `String` argument assert) @ d2c19f4
- https://doc.rust-lang.org/edition-guide/rust-2024/unsafe-attributes.html , https://doc.rust-lang.org/edition-guide/rust-2024/unsafe-extern.html
- https://doc.rust-lang.org/nomicon/ffi.html (FFI and panics, `catch_unwind`)
- https://blog.rust-lang.org/2024/09/05/Rust-1.81.0/ (abort on uncaught panic in `extern "C"`)
- https://github.com/mozilla/cbindgen
- https://github.com/modular/modular/issues/5846 and /3144 (struct-by-value bugs, closed)
- https://forum.modular.com/t/wgpu-mojo-wgpu-native-bindings/2957 (community FFI pitfalls: ASAP destruction, string lifetimes)
