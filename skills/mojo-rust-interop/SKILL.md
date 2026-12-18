---
name: mojo-rust-interop
description: >-
  Call Rust from Mojo and Mojo from Rust through the C ABI. Covers Rust cdylib/staticlib exports (extern "C", #[unsafe(no_mangle)], repr(C)), the Mojo side (external_call, OwnedDLHandle, -Xlinker link flags), @export abi(.c) Mojo shared libraries linked from Cargo build.rs, and passing scalars, buffers (List.unsafe_ptr / Span), structs, C strings, callbacks, error codes and opaque handles. Also covers who frees what, catch_unwind for panics, initialize_runtime, and shipping the Mojo runtime libs. Use when a user mentions Rust + Mojo, FFI, cargo, cdylib, staticlib, cbindgen, build.rs linking a Mojo .so, "call my Rust crate from Mojo", "use Mojo kernels from Rust", or is deciding whether to bridge through Python or port the Rust code to Mojo. Not for porting Rust code itself (use mojo-code-migration).
license: Apache-2.0
compatibility: Mojo 1.4 nightly (pixi), Rust 1.85+ (edition 2024; verified with rustc 1.100.1), Linux x86-64 verified; macOS steps from official docs, unverified. CPU only.
metadata:
  version: "0.1.0"
  mojo-version: "1.4.0.dev2026121718"
  verified-on: "x86-64 Linux CPU, rustc 1.100.1, Mojo 1.4.0.dev2026121718"
---

Rust and Mojo meet only at the **C ABI**. Both sides declare the same C
signature by hand, and nothing checks that the two match. This skill covers
the Rust-specific layer and the build glue. The official Mojo interop manual
covers the general C FFI rules. **Pair with `mojo-syntax`** for all Mojo code.

## When to use / when not to

- Use for: linking a Rust crate into a Mojo program, exposing Mojo kernels to
  a Rust application, or reviewing an FFI boundary between the two.
- Not for: Python bindings (`mojo-python-interop`), plain C libraries (the
  same `external_call` rules apply, but there is no Rust layer), or porting
  Rust to Mojo (`mojo-code-migration`).

## Decision guide

| Goal | Technique | Status | Reference |
|------|-----------|--------|-----------|
| Call a Rust crate from Mojo, linked at build time | `cdylib` + `external_call` + `-Xlinker -L/-l/-rpath` | native + external (cargo) | [mojo-calls-rust](references/mojo-calls-rust.md) |
| Ship one Mojo binary with Rust inside | `staticlib` + `-Xlinker path/librust.a` | native + external | [mojo-calls-rust](references/mojo-calls-rust.md) |
| Optional or plugin Rust library | `OwnedDLHandle(path).get_function[Ret]("sym")` | native | [mojo-calls-rust](references/mojo-calls-rust.md) |
| Rust app uses Mojo kernels | `@export def f(...) abi(.c)` + `mojo build --emit shared-lib` + `build.rs` | native + external | [rust-calls-mojo](references/rust-calls-mojo.md) |
| Mojo code statically inside a Rust binary | `--emit object` + `ar` + link the Mojo runtime `.so` files | experimental | [rust-calls-mojo](references/rust-calls-mojo.md) |
| Mojo function as a Rust callback | top-level `def cb(...) abi(.c)` + `void*` context | native | [mojo-calls-rust](references/mojo-calls-rust.md) |
| Rust closure / trait object / `Result` / `String` to Mojo | not possible directly: use a handle, a status code, or ptr+len | unsupported | [mojo-calls-rust](references/mojo-calls-rust.md) |
| Bridge through Python, or port to Mojo instead? | weigh call granularity and dependencies | — | [tradeoffs](references/tradeoffs.md) |

## Core patterns (compiled; full versions in `examples/`)

```rust
// Rust (edition 2024). Cargo.toml: [lib] crate-type = ["cdylib", "staticlib"]
#[repr(C)] pub struct Vec3 { pub x: f64, pub y: f64, pub z: f64 }
#[unsafe(no_mangle)]
pub extern "C" fn rs_vec3_norm(v: Vec3) -> f64 { (v.x*v.x + v.y*v.y + v.z*v.z).sqrt() }
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rs_greet(name: *const c_char) -> *mut c_char { /* CString::into_raw */ }
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rs_string_free(s: *mut c_char) { if !s.is_null() { drop(unsafe { CString::from_raw(s) }) } }
```

```mojo
from std.ffi import external_call, c_char, c_size_t, CStringSpan

@fieldwise_init
struct Vec3(RegisterPassable):        # RegisterPassable: needed to *return* it via external_call
    var x: Float64
    var y: Float64
    var z: Float64

comptime RustStr = Optional[Pointer[c_char, MutUntrackedOrigin]]

def main() raises:
    var n = external_call["rs_vec3_norm", Float64](Vec3(1.0, 2.0, 2.0))
    var a = List[Float64](length=8, fill=1.0)
    var d = external_call["rs_dot", Float64](a.unsafe_ptr(), a.unsafe_ptr(), c_size_t(len(a)))
    var name = String("Mojo")                                  # must be `var`
    guard case .some(p) = external_call["rs_greet", RustStr](name.as_c_string_span()) else:
        raise Error("rs_greet returned null")
    var s = String(from_utf8=CStringSpan(unsafe_from_ptr=p).as_bytes())  # copy...
    external_call["rs_string_free", NoneType](p)                          # ...then Rust frees
```

```bash
cargo build --release                                  # -> target/release/librustlib.so
mojo build app.mojo -o app -Xlinker -L$LIB -Xlinker -lrustlib -Xlinker -rpath -Xlinker $LIB
mojo run -Xlinker -L$LIB -Xlinker -lrustlib app.mojo   # linker flags go BEFORE the file
```

Reverse direction (Mojo exports, Rust links):

```mojo
@export("mojo_dot")
def mojo_dot(a: Pointer[Float64, ImmUntrackedOrigin],
             b: Pointer[Float64, ImmUntrackedOrigin], n: c_size_t) abi(.c) -> Float64: ...
```

```rust
unsafe extern "C" { fn mojo_dot(a: *const f64, b: *const f64, n: usize) -> f64; }
// build.rs: run `mojo build k.mojo --emit shared-lib -o $OUT_DIR/libk.so`, then
// cargo:rustc-link-search=native=$OUT_DIR, cargo:rustc-link-lib=dylib=k, -Wl,-rpath
```

## Pitfalls

| WRONG | CORRECT |
|-------|---------|
| `mojo build app.mojo -L. -lrustlib` | one `-Xlinker` per argument: `-Xlinker -L. -Xlinker -lrustlib` |
| `#[no_mangle]` / `extern "C" { }` in edition 2024 | `#[unsafe(no_mangle)]` / `unsafe extern "C" { }` |
| `external_call["rs_add", c_int](40, 2)` | `c_int(40), c_int(2)`. A bare literal is a 64-bit `Int` |
| `external_call[...](my_string)` | `my_string.as_c_string_span()` (a `String` is a compile error there, but `get_function` callables accept one silently) |
| Freeing a Rust `CString`/`Box` with libc `free` or Mojo `dealloc` | the crate's exported `rs_*_free`. The allocator that allocated it frees it |
| Letting a panic escape `extern "C"` | `catch_unwind(AssertUnwindSafe(..))` → status code. An escaping panic aborts the process (verified, exit 134) |
| A Rust `char` param mapped to `c_char` | Rust `char` = 4-byte scalar (`UInt32`). Use `u8`/`c_char` for bytes |
| `Option<extern "C" fn>` (nullable callback) | always pass a real function. Mojo can't represent a null function pointer |
| Mojo export using `parallelize` without setup | call `initialize_runtime()` first. Without it the Rust host segfaults (verified) |
| `@export def f(...) -> T:` without `abi(.c)`, or with `raises` | `abi(.c)`, no `raises`. Return status codes |
| Shipping `libmojo_kernels.so` alone | it NEEDs `libKGENCompilerRTShared.so` + `libAsyncRTMojoBindings.so` (and their deps) via an absolute RUNPATH into the build env. Ship them too |
| Rust keeps a pointer to a Mojo `List` and Mojo later `append`s or drops it | re-fetch `unsafe_ptr()` per call. Keep the value alive (`_ = x^`) past Rust's last use |
| `cargo build` calling bare `mojo` outside the env | pass `MOJO="pixi run --manifest-path .../pixi.toml mojo"` to `build.rs` |

## Verification workflow

1. **Correctness:** each example asserts results against an independent
   computation on the other side. Run `scripts/build.sh all`. It builds the
   cdylib, the staticlib and the Mojo shared lib, runs all three
   configurations, and exits non-zero on any mismatch.
2. **Symbols:** `nm -D --defined-only lib.so | grep prefix_` shows each
   export. `readelf -d lib.so | grep -E 'NEEDED|RUNPATH'` shows the runtime
   dependencies you must ship.
3. **Sanitize:** `mojo build --sanitize address` on the Mojo side, and Rust
   `cargo +nightly` with `-Zsanitizer=address` (both external), to catch
   ownership bugs at the boundary.
4. **Benchmark** only coarse-grained calls, with the Rust implementation as
   the reference ([tradeoffs](references/tradeoffs.md),
   `../mojo-kernel-benchmarking/SKILL.md`).

## References

- [references/mojo-calls-rust.md](references/mojo-calls-rust.md): type map, link modes (dynamic, static, dlopen, `mojo run`), strings, callbacks, panics, ownership, threads.
- [references/rust-calls-mojo.md](references/rust-calls-mojo.md): export rules, `build.rs`, runtime-library distribution, `--emit object`, threads.
- [references/tradeoffs.md](references/tradeoffs.md): C ABI vs Python bridge vs porting; performance direction (no cross-boundary inlining).
- `examples/mojo_calls_rust/` (Rust crate + `call_rust.mojo`) and `examples/rust_calls_mojo/` (Cargo crate + `build.rs` + `mojo_kernels.mojo`), both built and run by `scripts/build.sh`.
- Official Mojo manual: https://mojolang.org/docs/manual/interop/ (C types, ownership table, safety checklist).

## Related skills

- `mojo-syntax`: current Mojo syntax (pointers, origins, `def`, `comptime`).
- `mojo-python-interop`: when the bridge should be Python (PyO3 ↔ `std.python`).
- `mojo-code-migration`: porting the Rust code to Mojo (the Rust → Mojo concept map).
- `mojo-kernel-benchmarking`: timing the Rust reference against the Mojo port.
