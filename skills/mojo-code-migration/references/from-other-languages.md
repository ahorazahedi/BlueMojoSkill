# Porting Python, C/C++, CUDA and Rust code to Mojo

Only the mappings an agent tends to get wrong are listed here. Write all code
in current syntax (`mojo-syntax`). Rows marked *probe* were compiled on
1.4.0.dev2026121718. The Rust rows are exercised in
`examples/rust_concepts.mojo`.

## Python → Mojo

The official guide is https://mojolang.org/docs/manual/python-to-mojo/ . Read
it first. Traps it covers that agents still hit:

| Python habit | Mojo reality |
|--------------|--------------|
| `[1, 2, 3]` is a growable list | Unannotated, it is `Array[Int, 3]` (fixed size). Write `var xs: List[Int] = [...]` |
| `int` never overflows | `Int` is 64-bit and **wraps silently**: `Int64.max + 1` prints `-9223372036854775808` (*probe*). Check ranges yourself |
| `-7 / 2 == -3.5`, `-7 // 2 == -4` | `Int / Int` is an `Int` that **truncates toward zero**: `-7 / 2 == -3`, while `//` floors (`-4`) and `%` gives `1` (*probe*). Integer *literals* `7 / 2` give `3.5` |
| `d[k]` raises `KeyError` | `Dict.__getitem__` raises, so the function needs `raises` (*probe*) |
| `str(x)`, `len(s)` | `String(x)`; `s.byte_length()` / `s.count_codepoints()` |
| duck typing | a trait plus a parameter: `def f[T: MyTrait](x: T)` |
| mutable arguments by reference | arguments are immutable by default. Use `mut x` to mutate the caller's value and `var x` to take ownership |
| keep calling numpy, etc. | allowed during migration: `Python.import_module` (`mojo-python-interop`) |

Strategy: move hot functions first, and call them from Python through a
`PythonModuleBuilder` extension (`mojo-python-interop`). The rest of the
program stays in Python as the test harness and the reference.

## C / C++ → Mojo

| C/C++ | Mojo |
|-------|------|
| `T*` + `size_t n` parameter | `Span[T, _]` for Mojo callers. `ImmPointer[T, _]`/`MutPointer[T, _]` only where a pointer is unavoidable |
| `malloc`/`new[]` + `free` | `List[T](length=n, fill=v)`. `alloc(Layout[T](length=n))` + `dealloc` only for custom containers (`mojo-syntax`) |
| RAII destructor | `__deinit__(deinit self)`. **Mojo destroys values after their last use, not at scope end**, so keep a value alive with `_ = x^` when raw pointers into it outlive its last visible use |
| templates / `constexpr` | parameters `[T: Trait, N: Int]`, `comptime`, `comptime if/for` |
| `#pragma unroll` | `comptime for` |
| `#define` constants, C enums | `comptime X: c_int = …`; a Mojo `enum` for internal code |
| `union` (C) | `UnsafeUnion` at a C boundary; Mojo `union` (tagged) internally |
| intrinsics / `__m256` | `SIMD[DType.float32, 8]`, `vectorize` (`std.algorithm`) |
| OpenMP `parallel for` | `parallelize` (`from max.algorithm import parallelize`) |
| exceptions | `raises` / typed `raises T` |
| keep an existing C library | call it, don't port it: `external_call` (the C pattern in `mojo-rust-interop` is identical) |

## CUDA → Mojo GPU

`mojo-gpu-fundamentals` owns the core table (kernel definition, launch,
buffers, `barrier`, warp ops, atomics). These gaps come up in migrations:

| CUDA | Mojo approach | Status |
|------|---------------|--------|
| C++ templates on kernels | kernel parameters. Bind them before `enqueue_function` (see gpu-fundamentals "bind parameters") | native |
| `#pragma unroll` in kernels | `comptime for` | native |
| `__device__` helper functions | plain `def`, called from the kernel | native |
| `float*` kernel args | `TileTensor` with `MutUntrackedOrigin`/`ImmUntrackedOrigin` at the entry point (gpu-fundamentals) | native |
| `unsigned` thread math | indices are `Int` since 1.0.0b1; scalar kernel-argument rules: [gpu-fundamentals](../../../upstream/modular-skills/mojo-gpu-fundamentals/SKILL.md) | native |
| `cudaEvent` timing | `mojo-kernel-benchmarking` | native |
| cuBLAS / cuDNN / Thrust / CUB calls | cuBLAS GEMM: `linalg.matmul.vendor.blas.matmul`, measured in [nvidia tensor-cores](../../mojo-nvidia-optimization/references/tensor-cores.md). Others: no drop-in; port the kernel, use MAX kernels, or call the vendor library over FFI | internal (cuBLAS); external (FFI), unverified |
| PTX inline asm | `inlined_assembly` lives in the private `std/sys/_assembly.mojo` module; not exercised here | internal; unverified |

Port one kernel at a time. Keep the CUDA build as the reference, copy outputs
back to the host and compare with a tolerance.

## Rust → Mojo

| Rust | Mojo | Note |
|------|------|------|
| `fn f<T: Tr>(x: &T)` | `def f[T: Tr](x: T)` | parameters live in `[...]`. Default convention `imm` ≈ `&T` |
| `&mut T` | `mut x: T` | |
| move (`let b = a;`) | `var b = a^` | `^` is explicit. Non-`ImplicitlyCopyable` values error without `^` or `.copy()` |
| `Clone` / `.clone()` | `Copyable` / `.copy()` | |
| `Copy` | `ImplicitlyCopyable` (`TrivialRegisterPassable` for POD) | |
| `Drop` | `__deinit__(deinit self)` | runs after the **last use**, not at end of scope |
| lifetimes `'a` | origins: `ref[origin] self -> ref[origin] T`, `Span[T, origin]`, `origin_of(x)` | no lifetime-elision rules to mirror. Signatures take `_` (`mojo-syntax`) |
| `enum E { A, B(i64) }` | `union E(Copyable): case a(); case b(Int)` (1.3.0) | Mojo `enum` = fieldless cases only. Layout is unstable, so never pass either over FFI |
| `match` | `match` / `case .b(x):` (1.2.0+) | |
| `Option<T>` | `Optional[T]`; `guard case .some(x) = o else: ...`, `o.or_else(d)` | |
| `Result<T, E>` + `?` | `def f() raises E -> T`. Errors propagate automatically, with no `?` | **one error type per `try`**: a `raise Error(...)` inside a `try` whose other calls raise `E` changes the caught type, and `e.field` fails to compile (*probe*) |
| `panic!` | `abort("msg")` (`std.os`) | |
| `trait` + `impl Tr for S` | `struct S(Tr):` with the methods inside the struct | conformance is declared on the struct |
| `dyn Trait` | no equivalent documented. Use `union`/`Variant` or generics | |
| `Vec<T>`, `[T; N]`, `&[T]` | `List[T]`, `Array[T, N]`, `Span[T, _]` | |
| `HashMap<K, V>` | `Dict[K, V]` (`d[k]` raises) | |
| `String` / `&str` | `String` / `StringSpan` | byte-indexed: `s[byte=i]` |
| `Box<T>` / `Arc<T>` | `OwnedPointer[T]` / `ArcPointer[T]` (`std.memory`) | `ArcPointer` copies implicitly (*probe*). No `Rc`/`RefCell` |
| iterator chains | comprehensions `[f(x) for x in xs if p(x)]` + loops; custom iterators implement `__next__ raises StopIteration` | no lazy adapter library like `Iterator::map` |
| `const N: usize` generics | `N: Int` parameter | |
| `macro_rules!` | `comptime` metaprogramming. No macros | |
| `unsafe { }` | `unsafe_`-prefixed APIs | |
| `rayon::par_iter` | `parallelize` (`max.algorithm`) | |
| `std::simd` | `SIMD[dtype, w]` | |
| `cargo test` | `TestSuite.discover_tests[__functions_in_module()]().run()` under `mojo run` | |
| integer overflow panics (debug) | wraps silently | add explicit checks where Rust relied on the panic |

Keep the Rust crate as the reference and call it from Mojo through the C ABI
during the port (`mojo-rust-interop`). That makes differential tests a
function call away.

## Sources

- https://mojolang.org/docs/manual/python-to-mojo/ (repo `Mojo/docs/site/manual/python-to-mojo.mdx` @ d2c19f4acb126a0de9b2f555aad60716e4d422e7)
- `Mojo/docs/site/releases/v1.2.0.md` (`match`), `v1.3.0.md` (`enum`, `union`, `guard`, desugaring "remains unstable"), `v1.0.0b1.md` (GPU index types) @ d2c19f4
- `max/mojo/max/algorithm/backend/cpu/parallelize.mojo`, `Mojo/stdlib/std/algorithm/functional.mojo` @ d2c19f4
- `upstream/modular-skills/mojo-gpu-fundamentals/SKILL.md` (CUDA core mapping)
- Compiler probes on Mojo 1.4.0.dev2026121718, x86-64 Linux (integer division and overflow, `Dict` raising, `OwnedPointer`/`ArcPointer`, the typed-`raises` catch)
