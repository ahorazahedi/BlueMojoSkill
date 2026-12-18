# SIMD, `vectorize`, and instruction-level parallelism

Verified on Mojo 1.4.0.dev2026121718, Intel i5-13400 (AVX2, no AVX-512).
Syntax (closures, `comptime for`, pointer methods) is owned by `mojo-syntax`.

## Target queries (all `native`, compile-time)

| Query | Module | Value on i5-13400 |
|---|---|---|
| `simd_width_of[DType.float32]()` | `std.sys` | 8 (`float64` 4, `bfloat16` 16) |
| `simd_bit_width()` / `simd_byte_width()` | `std.sys` | 256 / 32 |
| `CompilationTarget.has_avx2()` / `.has_avx512f()` / `.has_fma()` / `.has_vnni()` / `.has_avx()` / `.has_sse4()` / `.has_intel_amx()` | `std.sys` (static methods) | True / False / True / True |
| `CompilationTarget.has_neon()` / `.has_neon_int8_dotprod()` / `.has_neon_int8_matmul()` / `.is_apple_silicon()` / `.is_neoverse_n1()` | `std.sys` | False |
| `CompilationTarget.is_x86()` / `.is_arm()` / `.is_riscv()` / `.has_riscv_extension["v"]()` | `std.sys` | |

- There is **no** free function `has_avx512f()`; the feature queries are
  static methods on `CompilationTarget` (`std/sys/info.mojo`).
- They describe the **compile target**, not the machine that runs the binary.
  The default target is the host CPU (`mojo build --print-effective-target`
  shows `--target-cpu raptorlake` here), so a binary built on an AVX-512 box
  can SIGILL on an AVX2 box. Build with `--target-cpu x86-64-v3` for portable
  AVX2 binaries.
- Use them in `comptime if` to pick a kernel shape. Example from the MAX CPU
  matmul (`max/kernels/src/linalg/utils.mojo`): AVX-512 → 6×4 or 8×3 micro
  kernel, AVX2 → 4×3 (12 accumulators + 3 B vectors + 1 broadcast = 16 ymm
  registers).
- `simd_width_of` returns **one register's** worth of lanes. For
  throughput-bound loops use `2*W` or `4*W` per iteration, or several
  accumulators (below); the compiler splits wide SIMD types into registers.

## `vectorize` (`std.algorithm`, `native`)

Three overloads (`std/algorithm/backend/vectorize.mojo`):

| Overload | Tail handling |
|---|---|
| `vectorize[W](size, closure)`, closure `def[width: Int](i: Int)` | main loop at `W`, remainder at `width=1` one element at a time |
| `vectorize[W, size=N](closure)` (comptime size) | remainder in one call if it is a power of two, else unrolled scalar calls |
| `vectorize[W](size, closure)`, closure `def[width: Int](i: Int, evl: Int)` | single predicated tail call with `width=W`, `evl` = active lanes; **you** must mask (`masked_load`/`masked_store` from `std.sys.intrinsics`) |

Option: `unroll_factor=k` repeats the main body `k` times. It does **not**
create independent accumulators for you — reduction state captured `{mut}`
is still one dependency chain.

Pitfalls:

- The closure is generic over `width`; a captured `SIMD[dt, W]` accumulator
  cannot be `+=`'d with `SIMD[dt, width]`. For reductions write an explicit
  loop with `comptime for` over several accumulators (see
  `examples/simd_dot_saxpy.mojo`), or reduce each chunk with
  `.reduce_add()` into a scalar (slow: a horizontal add every iteration).
- `vectorize` needs a contiguous unit-stride inner loop. Strided access needs
  `strided_load`/`gather` (`std.sys.intrinsics`), which are much slower than
  contiguous loads — fix the layout instead (see memory-and-cache.md).

## Loads/stores

`ptr.unsafe_load[width=W](offset)` / `ptr.unsafe_store(offset, vec)` on a
`Pointer[Scalar[dt], ...]` (from `List.unsafe_ptr()`). Parameters:
`alignment` (default = scalar alignment), `volatile`, `invariant` (loads),
`non_temporal` (streaming loads/stores). Passing a stronger `alignment` is a
promise; mis-aligned data then faults or is UB. On modern x86 unaligned
vector loads that don't split a cache line cost the same as aligned ones, so
alignment mostly matters for avoiding cache-line splits and for AVX-512.
Old spellings `ptr.load`/`ptr.store`/`p + i` are deprecated (mojo-syntax).

## Multiple accumulators (latency hiding)

A single FMA accumulator serializes on FMA latency (4 cycles on Golden
Cove/Raptor Cove, 2 FMA ports). To saturate throughput you need roughly
latency × ports = 8 independent vector accumulators; 4 already gets most of
it when loads are also a bottleneck.

Measured (`examples/simd_dot_saxpy.mojo`, n = 65 536 f32, L2-resident,
`pixi run mojo run ...`, i5-13400, single thread, mean of `std.benchmark.run`):

| Kernel | Time | GFLOP/s |
|---|---|---|
| SAXPY (`vectorize`, W=8) | 4.45 µs | 29.5 |
| dot, 1 accumulator | 7.98 µs | 16.4 |
| dot, 4 accumulators | 3.07 µs | 42.7 (2.6×) |

The compiler will **not** split a floating-point reduction chain for you:
Mojo does not enable reassociation, so `s += x[i]*y[i]` in a scalar loop
stays scalar and in order. This is the main difference from
`gcc -O3 -ffast-math` / `clang -Ofast` (which reassociate and vectorize
reductions) and the same as C/Rust without fast-math. It also means summation
order is deterministic — see the mojo-numerical-computing skill.

## FMA and contraction

- `a.fma(b, c)` (method on SIMD) and `std.math.fma` always emit a fused op.
- Plain `a*b + c` is **contracted to FMA by default**: `--fp-mode
  contract=fast` is the default for `mojo build`/`run` (Clang
  `-ffp-contract=fast` semantics, across statements). `--fp-mode contract=off`
  disables it; explicit `.fma()` calls stay fused. Verified with
  `scripts/asm_summary.sh`: SAXPY written as `x*a + y` compiles to
  `vfmadd213ps` by default and to `vmulps`+`vaddps` with `contract=off`.
- Consequence: results can differ from NumPy/C built without contraction in
  the last bit; algorithms that rely on exact products (Dekker TwoProduct
  splitting) must be compiled with `contract=off` or use `fma` explicitly.

## Branchless code

`mask = v.gt(t)` → `mask.select(a, b)` (per lane); `min`/`max`/`clamp`
are free functions/methods (mojo-syntax). `std.sys.intrinsics.likely`,
`unlikely`, `assume`, `expect` give the optimizer hints. A data-dependent
`if` inside a vectorized body forces scalar code or masked execution —
compute both sides and `select`.

## Unrolling

`comptime for` fully unrolls at compile time (warns above 1024 iterations,
`--loop-unrolling-warn-threshold`). Use it for register tiles and accumulator
banks whose size is a compile-time constant; use runtime loops for anything
data-sized. `vectorize[..., unroll_factor=k]` unrolls the main loop only.

## Sources

- `Mojo/stdlib/std/sys/info.mojo`, `std/sys/intrinsics.mojo`,
  `std/algorithm/backend/vectorize.mojo`, `std/memory/pointer.mojo` at
  modular/modular@d2c19f4acb126a0de9b2f555aad60716e4d422e7
- `max/kernels/src/linalg/utils.mojo` (micro-kernel shapes) at the same commit
- `Mojo/docs/site/releases/v1.0.0.md` (`--fp-mode` flag)
- `mojo build --help` (Mojo 1.4.0.dev2026121718)
- Intel 64 and IA-32 Architectures Optimization Reference Manual:
  https://www.intel.com/content/www/us/en/developer/articles/technical/intel64-and-ia32-architectures-optimization.html
- uops.info instruction latency/throughput tables: https://uops.info/table.html
- Agner Fog, instruction tables: https://www.agner.org/optimize/instruction_tables.pdf
- Clang `-ffp-contract`: https://clang.llvm.org/docs/UsersManual.html#cmdoption-ffp-contract
