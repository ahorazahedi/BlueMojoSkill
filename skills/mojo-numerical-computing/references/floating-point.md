# Floating-point semantics in Mojo

Everything marked "verified" was run on Mojo 1.4.0.dev2026121718, x86-64
(i5-13400). Values were passed through `std.benchmark.black_box` so they are
runtime results, not compile-time folding.

## DTypes

Floating `DType`s (`Mojo/stdlib/std/builtin/dtype.mojo`): `float64`,
`float32`, `float16`, `bfloat16`, `float8_e4m3fn`, `float8_e4m3fnuz`,
`float8_e5m2`, `float8_e5m2fnuz`, `float8_e3m4`, `float8_e8m0fnu`,
`float6_e2m3fn`, `float6_e3m2fn`, `float4_e2m1fn`. Scalar aliases:
`Float64`, `Float32`, `Float16`, `BFloat16` (+ `Scalar[DType.float8_e4m3fn]`).
Integers go up to `int256`/`uint256`. `dt.is_floating_point()`,
`dt.is_float8()`, `dt.is_integral()` are compile-time predicates.

| Behaviour (verified) | Result |
|---|---|
| `Float32(0.1).cast[DType.bfloat16]()` | `0.100097656` (round to nearest) |
| `(1 + 2^-9)` f32 → bf16 | `1.0` (tie → even) |
| f32 `1e6` → `float16`; f64 `1e39` → `bfloat16` | `inf` (overflow to inf) |
| f32 `1000` → `float8_e4m3fn`; `1e6` → `float8_e5m2` | **`448`, `57344`** — float8 casts **saturate** to max finite |
| `BFloat16(256) + 1`, `Float16(2048) + 1` | `256`, `2048` (8 / 11 significand bits) |
| NaN or inf `.cast[DType.int32]()` | `-2147483648` (x86 `cvttss2si` sentinel; LLVM treats out-of-range float→int as poison — never rely on it) |
| `Float32(-1.5).cast[DType.uint8]()` | `255` (out-of-range: undefined, same caveat) |

`get_accum_type[dt]()` (`std.utils.numerics`) gives the recommended
accumulator: `float32` for `bfloat16`, `float16` (with the default
`preferred_accum_type=.float32`) and all float8 types; otherwise the input
type.

Half/float8 math functions are computed by upcasting to `float32` and
rounding back (`std/math/math.mojo`, e.g. `exp`, `sin`, `log`).

## Literals are exact at compile time

`FloatLiteral` arithmetic is done at arbitrary precision, then rounded once:
`print(0.1 + 0.2)` prints `0.3`, but `Float64(0.1) + Float64(0.2)` prints
`0.30000000000000004` (verified). Results that differ from Python/NumPy by an
ulp can come from constant expressions folded exactly. A bare float literal
in a `var` defaults to `Float64`.

## NaN, Inf, signed zero

Utilities (`from std.math import ...`, re-exported from `std.utils.numerics`):
`isnan`, `isinf`, `isfinite`, `nan[dt]()`, `inf[dt]()`, `nextafter`;
`neg_inf`, `max_finite`, `min_finite`, `max_or_inf`, `min_or_neg_inf`,
`FPUtils[dt]` (bit-level: `mantissa_width`, `exponent_bias`,
`bitcast_to_uint`, `get_exponent`, `pack`, ...) live in `std.utils.numerics`.
All work elementwise on `SIMD` and return `SIMD[DType.bool, w]` masks.

| Gotcha (verified) | Result | Do instead |
|---|---|---|
| `nan == nan` | `False` (IEEE) | `isnan(x)` |
| `min(nan, 1.0)`, `max(nan, 1.0)`, `min(1.0, nan)` | `1.0` — NaN is **dropped** (`fmin`/`fmax` semantics) | check `isnan` first if NaN must propagate (NumPy `np.max` propagates) |
| `v.reduce_max()` / `reduce_min()` with a NaN lane | NaN ignored | `isnan(v).reduce_or()` before reducing |
| `nan.clamp(0, 1)` | `1.0` | guard with `isnan` |
| `std.math.exp(nan)`, `exp2(nan)` | **`inf`** | see math-library.md |
| `std.math.tanh(nan)` | **`1.0`** | see math-library.md |
| `-0.0 == 0.0` | `True` | `FPUtils[dt].get_sign` to tell them apart |

## Subnormals and FTZ/DAZ

Serial code keeps IEEE subnormals. **Inside `max.algorithm.parallelize` /
`sync_parallelize` tasks the runtime enables flush-to-zero and
denormals-are-zero** (`FlushDenormals` context in
`max/mojo/max/algorithm/backend/cpu/parallelize.mojo`). Verified:
`1e-310 * 0.5` → `5e-311` serially, `0.0` in a parallel task. Use
`with FlushDenormals():` (`std.utils.numerics`) to get the same behaviour
serially (and the speed: subnormal operands cost microcode assists on x86).
Algorithms that need gradual underflow must scale their data or run
serially. `std.math.exp` also returns 0 for many inputs whose true result is
subnormal (math-library.md).

## Contraction (FMA) is on by default

`mojo build`/`mojo run` default to `--fp-mode contract=fast`: `a*b + c` may be
fused into one FMA (one rounding) even across statements, so results can
differ from NumPy/C in the last bit. `--fp-mode contract=off` gives
separately rounded multiply and add; explicit `x.fma(y, z)` /
`std.math.fma` is always fused. There is no reassociation/fast-math mode, so
summation order is exactly what you write — compensated sums (Kahan,
Neumaier) are **not** optimized away (verified in
`examples/stable_reductions.mojo`).

Integer notes: `Int` arithmetic wraps on overflow (`Int.MAX + 1` →
`Int.MIN`, verified); `//` and `%` floor like Python (`-7 // 2 == -4`,
`-7 % 3 == 2`).

## Sources

- `Mojo/stdlib/std/builtin/dtype.mojo`, `std/utils/numerics.mojo`,
  `std/math/__init__.mojo`, `std/math/math.mojo`,
  `max/mojo/max/algorithm/backend/cpu/parallelize.mojo` at
  modular/modular@d2c19f4acb126a0de9b2f555aad60716e4d422e7
- `Mojo/docs/site/releases/v1.0.0.md` (`--fp-mode`)
- IEEE 754-2019: https://standards.ieee.org/ieee/754/6210/
- OCP 8-bit floating point (E4M3/E5M2, saturation): https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-0-2023-12-01-pdf-1
- LLVM `fptosi` poison semantics: https://llvm.org/docs/LangRef.html#fptosi-to-instruction
- LLVM `minnum`/`maxnum`: https://llvm.org/docs/LangRef.html#llvm-minnum-intrinsic
- Intel, denormals/FTZ/DAZ: https://www.intel.com/content/www/us/en/docs/cpp-compiler/developer-guide-reference/2021-8/set-the-ftz-and-daz-flags.html
