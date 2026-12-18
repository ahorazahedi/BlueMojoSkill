# `std.math` and `std.complex`: coverage, accuracy, edge cases

## What exists (`std.math`, pinned source)

All are elementwise on `SIMD[dt, w]` (scalars are width-1 SIMD) and require
a floating dtype unless noted.

| Group | Functions |
|---|---|
| exp/log | `exp`, `exp2`, `expm1`, `log`, `log2`, `log10`, `log1p`, `logb`, `pow`, `ldexp`, `frexp`, `scalb` |
| roots | `sqrt`, `rsqrt`, `cbrt`, `hypot`, `recip` |
| trig | `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2` |
| hyperbolic | `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh` |
| special | `erf`, `erfc`, `gamma`, `lgamma`, `j0`, `j1`, `y0`, `y1` |
| rounding/misc | `floor`, `ceil`, `trunc`, `round`, `modf`, `remainder`, `copysign`, `fma`, `clamp`, `min`, `max`, `abs`, `ulp`, `isclose`, `iota` |
| FP classification | `isnan`, `isinf`, `isfinite`, `nan`, `inf`, `nextafter` |
| integer | `gcd`, `lcm`, `factorial`, `comb`, `perm`, `ceildiv`, `divmod`, `align_up`, `align_down`, `mulhi`, `mulwide` |
| constants | `pi`, `e`, `tau` |
| fast | `std.math.fast.exp_approx_f32[width](x)` only |
| polynomial | `std.math.polynomial.polynomial_evaluate` (Horner) |

There is no `softmax`, `logsumexp`, `sum`/`mean` over arrays, `sigmoid`, or
`erfinv` in `std.math` (sigmoid lives in the MAX kernel library `nn.activations`;
array reductions in `max.algorithm`: `sum`, `mean`, `variance`,
`map_reduce`, `cumsum`).

## How they are implemented (CPU)

| Function | Implementation |
|---|---|
| `sqrt` | `llvm.sqrt` → hardware `vsqrtps/pd`, correctly rounded |
| `sin`, `cos` (f32/f64) | `llvm.sin`/`llvm.cos` → libm call per lane (glibc here) |
| `exp`, `log`, `tanh`, `erf`, `log1p`, `expm1`, `cbrt`, `gamma`, ... | pure-Mojo polynomial / range-reduction code, vectorizes |
| any function on `float16`/`bfloat16`/float8 | computed in `float32`, rounded back |
| GPU / plugin targets | may use different code paths (`CurrentPlugin.unary_math_fn` hooks, `exp2`-based `exp` on GPU) — CPU and GPU results can differ by ulps |

## Measured accuracy vs NumPy (`examples/math_accuracy_vs_numpy.mojo`)

Max error on a 4001-point uniform grid, reference = NumPy float64 (for f32:
NumPy float64 at the rounded f32 input, error in f32 ulps). i5-13400,
Mojo 1.4.0.dev2026121718, NumPy 2.5.5. These are observed maxima on a grid,
not guaranteed bounds.

| Function, range | f64 max ulp | f32 max ulp |
|---|---|---|
| `exp` [-80, 80] | 1.0 | **4.1** |
| `log` [1e-3, 1e4] | 1.0 | 0.58 |
| `sin` [-1e4, 1e4] | 0.0 (same libm as NumPy) | 0.53 |
| `tanh` [-20, 20] | 3.0 | 3.6 |
| `erf` [-5, 5] (vs Python `math.erf`) | 1.0 | — |

`exp_approx_f32` measured ~1.05e-2 max **relative** error on [-80, 80] — an
approximation for softmax-like uses, not a general `exp`.

## Edge-case bugs to guard against (verified)

| Input | `std.math` result | IEEE / NumPy |
|---|---|---|
| `exp(NaN)`, `exp2(NaN)` (f16/bf16/f32/f64, scalar and SIMD) | **`+inf`** | NaN |
| `tanh(NaN)` | **`1.0`** | NaN |
| `exp(x)` f32 for x in (≈88.38, 88.72] | **`inf`** | finite (up to 3.4e38) |
| `exp(x)` f64 for x in (≈709.44, 709.78] | **`inf`** | finite |
| `exp(-88.0)` f32; `exp(-720.0)` f64 (deep-subnormal results) | **`0.0`** | `6.05e-39`; `2.03e-313` (`exp(-87.5)` f32 still returned a subnormal) |
| `exp(±inf)`, `log(0)`, `log(-1)`, `sqrt(NaN)`, `sin(NaN)`, `expm1(NaN)`, `log(NaN)` | `inf/0`, `-inf`, `nan`, `nan`, `nan`, `nan`, `nan` | same (correct) |

Root cause of the NaN cases: the implementations clamp the argument
(`x.clamp(lo, hi)`), and `min`/`max`/`clamp` drop NaN. Practical rule: if
NaN can reach `exp`/`exp2`/`tanh` (softmax over masked logits, user data),
test `isnan` first and propagate it yourself (pattern in
`examples/stable_reductions.mojo`). Stable formulations (subtract the max
before `exp`) also keep you away from the early-overflow band.

## `std.complex`

`ComplexSIMD[dt, w]` with aliases `ComplexFloat32`, `ComplexFloat64`,
`ComplexScalar`. Fields `.re`, `.im` (each `SIMD[dt, w]`, so it's SoA:
`w` complex numbers per value). Operations: `+ - * /`, unary `-`, `==`,
`conj()`, `norm()`/`abs(z)`, `squared_norm()`, `fma(b, c)`,
`squared_add(c)`, `exp(z)` (`std.math.exp` overload). No complex `log`,
`sqrt`, `pow`, `sin`, `arg`/`phase`.

Numerical caveats (verified):

- `norm()` is `sqrt(re*re + im*im)` — overflows: `|1e200 + 1e200i|` → `inf`
  (true 1.41e200). Use `std.math.hypot(z.re, z.im)` (verified correct:
  `1.414213562373095e+200`).
- `/` uses the textbook formula `(a·c + b·d)/(c²+d²)` — overflows/underflows
  for large or tiny denominators: `(1+1i)/(1e300+1e300i)` → `0.0` (true
  1e-300). Scale first or implement Smith's algorithm when magnitudes vary.
- `*` uses FMA for one of the two products in each component.

## Sources

- `Mojo/stdlib/std/math/__init__.mojo`, `std/math/math.mojo` (`exp`, `_exp_impl`, `sin`, `_call_libm`, `ulp`, `isclose`),
  `std/math/fast.mojo`, `std/math/polynomial.mojo`, `std/complex/complex.mojo`,
  `max/mojo/max/algorithm/__init__.mojo` at modular/modular@d2c19f4acb126a0de9b2f555aad60716e4d422e7
- `Mojo/docs/site/releases/v1.3.0.md` (recent exp/tanh/cosh accuracy fixes)
- NumPy ufunc docs: https://numpy.org/doc/stable/reference/ufuncs.html
- J.-M. Muller, "On the definition of ulp(x)": https://hal.inria.fr/inria-00070503
- Smith's complex division, R. L. Smith, CACM 1962: https://dl.acm.org/doi/10.1145/368637.368661
- LLVM `llvm.sin`/`llvm.sqrt` intrinsics: https://llvm.org/docs/LangRef.html#llvm-sin-intrinsic
