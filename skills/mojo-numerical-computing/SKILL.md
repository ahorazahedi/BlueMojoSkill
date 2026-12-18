---
name: mojo-numerical-computing
description: Write accurate numerical code in Mojo. Covers floating-point dtypes (float64/32/16, bfloat16, float8 e4m3/e5m2, saturation), NaN/Inf handling and std.math edge-case bugs (exp(NaN)=inf, tanh(NaN)=1, early exp overflow), isnan/isclose/ulp/nextafter/FPUtils, FMA contraction (--fp-mode), FTZ/denormals in parallelize, std.math coverage and measured ULP accuracy, std.complex limits, std.random Philox seeding and parallel streams, Kahan/Neumaier/pairwise summation, mixed-precision accumulation, Welford variance, stable logsumexp/softmax, deterministic parallel reductions, RK4/Newton patterns, matrices without a Tensor type, assert_almost_equal tolerances, and validating against NumPy. Use when results differ from NumPy/SciPy, when porting numerical Python/C to Mojo, or when writing reductions, statistics, solvers, or tests with tolerances. Not for language-level porting (use mojo-code-migration).
license: Apache-2.0
compatibility: Mojo 1.4.0.dev2026121718 nightly; `max` package for parallelize; NumPy (external) only for the validation example. Verified on x86-64 Linux (Intel i5-13400). GPU math paths differ and are not covered.
metadata:
  version: "0.1.0"
  mojo-version: "1.4.0.dev2026121718"
  verified-on: "Intel Core i5-13400 (AVX2), Ubuntu Linux 6.8, NumPy 2.5.5"
---

Correction layer for numerical work in Mojo: where Mojo's floating-point
behaviour, math library, RNG and testing tools differ from what NumPy/C users
expect, and the stable algorithms that compensate. Pair with `mojo-syntax`
for syntax; performance tuning is in `../mojo-cpu-optimization/SKILL.md`.

## When to use / when not to

Use for: reductions, statistics, softmax/logsumexp, solvers, dtype choice,
NaN handling, reproducibility, tolerance tests, cross-checking with NumPy.

Not for: SIMD/threads/cache speed work (`../mojo-cpu-optimization/SKILL.md`),
timing methodology (`../mojo-kernel-benchmarking/SKILL.md`), Python interop
syntax (`mojo-python-interop`), GPU numerics (`mojo-gpu-optimization` [reductions-atomics-numerics §4](../mojo-gpu-optimization/references/reductions-atomics-numerics.md)).

## Decision guide

| Symptom / goal | Technique | Status | Reference |
|---|---|---|---|
| NaN input turns into `inf` or `1.0` | `exp`/`exp2`/`tanh`/`min`/`max`/`clamp`/`reduce_max` drop NaN; test `isnan` first | native | [math-library](references/math-library.md), [floating-point](references/floating-point.md) |
| `exp` returns `inf` for f32 x≈88.5 | early overflow band; subtract max (stable form) | native | [math-library](references/math-library.md) |
| Last-bit mismatch vs NumPy/C | FMA contraction default; `--fp-mode contract=off`; exact literal folding | native | [floating-point](references/floating-point.md) |
| Long sum loses digits vs `np.sum` | pairwise / Neumaier / f64 accumulator | native | [stable-algorithms](references/stable-algorithms.md) |
| bf16/f16/f8 data | accumulate in `get_accum_type[dt]()` (f32) | native | [stable-algorithms](references/stable-algorithms.md) |
| Variance negative / wrong | Welford, Chan merge for chunks | native | [stable-algorithms](references/stable-algorithms.md) |
| Parallel sum changes run to run | fixed-size chunks + ordered combine | native (`max.algorithm`) | [stable-algorithms](references/stable-algorithms.md) |
| Parallel ≠ serial for tiny values | workers run FTZ/DAZ (`FlushDenormals`) | native | [floating-point](references/floating-point.md) |
| Need `|z|` or `z1/z2` for big/small complex | `hypot(re, im)`; scale or Smith division | native | [math-library](references/math-library.md) |
| Reproducible random numbers / per-thread streams | `seed(k)`; `Random(seed=, subsequence=id)` | native | [rng-and-testing](references/rng-and-testing.md) |
| Tolerance tests | `assert_almost_equal(..., atol=, rtol=)` (symmetric rule) | native | [rng-and-testing](references/rng-and-testing.md) |
| Check accuracy against NumPy | `Python.import_module("numpy")`, compare in ulps | external | [rng-and-testing](references/rng-and-testing.md) |
| Matrices without `Tensor` | `List[T]` row-major + `unsafe_ptr()`; `TileTensor` (MAX `layout`) works on host memory | native | below |

## Core patterns

```mojo
from std.math import exp, log, isnan, inf, nan, ulp, isclose
from std.utils.numerics import get_accum_type, FlushDenormals

def logsumexp(x: List[Float32]) -> Float32:
    var m = -inf[DType.float32]()
    for v in x:
        if isnan(v):            # exp(NaN) == inf and max() drops NaN in Mojo
            return nan[DType.float32]()
        m = max(m, v)
    if m == -inf[DType.float32]():
        return m
    var s = Float32(0)
    for v in x:
        s += exp(v - m)
    return m + log(s)

# Neumaier compensated sum (not optimized away: Mojo never reassociates FP)
#   t = s + v; c += (s - t) + v if abs(s) >= abs(v) else (v - t) + s; s = t
# Mixed precision: comptime acc = get_accum_type[DType.bfloat16]()  -> float32
```

Matrices: there is no stdlib `Tensor`. Use a `List[Float64]` of `m*n` in
row-major order with `i*n + j` indexing (bounds-checked) or
`unsafe_ptr()` for SIMD loads in hot loops; or wrap the buffer as
`TileTensor(buf.unsafe_ptr(), row_major[M, N]())` from the MAX `layout`
package for `t[i, j]` indexing (compiled here on CPU; TileTensor API is owned
by `mojo-gpu-fundamentals`). Keep the `List` alive (`_ = buf^`) past the
last tensor use.

Compiled, self-checking examples:
`examples/stable_reductions.mojo` (Neumaier/pairwise/naive, Welford + merge,
logsumexp incl. NaN, deterministic parallel sum),
`examples/math_accuracy_vs_numpy.mojo` (max-ulp error of `exp`, `log`,
`sin`, `tanh`, `erf` vs NumPy; exp range edges).

## Pitfalls

| WRONG | CORRECT |
|---|---|
| `softmax` via `exp(x - max(x))` assuming NaN propagates | Check `isnan` explicitly; `max` drops NaN and `exp(NaN)` is `inf` |
| `for v in x: s += v` as a port of `np.sum` | NumPy sums pairwise; use pairwise/Neumaier or an f64 accumulator |
| Accumulating `bfloat16` in `bfloat16` | Accumulate in `float32` (`get_accum_type`) and cast once |
| `E[x²] − E[x]²` | Welford or two-pass |
| `a.cast[DType.float8_e4m3fn]()` expecting `inf` on overflow | float8 casts saturate (1000 → 448); f16/bf16 go to `inf` |
| `Float(NaN).cast[DType.int32]()` as a sentinel | Out-of-range float→int is poison/UB; test `isnan`/range first |
| `ComplexFloat64.norm()` on large values | `hypot(z.re, z.im)` |
| Expecting fresh randomness each run | Global RNG starts from a fixed seed; call `seed()` |
| `random_float64()` inside `parallelize` | Global state is not thread-safe; `Random(seed=, subsequence=task)` per task |
| `assert_almost_equal` = NumPy `allclose` | Mojo is symmetric `max(atol, rtol·max(|a|,|b|))`; use `isclose[symmetrical=False]` for NumPy's rule |
| `print(0.1 + 0.2)` to check rounding | Literals fold exactly (prints `0.3`); use typed `Float64` values |
| `exp_approx_f32` as a drop-in `exp` | Far less accurate than `exp` ([math-library](references/math-library.md)); only for tolerant uses |

## Verification workflow

1. **Reference**: compute the same quantity in float64 with a stable
   algorithm (or NumPy/`math` via Python interop) and compare in ulps or
   relative error; raise on violation.
2. **Stress inputs**: NaN, ±inf, ±0, subnormals, values near overflow,
   large offsets (variance), long sequences, odd lengths.
3. **Determinism**: run parallel reductions repeatedly and compare bitwise;
   compare serial vs parallel (FTZ!).
4. **Speed only after accuracy**: `../mojo-cpu-optimization/SKILL.md`,
   `../mojo-kernel-benchmarking/SKILL.md`.

## References

- [floating-point.md](references/floating-point.md) — dtypes, casts and saturation, NaN/Inf/±0 behaviour of min/max/clamp, FTZ in parallel tasks, FMA contraction, literal folding.
- [math-library.md](references/math-library.md) — `std.math` inventory, implementation per function, measured ULP errors, exp/tanh NaN and range bugs, `std.complex`.
- [stable-algorithms.md](references/stable-algorithms.md) — summation methods, mixed precision, Welford/Chan, logsumexp/softmax, deterministic parallel reductions, RK4/Newton notes.
- [rng-and-testing.md](references/rng-and-testing.md) — Philox RNG, seeding, parallel streams, `assert_almost_equal`/`isclose`, NumPy validation.

## Related skills

- `mojo-syntax` (upstream, `../../upstream/modular-skills/mojo-syntax/SKILL.md`) — always pair.
- `mojo-python-interop` (upstream) — calling NumPy for reference values.
- `../mojo-cpu-optimization/SKILL.md` — vectorizing and parallelizing these algorithms.
- `../mojo-kernel-benchmarking/SKILL.md` — timing them.
