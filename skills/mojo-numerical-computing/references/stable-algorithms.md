# Numerically stable algorithms in Mojo

Compiled implementations of everything below (except the ODE/Newton notes)
are in `examples/stable_reductions.mojo`.

## Why it matters more in Mojo than in NumPy

- NumPy's `np.sum` uses **pairwise** summation internally; a plain Mojo loop
  is strictly sequential (Mojo never reassociates FP), so its error grows
  O(n·ε) — porting `np.sum(x)` to `for v in x: s += v` silently loses
  accuracy. Measured on 1e6 float32 values in [0.1, 1.1): naive relative error
  7.2e-7, pairwise 1.3e-8, Neumaier 1.3e-8 (the last two are the final f32
  rounding).
- Because nothing is reassociated, compensated algorithms work as written
  (verified: `neumaier([1e8, 1, -1e8]) == 1`, naive gives 0). You do **not**
  need `volatile` or special flags, but keep `--fp-mode contract=off` in mind
  for algorithms built on exact products (FMA contraction is on by default).

## Summation

| Method | Error bound (roughly) | Cost | Use |
|---|---|---|---|
| naive loop | n·ε·Σ\|x\| | 1 add | short sums, or accumulate in f64 |
| multi-accumulator SIMD (cpu skill) | ~(n/k)·ε | fast | performance default; error better than naive |
| pairwise (block base case ~128) | log₂(n)·ε | ≈ naive | matches NumPy behaviour |
| Kahan | 2ε + O(nε²) | 4 flops | when \|running sum\| ≥ \|terms\| |
| Neumaier (Kahan–Babuška) | same, also handles large terms | 4 flops + branch/select | default compensated sum |
| wider accumulator (f32 data, f64 sum) | ε₆₄-level | cheap on CPU | simplest fix for f32/bf16 data |

Neumaier body: `t = s + v; c += (s - t) + v if |s| >= |v| else (v - t) + s; s = t`;
return `s + c`. SIMD version: keep `s` and `c` as `SIMD[dt, W]` vectors,
compute both branches and `select` on `abs(s).ge(abs(v))`, combine lanes at
the end with a compensated horizontal sum.

## Mixed precision

- Store in bf16/f16/f8, accumulate in `get_accum_type[dt]()` (`float32` for
  all half and 8-bit types; `std.utils.numerics`). Cast per SIMD vector:
  `x.unsafe_load[width=W](i).cast[DType.float32]()`.
- bf16 has 8 significand bits: `BFloat16(256) + 1 == 256`; an f16
  accumulator stalls at 2048 for unit increments. Never accumulate dot
  products in bf16.
- Round to the storage type once, at the end.

## Variance: Welford + Chan merge

The one-pass `E[x²] − E[x]²` formula cancels catastrophically: values
`1e9 + {0, .25, .5, .75}` give **−5632** in float64 (true 0.078125).
Welford's update (`d = x − mean; mean += d/n; m2 += d·(x − mean)`) gives
0.0781250003. For parallel or chunked data, compute per-chunk
`(n, mean, m2)` and merge with Chan et al.:
`d = mean_b − mean_a; mean = mean_a + d·n_b/n; m2 = m2_a + m2_b + d²·n_a·n_b/n`.
Two-pass (mean first, then Σ(x−mean)²) is also stable when data fits in
memory.

## logsumexp / softmax

```text
m = max(x); if m == -inf: return -inf
lse = m + log(Σ exp(x_i - m))          softmax_i = exp(x_i - m) / Σ exp(x_j - m)
```

Mojo specifics:

- `max()` and `reduce_max()` **ignore NaN**, and `std.math.exp(NaN)`
  returns `+inf` (math-library.md). A NaN logit therefore produces a
  plausible-looking finite or inf result instead of NaN. Check
  `isnan` explicitly (one `isnan(v).reduce_or()` per SIMD vector).
- Subtracting the max also keeps arguments ≤ 0, away from `std.math.exp`'s
  early-overflow band (f32 x > ≈88.38).
- Naive `log(Σ exp(x))` on `[1000, 1000, 999]` gives `inf`; the stable form
  gives 1000.862 (verified).
- For softmax in low precision, compute in f32 and cast the probabilities.

## Deterministic parallel reductions

Floating-point addition is not associative, so results depend on how work is
split. To get bit-identical results regardless of thread count and
scheduling:

1. Fix the decomposition by **data size** (constant chunk size), not by
   `parallelism_level()`.
2. Each task writes its partial to `partials[chunk_id]` (no atomics, no
   shared accumulator).
3. Combine partials serially in index order (or with a fixed pairwise tree).

`examples/stable_reductions.mojo` repeats a 1e6-element parallel f64 sum 6×
and checks bitwise equality. Also remember `parallelize` tasks run with
FTZ/DAZ (floating-point.md), so a serial and a parallel version differ when
subnormals occur.

## ODE integration and root finding (patterns)

No ODE/optimization library exists in the stdlib. Write the integrator
generically over `SIMD[dt, w]` so `w` independent systems (or state
components) integrate in one vector:

- **RK4**: `k1 = f(t, y); k2 = f(t+h/2, y+h/2·k1); k3 = f(t+h/2, y+h/2·k2);
  k4 = f(t+h, y+h·k3); y += h/6·(k1 + 2k2 + 2k3 + k4)`. Validate by the
  convergence order: halving `h` should cut the global error ~16×.
- **Newton**: stop on `abs(dx) <= atol + rtol*abs(x)` *and* an iteration
  cap; guard `f'(x) == 0`; use `isfinite` to bail out on divergence.
  For vectors of roots, iterate until `mask.reduce_and()` of the convergence
  mask.
- Pass the right-hand side as a closure parameter (`Some[def(...) -> ...]`,
  mojo-syntax). Accumulate time as `t = t0 + i*h`, not `t += h`, to avoid
  drift.

> **Unverified:** these two are pattern notes, not compiled examples in this
> skill (scope kept to the reductions example).

## Sources

- `Mojo/stdlib/std/utils/numerics.mojo` (`get_accum_type`),
  `max/mojo/max/algorithm/backend/cpu/parallelize.mojo` at
  modular/modular@d2c19f4acb126a0de9b2f555aad60716e4d422e7
- N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM 2002, ch. 4 (summation): https://doi.org/10.1137/1.9780898718027
- A. Neumaier, "Rundungsfehleranalyse einiger Verfahren zur Summation endlicher Summen", ZAMM 1974: https://doi.org/10.1002/zamm.19740540106
- B. P. Welford, "Note on a method for calculating corrected sums of squares and products", Technometrics 1962: https://doi.org/10.1080/00401706.1962.10490022
- Chan, Golub, LeVeque, "Algorithms for computing the sample variance", 1979/1983: https://doi.org/10.1080/00031305.1983.10483115
- NumPy pairwise summation note (`numpy.sum`): https://numpy.org/doc/stable/reference/generated/numpy.sum.html
- Blanchard, Higham, Higham, "Accurately computing the log-sum-exp and softmax functions", IMA J. Numer. Anal. 2021: https://doi.org/10.1093/imanum/draa038
- Demmel & Nguyen, "Fast reproducible floating-point summation", ARITH 2013: https://doi.org/10.1109/ARITH.2013.9
