# Random numbers, tolerance testing, validation against NumPy

## `std.random`

Generator: **Philox-4x32-10** (counter-based, Salmon et al. 2011), pure Mojo,
same code on CPU and GPU (`std/random/philox.mojo`, `_rng.mojo`). Not
cryptographically secure.

| API | Notes |
|---|---|
| `seed(a: Int)`, `seed()` | `seed()` seeds from `perf_counter_ns()` |
| `random_float64(min=0, max=1)`, `random_si64(lo, hi)`, `random_ui64(lo, hi)` | scalar draws from the global state |
| `randn_float64(mean=0, standard_deviation=1)` | Box–Muller |
| `rand[dt](span_or_ptr, ..., min=, max=, int_scale=)` | fill buffer uniform; floats in [min, max), ints in [min, max] |
| `randn[dt](...)`, `randint[dt](...)`, `shuffle(list)` | fill / permute |
| `Random[rounds=10](seed=, subsequence=, offset=)` | explicit generator: `.step()` → `SIMD[uint32, 4]`, `.step_uniform()` → 4×f32 in [0,1), `.step_uniform_unbiased()` → (0,1) |
| `NormalRandom(seed=, subsequence=, offset=)` | `.step_normal()` → 8 normals |

Facts that differ from Python/NumPy expectations (verified):

- **The global state is seeded deterministically (seed 0) at startup.**
  Two runs without `seed()` print the same `random_float64()` sequence
  (`0.3990464708489645, 0.7357127844834425`). Call `seed()` explicitly if you
  want run-to-run variation; call `seed(k)` to document reproducibility.
- The global state is **process-wide and not thread-safe**
  (`_RandomState` docstring): don't call `random_*`/`rand` from inside
  `parallelize` tasks.
- For parallel Monte Carlo, give each work item its own
  `Random(seed=s, subsequence=item_id)`: independent streams, and the result
  is reproducible regardless of thread count. `offset=` skips ahead in a
  stream (counter-based RNG: O(1) skip).
- `Random` default seed is `0x3D30F19CD101`; same seed + subsequence + offset
  → same numbers on CPU and GPU.
- Philox passes BigCrush (per the original paper); no statistical testing was
  done here.

## `std.testing` with tolerances

```mojo
from std.testing import assert_almost_equal, assert_equal, assert_true
assert_almost_equal(got, expected, atol=1e-6, rtol=1e-5)          # SIMD or scalar
assert_almost_equal(got, expected, "msg", atol=0, rtol=4e-7, equal_nan=True)
```

Signature (pinned): `assert_almost_equal[dtype, size](lhs: SIMD[dtype, size],
rhs: SIMD[dtype, size], msg: String = "", *, atol: Float64 = 1e-08,
rtol: Float64 = 1e-05, equal_nan: Bool = False, location=...) raises`.

- Criterion is **symmetric**: `|a−b| <= max(atol, rtol·max(|a|,|b|))`
  (Python `math.isclose` style). NumPy's `assert_allclose`/`np.isclose` is
  asymmetric and additive: `|a−b| <= atol + rtol·|b|`. Use
  `std.math.isclose[symmetrical=False](a, b, atol=, rtol=)` to reproduce
  NumPy's rule. Defaults (`atol=1e-8, rtol=1e-5`) match NumPy's numbers but
  not its formula.
- Integral/bool dtypes compare exactly.
- Only SIMD/scalars: there is no list/array overload — loop and compare, or
  compare SIMD chunks (all lanes must pass).
- A default `atol=1e-8` is meaningless for values near zero in float32 or
  for large-magnitude data; choose tolerances from the algorithm's error
  bound (e.g. `rtol = k·n·ε` for a length-`n` sum) or test in ulps with
  `std.math.ulp(expected)`.
- Tests are run with `mojo run` on a file with a
  `TestSuite.discover_tests[...]().run()` main (mojo-syntax; `mojo test` was
  removed). Add `-D ASSERT=all` to enable every `debug_assert`.

## Validating against NumPy

NumPy is `external`: it must be importable by the Python Mojo embeds (the
BlueMojoSkill pixi env has NumPy 2.5.5). Interop syntax
(`Python.import_module`, `Float64(py=...)`) is owned by the
`mojo-python-interop` skill. Pattern used in
`examples/math_accuracy_vs_numpy.mojo`:

1. Generate inputs on the NumPy side (`np.linspace`) or in Mojo.
2. Evaluate NumPy in float64 as reference; evaluate Mojo in the target dtype.
3. Compare in ulps of the target dtype; report the max, assert a bound.
4. Skip points outside the target type's normal range explicitly.

Element-by-element `PythonObject` conversion goes through the Python C API and is slow; keep
validation sets to thousands of points, or copy whole buffers via the
NumPy array interface (see mojo-python-interop).

Expect last-bit differences from NumPy even for correct code: FMA
contraction is on by default in Mojo, literal arithmetic is folded exactly,
and NumPy sums pairwise (floating-point.md, stable-algorithms.md).

## Sources

- `Mojo/stdlib/std/random/__init__.mojo`, `random/random.mojo`, `random/_rng.mojo`,
  `random/philox.mojo`, `std/testing/testing.mojo`, `std/math/math.mojo` (`isclose`)
  at modular/modular@d2c19f4acb126a0de9b2f555aad60716e4d422e7
- J. K. Salmon et al., "Parallel random numbers: as easy as 1, 2, 3", SC 2011: https://doi.org/10.1145/2063384.2063405
- NumPy `isclose`: https://numpy.org/doc/stable/reference/generated/numpy.isclose.html
- Python `math.isclose`: https://docs.python.org/3/library/math.html#math.isclose
