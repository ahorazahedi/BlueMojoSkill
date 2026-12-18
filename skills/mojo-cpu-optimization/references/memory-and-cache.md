# Memory layout, caches, alignment, prefetch, bounds checks

## Loop order and layout first

Before any SIMD work, make the innermost loop unit-stride:

- Row-major `C = A·B`: i-j-k walks `B` down a column (stride `N`); i-k-j
  walks `B` and `C` along rows and vectorizes. Measured on 480³ f32
  (`examples/matmul_blocked.mojo`, i5-13400): naive i-j-k 92.9 ms
  (2.4 GFLOP/s) → i-k-j SIMD 4.7–5.6 ms (40–47 GFLOP/s, two runs), single thread. Note the
  naive loop also stays scalar because Mojo does not auto-vectorize (see
  compiler-and-profiling.md).
- AoS → SoA: `List[Particle{x,y,z,m}]` makes `x` stride-4; store `xs`, `ys`,
  `zs`, `ms` as separate `List[Float32]` so `vectorize` can load 8 contiguous
  `x`. AoSoA (blocks of `W` of each field) keeps SoA's SIMD loads with AoS
  locality when all fields are used together.
- Transpose or **pack** an operand once if it is reused many times (the MAX
  CPU matmul packs B into `NR`-wide panels: `max/kernels/src/linalg/packing.mojo`).

## Cache blocking

Pick block sizes so the working set of the inner loops fits a cache level.
i5-13400 (from `lscpu`): L1d 48 KiB per P-core, L2 1.25 MiB per P-core
(2 MiB per 4-E-core cluster), L3 20 MiB shared.

Recipe (BLIS/GotoBLAS structure, used by `examples/matmul_blocked.mojo` in
simplified form):

1. Register tile `MR × NR` held in accumulators for a whole `K` block (AVX2:
   4 × 3·W; leave registers for B vectors and the A broadcast — 16 ymm total).
2. `KC` so an `MR×KC` sliver of A and a `KC×NR` panel of B stay in L1/L2.
3. `MC`/`NC` so packed blocks of A/B stay in L2/L3.
4. Parallelize over the outermost independent tile loop (rows of C).

Tune by measurement; the right sizes depend on dtype and cache sizes.
`std.algorithm.tile[[16, 8, 1]](0, n, f)` runs `f[16]` while it fits, then
`f[8]`, then `f[1]` (verified) — useful for remainder-free tiling of a 1-D
range with a `def[width: Int](i: Int)` closure.

## Alignment

- `List` storage uses the element's natural alignment. For 64-byte
  (cache-line / AVX-512) alignment use
  `alloc(Layout[T, alignment=.of_bytes[64]()](length=n))` then
  `into_managed()` (exact pattern in mojo-syntax).
- Tell loads/stores about alignment you actually have:
  `ptr.unsafe_load[width=W, alignment=align_of[SIMD[dt, W]]()](i)`.
  Over-claiming alignment is undefined behaviour.
- Benefits are mostly avoiding cache-line splits (a 32-byte load at a
  32-byte-misaligned address crosses a line half of the time when the base is
  only 4-byte aligned) and full-line non-temporal stores.

## Stack allocation

`std.memory.stack_allocation[count, dtype, alignment=...]()` returns a
`Pointer[Scalar[dtype], MutUntrackedOrigin]` to uninitialized stack memory
(verified, 64-byte aligned request honoured). Use it for small fixed-size
scratch tiles inside hot functions to avoid heap allocation; the memory dies
with the function frame, and it is **uninitialized**. For a small fixed array
of values, `Array[T, N](fill=...)` is the safer idiom (mojo-syntax).

## Prefetch and streaming stores

```mojo
from std.sys.intrinsics import prefetch, PrefetchOptions
prefetch[PrefetchOptions().for_read().high_locality()](ptr.unsafe_offset(i + 512))
ptr.unsafe_store[non_temporal=True](i, v)   # streaming store, bypasses caches
```

Status `native` (compiled here). Hardware prefetchers already handle
sequential and constant-stride streams; manual `prefetch` helps irregular
but predictable access (pointer chasing with known next address, gathers from
an index list) and needs tuning of the distance. Non-temporal stores help
only for large write-only outputs that won't be re-read soon. Verify both
with a benchmark; they often make things slower.

## Bounds checks

`List`/`Span` indexing (`x[i]`) is bounds-checked on CPU **by default**
(`check_bounds`, assert mode `safe`); an out-of-range index aborts with
*index 5 is out of bounds, valid range is 0 to 2* (verified).

| Want | How |
|---|---|
| Remove all asserts/bounds checks globally | `mojo build -D ASSERT=none file.mojo` (verified) |
| Turn on every `debug_assert` (tests) | `-D ASSERT=all` |
| Unchecked access in one hot loop | `list.unsafe_get(i)` / `span.unsafe_get(i)`, or a pointer from `list.unsafe_ptr()` with `unsafe_load`/`unsafe_store` |

Prefer hoisting: check once outside the loop (`assert`, `debug_assert`), use
unchecked/pointer access inside. Run tests with `-D ASSERT=all`.

## Sources

- `Mojo/stdlib/std/collections/check_bounds.mojo`, `std/builtin/debug_assert.mojo`,
  `std/memory/stack_allocation.mojo`, `std/memory/pointer.mojo`,
  `std/sys/intrinsics.mojo`, `std/algorithm/backend/tile.mojo`,
  `max/kernels/src/linalg/packing.mojo` at modular/modular@d2c19f4acb126a0de9b2f555aad60716e4d422e7
- Goto & van de Geijn, "Anatomy of High-Performance Matrix Multiplication", ACM TOMS 2008:
  https://dl.acm.org/doi/10.1145/1356052.1356053
- BLIS framework design: https://github.com/flame/blis/blob/master/docs/KernelsHowTo.md
- Intel Optimization Reference Manual (prefetch, non-temporal stores, cache-line splits):
  https://www.intel.com/content/www/us/en/developer/articles/technical/intel64-and-ia32-architectures-optimization.html
- Ulrich Drepper, "What Every Programmer Should Know About Memory": https://people.freebsd.org/~lstewart/articles/cpumemory.pdf
