# Pairwise alignment in Mojo: edit distance, Smith-Waterman, SIMD and GPU layouts

The verified code is in
[`examples/smith_waterman_striped.mojo`](../examples/smith_waterman_striped.mojo):
a scalar Gotoh reference and Farrar striped int16 SIMD, with identical scores
on 300 random and related pairs plus hand cases. The Myers snippet below was
checked against a DP reference on 2000 random pairs (throwaway harness, not
shipped). Pair with `mojo-syntax` for syntax and
[`../../mojo-cpu-optimization/SKILL.md`](../../mojo-cpu-optimization/SKILL.md)
for general SIMD/threads.

## 1. Pick the algorithm first

| Need | Algorithm | Cost | Notes |
|---|---|---|---|
| Same-length, substitutions only | Hamming: XOR + `pop_count` | O(n/64) | 2-bit words: `d = x ^ y`, `pop_count((d \| (d >> 1)) & 0x5555…)`; mask padding |
| Unit-cost edit distance, pattern ≤ 64 | Myers 1999 bit-vector | O(n) words | below; Hyyrö's formulation |
| Edit distance, long pattern | Myers blocks (multi-word carries), banded (Hyyrö 2003) | O(⌈m/64⌉·n) | Edlib does this |
| Local alignment score, affine gaps | Smith-Waterman-Gotoh | O(mn) | scalar reference first |
| Same, one query vs many targets | Farrar striped (intra-sequence SIMD) | O(mn/V) | SSW, parasail, ish |
| Many independent equal-ish pairs | inter-sequence SIMD (lanes = different targets, Rognes 2011 SWIPE) or GPU one-pair-per-thread | best throughput | needs batching |
| Traceback / CIGAR | store direction bits, or Hirschberg (linear memory) | | SSW: score first, then re-align the band |

## 2. Myers bit-vector (global edit distance, m ≤ 64)

```mojo
def myers_edit_distance(pattern: Span[UInt8, _], text: Span[UInt8, _]) -> Int:
    var m = len(pattern)                       # 1 <= m <= 64
    var peq = List[UInt64](length=256, fill=0) # match masks per byte value
    for i in range(m):
        peq[Int(pattern[i])] |= UInt64(1) << UInt64(i)
    var pv = UInt64(-1) >> UInt64(64 - m)
    var mv = UInt64(0)
    var score = m
    var high = UInt64(1) << UInt64(m - 1)
    for j in range(len(text)):
        var eq = peq[Int(text[j])]
        var xv = eq | mv
        var xh = (((eq & pv) + pv) ^ pv) | eq
        var ph = mv | ~(xh | pv)
        var mh = pv & xh
        if ph & high:
            score += 1
        elif mh & high:
            score -= 1
        ph = (ph << 1) | 1     # global: top row D[0][j] = j. Use `ph << 1` for
        mh = mh << 1           # semi-global search (pattern anywhere in text)
        pv = mh | ~(xv | ph)
        mv = ph & xv
    return score
```

- The `| 1` carry-in is the only difference between global distance and
  "best match of pattern in text" (Myers' original search setting). Getting it
  wrong gives plausible but wrong distances, so test both modes against DP.
- `UInt64` wraps on `+`, which the algorithm relies on. Mojo integer `+` on
  fixed-width SIMD scalars wraps (no overflow trap).
- Many short patterns: put one pattern per lane of `SIMD[DType.uint64, 4]`
  (AVX2). Each lane then needs its own `peq` row, gathered per text byte.

## 3. Smith-Waterman-Gotoh, scalar reference

H/E/F recurrences with `max(0, …)`. Keep it as the oracle for every SIMD or GPU
variant, on random pairs **and** on mutated copies. Mutated copies are needed
because purely random pairs rarely open long gaps, so lazy-F and E/F carry bugs
go unexercised. The example's `sw_scalar` uses O(m) memory. It is deliberately
unoptimized: `List[Int]` with bounds checks.

## 4. Farrar striped SIMD (2007): how it works

- Query of length `m`, `V` lanes, `seg_len = ceil(m / V)`. Query position `q`
  goes to segment `q % seg_len`, lane `q / seg_len`. Each vector holds `V`
  query positions spaced `seg_len` apart. So within one database column, the
  vertical (F) dependency runs along segments inside a lane and crosses into
  the next lane only at the segment wrap.
- **Query profile**, built once per query: `profile[c][seg]` is a vector of
  `score(query[lane*seg_len+seg], c)` for each residue `c`. The inner loop is
  then one vector add, with no gathers.
- Per database residue (column): the diagonal input for segment 0 is the
  previous column's last segment **shifted up one lane** (lane 0 gets the
  boundary value). Then one pass over the segments computes H, E (horizontal,
  kept per segment across columns) and a provisional F.
- **Lazy-F loop**: F leaving the last segment is shifted one lane and swept
  again from segment 0. The loop stops as soon as no lane's F can raise H
  (`F > H - gap_open` false everywhere). The sweep is usually 0–2 segments. It
  runs long only for long vertical gaps.
- Score-only output is `max` over all H, reduced at the end
  (`v_max.reduce_max()`).

### Mojo specifics (verified in the example)

| Item | Mojo |
|---|---|
| Lane shift "up" (lane k → k+1, lane 0 filled) | `v.shift_right[1]()` (fills 0). The example asserts this at start-up |
| Element-wise max | `from std.math import max`; `max(a, b)` on SIMD |
| "any lane" test | `v_f.gt(h - gap_o).reduce_or()` |
| Saturating int8/int16 add/sub | no public SIMD method; `llvm_intrinsic["llvm.sadd.sat", type_of(a)](a, b)`, `"llvm.usub.sat"` etc. (from `std.sys`; compiled here) |
| Lanes | `SIMD[DType.int16, 16]` = one AVX2 register; use `simd_width_of[DType.int16]()` to follow the target |

### Bugs this skill hit (and fixed) while writing the example

1. **Signed `-inf`**: Farrar/SSW use *unsigned* saturating bytes/words with a
   bias, so "0" means minus infinity there. With signed int16, initialising F
   to 0 and shifting a 0 into lane 0 makes `F > H - gap_open` true forever.
   The lazy-F loop then never terminates (seen: hang on `ACGT` vs `ACGT`).
   Use a real sentinel (`-16384`, which leaves headroom before wrap) for F and
   for the lane shifted into position 0.
2. **E inside lazy-F**: SSW does not update E when lazy-F raises H. Its source
   says the loop "has been revised to disallow adjecent insertion and then
   deletion" (`src/ssw.c`).
   Updating `e[s] = max(e[s], h_new - gap_open)` keeps the score equal to full
   Gotoh for any scoring scheme. Without it, expect rare differences from
   textbook SW. Decide which one you are claiming to match.
3. Padding lanes (q ≥ m) get a non-positive profile score so they can never
   create a new maximum.

### Precision ladder (SSW, parasail)

Run 8-bit saturating first (32 lanes/AVX2). If the max hits the saturation
ceiling, rerun that pair at 16-bit, then 32-bit. SSW does 8→16. parasail
offers `_sat` variants that do the same. With int16 and no saturation (as in
the example), scores above ~16k wrap: bound the input length, or use the
saturating intrinsics and detect the ceiling.

### Throughput (measured; direction only)

On i5-13400 (AVX2, one thread), `pixi run mojo run
skills/mojo-bioinformatics/examples/smith_waterman_striped.mojo`, Mojo
1.4.0.dev2026121718, ~31M cells over 300 pairs (query 1–400 bp, target up to
~1000 bp):

- the striped int16 version reported **~4.1 GCUPS**
- the scalar reference reported ~0.24 GCUPS

The scalar timing is not a tuned baseline (bounds-checked `List[Int]`), so do
not quote the ratio as "SIMD speedup". The striped time includes building the
profile for every pair. Tuned 8-bit striped code with a reused profile is
expected to be faster. Measure with
[`../../mojo-kernel-benchmarking/SKILL.md`](../../mojo-kernel-benchmarking/SKILL.md)
before claiming numbers.

## 5. Anti-diagonal and inter-sequence layouts

- **Anti-diagonal** (Wozniak 1997): cells on one anti-diagonal are independent,
  so they fill one vector. Loads are skewed, and diagonal length varies, which
  wastes lanes at the ends. It is simpler than striped (no lazy-F) and is the
  common GPU intra-pair layout, but on CPUs striped usually wins for
  query-vs-database. parasail implements scan, striped and diagonal for
  comparison.
- **Inter-sequence** (Rognes & Seeberg 2000 used intra; Rognes 2011 SWIPE uses
  inter): lane *i* aligns the query against target *i*. There are no
  intra-column dependencies across lanes, so there is no lazy-F, and it gives
  the best throughput for database search. It needs targets of similar length
  (sort by length) and a gather/transposed target layout.

## 6. GPU batch alignment (design sketch, not verified here)

> **Unverified:** no GPU alignment kernel was compiled for this skill. The
> designs below come from the cited papers and projects. Use
> `mojo-gpu-fundamentals` for the kernel API and
> [`../../mojo-gpu-optimization/SKILL.md`](../../mojo-gpu-optimization/SKILL.md)
> for occupancy/memory.

- **One pair per thread** (GASAL2-style inter-sequence): pack sequences
  2-bit or 4-bit into contiguous device buffers with offset arrays, sorted by
  length to limit divergence. Each thread runs Gotoh over 8-row tiles, keeping
  H/E of the tile in registers and the boundary column in global/local
  memory.
- **One pair per warp / thread block** (CUDASW++ 4.0 for long sequences): the
  threads sweep anti-diagonals or tiles and exchange boundary cells via warp
  shuffles. CUDASW++ 4.0 reports large gains from packed 16-bit and DPX
  instructions on Hopper.
- Existing Mojo GPU aligners to read (not copy):
  - ish's semi-global GPU kernel (Apache-2.0, pinned to Mojo 0.25.6, old
    syntax)
  - AffineGaps (Apache-2.0, Mojo 1.1)
  - See [community-projects.md](community-projects.md).
- Validate every GPU score against the CPU scalar oracle on a few thousand
  pairs before measuring.

## Sources

- Myers G., "A fast bit-vector algorithm for approximate string matching based on dynamic programming", J. ACM 46(3):395–415, 1999. https://doi.org/10.1145/316542.316550
- Hyyrö H., "A bit-vector algorithm for computing Levenshtein and Damerau edit distances", Nordic J. Computing 10(1):29–39, 2003; and J. Discrete Algorithms 2005, https://doi.org/10.1016/j.jda.2004.08.006
- Šošić M., Šikić M., "Edlib", Bioinformatics 33(9):1394–1395, 2017. https://doi.org/10.1093/bioinformatics/btw753
- Farrar M., "Striped Smith–Waterman speeds database searches six times over other SIMD implementations", Bioinformatics 23(2):156–161, 2007. https://doi.org/10.1093/bioinformatics/btl582
- Zhao M. et al., "SSW Library", PLoS ONE 8(12):e82138, 2013. https://doi.org/10.1371/journal.pone.0082138 ; source https://github.com/mengyao/Complete-Striped-Smith-Waterman-Library (`src/ssw.c`, lazy-F comment)
- Daily J., "Parasail", BMC Bioinformatics 17:81, 2016. https://doi.org/10.1186/s12859-016-0930-z ; https://github.com/jeffdaily/parasail
- Wozniak A., "Using video-oriented instructions to speed up sequence comparison", CABIOS 13(2):145–150, 1997. https://doi.org/10.1093/bioinformatics/13.2.145
- Rognes T., Seeberg E., Bioinformatics 16(8):699–706, 2000. https://doi.org/10.1093/bioinformatics/16.8.699
- Rognes T., "Faster Smith-Waterman database searches with inter-sequence SIMD parallelisation" (SWIPE), BMC Bioinformatics 12:221, 2011. https://doi.org/10.1186/1471-2105-12-221
- Ahmed N. et al., "GASAL2", BMC Bioinformatics 20:520, 2019. https://doi.org/10.1186/s12859-019-3086-9
- Schmidt B. et al., "CUDASW++4.0", BMC Bioinformatics 25:342, 2024. https://doi.org/10.1186/s12859-024-05965-6
- Mojo stdlib at modular/modular `d2c19f4acb126a0de9b2f555aad60716e4d422e7`: `simd.mojo` (`shift_right`, `reduce_or`), `base64/_b64encode.mojo` (`llvm.usub.sat` pattern).
