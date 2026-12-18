# 2-bit encoding, reverse complement, k-mers, minimizers

All code in this file was compiled and checked against brute-force references
on Mojo 1.4.0.dev2026121718 (i5-13400). The test harnesses were throwaway
and are not shipped.

## 1. 2-bit code without a lookup table

`(c >> 1) & 3` maps ASCII to **A=0, C=1, T=2, G=3**, for upper *and* lower
case (`a c t g` have the same bits 1–2). Under this code the complement is
`x ^ 2` (A↔T, C↔G). Many tools use A=0 C=1 G=2 T=3 instead, where the
complement is `3 - x`. Pick one convention and never mix packed data from
both.

- It is branch-free, so it works per lane on `SIMD[DType.uint8, W]`:
  `(v >> 1) & 3`.
- It does **not** detect `N` or IUPAC codes: `N` (0x4E) maps to 3 = G.
  Check validity separately: `u = c & 0xDF` upper-cases, then test
  `u == 'A' | 'C' | 'G' | 'T'`. On a k-mer stream, reset the rolling state on
  an invalid base.
- Packing: 32 bases per `UInt64`, or `SIMD[DType.uint64, n]` for longer
  windows. For whole sequences, store a `List[UInt64]` plus the length. Make
  sure the last word's padding never matches (mask it).

## 2. Reverse complement

ASCII, SIMD (verified against a scalar loop on random `ACGTNacgt`):

```mojo
def revcomp_ascii[W: Int = 32](src: Span[UInt8, _], mut dst: List[UInt8]):
    var n = len(src)
    dst.resize(n, 0)
    var s = src.unsafe_ptr()
    var d = dst.unsafe_ptr()
    var i = 0
    while i + W <= n:
        var v = s.unsafe_load[width=W](i) & 0xDF          # upper-case
        var c = v.eq(65).select(SIMD[DType.uint8, W](84),   # A->T
                v.eq(84).select(SIMD[DType.uint8, W](65),   # T->A
                v.eq(67).select(SIMD[DType.uint8, W](71),   # C->G
                v.eq(71).select(SIMD[DType.uint8, W](67),   # G->C
                SIMD[DType.uint8, W](78)))))                # else N
        d.unsafe_store(n - i - W, c.reversed())
        i += W
    # ... scalar tail for the last n % W bytes (mirror position n - 1 - i)
```

- `SIMD.reversed()` and `mask.select(a, b)` are public.
- A table lookup through `SIMD._dynamic_shuffle` (pshufb/tbl, fast only for
  `uint8 x 16` with SSE4/NEON) is `internal` (`_`-prefixed), so prefer the
  compare/select chain unless profiling shows it is the bottleneck.
- To preserve soft-masking (lower case), complement with the case bit kept:
  `out = comp(v & 0xDF) | (v & 0x20)`.
- 2-bit packed reverse complement of one k-mer: complement the bits
  (`~x` for A0C1G2T3, `x ^ 0xAAAA…` for the `(c>>1)&3` code), reverse the
  2-bit groups (byte-swap + swap nibbles + swap bit pairs), then shift right by
  `64 - 2k`. For rolling k-mers, the incremental form below is cheaper.

## 3. Canonical rolling k-mers

```mojo
def count_kmers[k: Int](seq: Span[UInt8, _], mut counts: Dict[UInt64, Int]):
    comptime assert 0 < k <= 32
    comptime MASK = UInt64(-1) >> UInt64(64 - 2 * k)
    comptime SHIFT = UInt64(2 * (k - 1))
    var fwd = UInt64(0)
    var rev = UInt64(0)
    var valid = 0                         # bases since the last non-ACGT
    for i in range(len(seq)):
        var c = seq[i]
        var u = c & 0xDF
        if u != 65 and u != 67 and u != 71 and u != 84:
            valid = 0
            continue
        var x = UInt64((c >> 1) & 3)
        fwd = ((fwd << 2) | x) & MASK
        rev = (rev >> 2) | ((x ^ 2) << SHIFT)
        valid += 1
        if valid >= k:
            var canon = min(fwd, rev)
            counts[canon] = counts.get(canon, 0) + 1
```

- `min(fwd, rev)` is the usual canonical form. If k is even, a k-mer can equal
  its own reverse complement (a palindrome). Those count once, which is
  correct.
- For a **hash** rather than the packed value (k > 32, or for uniform
  minimizer ordering), use a rolling hash:
  - ntHash computes forward and reverse-complement hashes in O(1) per step
    with per-base seed tables and rotations. How the two strand hashes are
    combined into a canonical hash differs between versions and
    implementations, so check the reference.
  - ntHash2 is the current version. Port the constants from the paper or the
    reference C++ (MIT) rather than retyping them from memory.

> **Unverified:** no ntHash port was compiled for this skill. Validate any port
> against the reference implementation's output on the same input.

## 4. Counting: `Dict` vs a custom table

`Dict[K, V]` (`std.collections`) is a **SwissTable** with the AHash-derived
`DefaultHasher`. It is **insertion-ordered**: it keeps an extra
`_order: List[Int32]`. There is no public unordered `HashMap`; `_swisstable`
is internal. `Counter[V]` wraps a `Dict`.

For k-mers (integer keys, no deletions, size known roughly in advance), a
presized open-addressing table is the usual win:

- `List[UInt64]` keys with 0 reserved (store `kmer + 1`), parallel
  `List[UInt32]` counts.
- Fibonacci hashing (`key * 0x9E3779B97F4A7C15 >> shift`), linear probing,
  power-of-two capacity, load factor ≤ 0.5–0.7.
- In a throwaway test here (10M random 12-mers, 7.5M distinct), such a table
  beat both `Dict()` and `Dict(capacity=n)`. Both versions were validated
  key-by-key. Measure on your own data before committing, since the ratio
  depends on the distinct/total ratio and on cache size.
- Presize `Dict(capacity=n)` when you do use `Dict`, because rehashing is
  expensive.
- Fixed small k (k ≤ 12–14 → 4^k ≤ 268M): a **direct-address array**
  `List[UInt32](length=4**k)` needs no hashing at all.
- Multi-threaded counting: partition k-mers by the high bits of the hash into
  `T` shards (each thread owns its shard tables), or count per thread and merge.
  Avoid one shared table with atomics on the CPU. KMC and Jellyfish papers
  cover the disk-partitioned and lock-free designs.

## 5. Minimizers

A (w, k) minimizer picks the minimum-ordered k-mer in every window of `w`
consecutive k-mers. Order by a **hash** of the k-mer, not lexicographically,
because lexicographic order oversamples poly-A. The monotone-deque version is
O(n) and matched a brute-force O(n·w) scan for k ∈ {5, 15, 21}, w ∈ {1, 5, 10}:

```mojo
from std.collections import Deque
# hashes[i] = hash(kmer starting at i)
var dq = Deque[Int]()
for i in range(len(hashes)):
    while len(dq) > 0 and hashes[dq[len(dq) - 1]] > hashes[i]:
        _ = dq.pop()                       # Deque.pop / popleft RAISE when empty:
    dq.append(i)                           # the enclosing def must be `raises`
    if dq[0] <= i - w:
        _ = dq.popleft()
    if i + 1 >= w:
        emit(dq[0])                        # leftmost minimum; dedupe consecutive
```

- Use `>` (not `>=`) in the pop condition to keep the leftmost of equal hashes.
  This is the brute-force tie-break.
- minimap2 (`sketch.c`) hashes canonical k-mers with an invertible integer
  hash, and skips k-mers equal to their own reverse complement (strand
  unknown).
- A ring buffer of `w` values (minimap2's approach) is faster than a `Deque`
  for small `w`.

## 6. Hamming distance on packed sequences

For 2 bits per base, a mismatching base sets at least one bit in its pair:

```mojo
from std.bit import pop_count
def hamming2bit(x: UInt64, y: UInt64) -> Int:        # up to 32 bases
    var d = x ^ y
    return Int(pop_count((d | (d >> 1)) & 0x5555555555555555))
```

- `pop_count` works per lane on `SIMD[DType.uint64, n]` too, so compare many
  words at once.
- For ASCII, `pop_count(pack_bits(a.ne(b)))` on `W`-byte loads works.
- Mask the padding in the final word.

## Sources

- Mojo stdlib at modular/modular `d2c19f4acb126a0de9b2f555aad60716e4d422e7`: `collections/dict.mojo`
  (SwissTable, `capacity=`), `collections/_swisstable.mojo`, `hash/hasher.mojo`
  (`DefaultHasher = AHasher`), `collections/counter.mojo`, `collections/deque.mojo`,
  `simd.mojo` (`reversed`, `select`, `_dynamic_shuffle`), `bit/bit.mojo` (`pop_count`).
- Roberts M. et al., "Reducing storage requirements for biological sequence comparison", Bioinformatics 20(18):3363–3369, 2004. https://doi.org/10.1093/bioinformatics/bth408
- Li H., "Minimap2: pairwise alignment for nucleotide sequences", Bioinformatics 34(18):3094–3100, 2018. https://doi.org/10.1093/bioinformatics/bty191 ; source https://github.com/lh3/minimap2 (`sketch.c`).
- Mohamadi H. et al., "ntHash: recursive nucleotide hashing", Bioinformatics 32(22):3492–3494, 2016. https://doi.org/10.1093/bioinformatics/btw397
- Kazemi P. et al., "ntHash2", Bioinformatics 38(20):4812–4813, 2022. https://doi.org/10.1093/bioinformatics/btac564 ; https://github.com/bcgsc/ntHash
- Marçais G., Kingsford C., "Jellyfish", Bioinformatics 27(6):764–770, 2011. https://doi.org/10.1093/bioinformatics/btr011
- Kokot M. et al., "KMC 3", Bioinformatics 33(17):2759–2761, 2017. https://doi.org/10.1093/bioinformatics/btx304
