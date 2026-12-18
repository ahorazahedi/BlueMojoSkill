---
name: mojo-bioinformatics
description: Write fast, correct sequence-analysis code in current Mojo. Covers FASTQ/FASTA parsing with chunked FileHandle.read into a Span (no String/UTF-8 overhead), SIMD memchr newline search, Phred quality stats, 2-bit DNA encoding, SIMD reverse complement, canonical rolling k-mers, k-mer counting (Dict vs open addressing), minimizers, Hamming/popcount, Myers bit-vector edit distance, Smith-Waterman-Gotoh with Farrar striped SIMD (lazy-F, saturating int8/int16), anti-diagonal and inter-sequence layouts, GPU batch alignment design, and how to validate against scalar or DP references. Also covers the status of community projects (ExtraMojo, ish, BlazeSeq/MojoFastTrim, AffineGaps). Use when the user mentions FASTQ, FASTA, reads, k-mers, minimizers, reverse complement, edit distance, Smith-Waterman, SSW, parasail, needletail, or genomics/bioinformatics in Mojo.
license: Apache-2.0
compatibility: Mojo 1.4.0.dev2026121718 nightly (+ max package for parallelize/GPU). Examples verified on Intel i5-13400 (AVX2, Linux x86-64). mmap snippet uses Linux constants. No GPU alignment kernel verified.
metadata:
  version: "0.1.0"
  mojo-version: "1.4.0.dev2026121718"
  verified-on: "Intel Core i5-13400 (AVX2), Ubuntu Linux 6.8"
---

This skill corrects how agents write sequence-processing code in Mojo. It
covers byte-level IO and parsing, DNA encodings, k-mers, and alignment kernels,
and records what the stdlib actually provides today. Pair it with `mojo-syntax`
(upstream) for all syntax (`def`, `comptime`, `Pointer`, `Span`, closures).
This skill does not restate syntax.

## When to use / when not to

Use this skill for:

- FASTQ/FASTA readers and QC stats
- k-mer, minimizer, and sketch code
- edit distance and Smith-Waterman scoring
- porting needletail/SSW/parasail/minimap2 ideas to Mojo

Go elsewhere for these:

- Generic SIMD, `vectorize`, and `parallelize`: [`../mojo-cpu-optimization/SKILL.md`](../mojo-cpu-optimization/SKILL.md)
- GPU kernels: `mojo-gpu-fundamentals` and [`../mojo-gpu-optimization/SKILL.md`](../mojo-gpu-optimization/SKILL.md)
- Timing methodology: [`../mojo-kernel-benchmarking/SKILL.md`](../mojo-kernel-benchmarking/SKILL.md)
- Floating-point statistics: [`../mojo-numerical-computing/SKILL.md`](../mojo-numerical-computing/SKILL.md)
- BAM/CRAM/VCF: no Mojo library exists. Use htslib over FFI or Python (`mojo-python-interop`).

## Decision guide

| Goal / symptom | Technique | Status | Reference |
|---|---|---|---|
| Read a FASTQ fast | chunked `f.read(Span(buf)[end:])` + offsets, not `f.read()` → `String` | native | [io-and-parsing](references/io-and-parsing.md) |
| Find newlines fast | `pack_bits(v.eq(splat))` + `count_trailing_zeros` (stdlib `_memchr` is private) | native | [io-and-parsing §3](references/io-and-parsing.md) |
| Buffered `readline` | not in stdlib for files; write a reader, or read ExtraMojo's | native / external | [io-and-parsing](references/io-and-parsing.md) |
| `.gz` input | no stdlib zlib; pipe `zcat`, FFI zlib/libdeflate, or Python `gzip` | external | [io-and-parsing](references/io-and-parsing.md) |
| Memory-map a file | `external_call["mmap", ...]` (`std.sys._libc.mmap` is private) | external / internal | [io-and-parsing §5](references/io-and-parsing.md) |
| Phred stats | `Q = byte - 33`; SIMD widen + `pop_count(pack_bits(v.ge(..)))` | native | [io-and-parsing §6](references/io-and-parsing.md) |
| 2-bit encode | `(c >> 1) & 3` → A0 C1 T2 G3, complement `x ^ 2`; check `N` separately | native | [kmers-and-encoding](references/kmers-and-encoding.md) |
| Reverse complement | `eq/select` chain + `SIMD.reversed()` (`_dynamic_shuffle` is internal) | native | [kmers-and-encoding §2](references/kmers-and-encoding.md) |
| Count k-mers | canonical rolling `min(fwd, rev)`; presized open addressing beats `Dict` (insertion-ordered SwissTable) | native | [kmers-and-encoding §3–4](references/kmers-and-encoding.md) |
| Minimizers | hash-ordered, monotone `Deque` or ring buffer | native | [kmers-and-encoding §5](references/kmers-and-encoding.md) |
| Hamming distance | XOR + `pop_count` on 2-bit words | native | [kmers-and-encoding §6](references/kmers-and-encoding.md), [alignment §1](references/alignment.md) (choosing it over edit distance) |
| Edit distance | Myers/Hyyrö bit-vector, 64 columns per word | native | [alignment §2](references/alignment.md) |
| Local alignment score | scalar Gotoh oracle → Farrar striped SIMD | native | [alignment §3–4](references/alignment.md), [example](examples/smith_waterman_striped.mojo) |
| Saturating int8/int16 | `llvm_intrinsic["llvm.sadd.sat", T]` (no public SIMD method) | native (intrinsic) | [alignment §4](references/alignment.md) |
| Many pairs / database search | inter-sequence SIMD or GPU one-pair-per-thread | native; design only, unverified | [alignment §5–6](references/alignment.md) |
| Parallel over reads | batch records, `from max.algorithm import parallelize` | native (MAX) | [`../mojo-cpu-optimization`](../mojo-cpu-optimization/SKILL.md) |
| Reuse a community lib | check pins first: ish is 0.25.6 (old syntax); ExtraMojo/BlazeSeq target 1.2 | external | [community-projects](references/community-projects.md) |

## Core patterns

Zero-copy FASTQ record loop. The full version, with refill, compaction,
growth, CRLF handling and a missing final newline, is in
[`examples/fastq_stats.mojo`](examples/fastq_stats.mojo).

```mojo
var r = FastqReader(path, 1 << 20)        # owns List[UInt8]; record = offsets
while r.next():                            # finds 4 '\n' with SIMD memchr
    var seq = Span(r.buf)[r.s0 : r.s1]     # view, valid until next()
    var qual = Span(r.buf)[r.q0 : r.q1]
    ...                                    # never build a String per record
```

Farrar striped inner loop over one database residue. The full version, with
lazy-F and the scalar oracle, is in
[`examples/smith_waterman_striped.mojo`](examples/smith_waterman_striped.mojo).

```mojo
var v_f = Vec(NEG_INF)                               # NOT 0: signed -inf
var v_h = h_store[seg_len - 1].shift_right[1]()      # lane k -> k+1, lane 0 = 0
for s in range(seg_len):
    v_h = max(max(max(v_h + prof.profile[base + s], e[s]), v_f), zero)
    v_max = max(v_max, v_h)
    h_store[s] = v_h
    var h_gap = v_h - gap_o
    e[s] = max(e[s] - gap_e, h_gap)
    v_f = max(v_f - gap_e, h_gap)
    v_h = h_load[s]
```

## Pitfalls (WRONG → CORRECT)

| WRONG | CORRECT |
|---|---|
| `var text = open(p, "r").read()` then split lines | `f.read(Span(buf)[end:])` into a reused `List[UInt8]`. `read()` copies **and validates UTF-8** |
| `f.close()` | `f^.close()`: `close` consumes the handle (compile error otherwise) |
| `unsafe_memmove(dest=buf.unsafe_ptr(), src=buf.unsafe_ptr().unsafe_offset(p), ...)` | exclusivity error; cast once with `.unsafe_origin_cast[MutUntrackedOrigin]()` (as `List.insert` does) |
| Resync FASTQ on lines starting with `@` | `@` is a legal quality char. Parse exactly 4 lines per record |
| `seq[i]` on `String` / `len(s)` | stay in `Span[UInt8]`; String indexing is `s[byte=i]` (see `mojo-syntax`) |
| Treat `(c >> 1) & 3` as validating | `N` encodes to 3 (G). Test `c & 0xDF in {A,C,G,T}` and reset the k-mer |
| Lexicographic minimizers | hash-ordered (invertible mixer), canonical k-mers |
| `Dict` without capacity for 10⁸ k-mers | `Dict(capacity=n)`, or a presized open-addressing table / direct array for k ≤ 13 |
| `dq.pop()` in a non-`raises` def | `Deque.pop/popleft` raise when empty; mark `raises` |
| Myers with `ph << 1` for global distance | `(ph << 1) \| 1` for global, `ph << 1` for search mode |
| Striped SW with signed lanes, F initialised to 0 | `-inf` sentinel (e.g. `-16384`); 0 makes lazy-F spin forever (hit while writing the example) |
| Assume SSW's score = Gotoh | SSW skips the E update in lazy-F; update E for exact Gotoh |
| int16 scores without bound | saturating ops + rerun wider on ceiling (SSW 8→16-bit) |
| `from std.algorithm import parallelize` | `from max.algorithm import parallelize` ([cpu-optimization](../mojo-cpu-optimization/SKILL.md)) |
| Copy code from ish/old blog posts | ish pins Mojo 0.25.6 (`fn`); rewrite in current syntax |
| "Mojo beats Rust needletail" | the 2024 claim was retracted as outdated; match validation and build flags first ([community-projects](references/community-projects.md)) |

## Verification workflow

1. **Known answers first.** Use tiny hand-verified inputs inside the program:
   - the 2-record FASTQ in `fastq_stats.mojo` (counts, Phred sum, Q30)
   - `ACGTTACG`/`ACGTACG` = 9 in the SW example
   - `kitten`/`sitting` = 3 for edit distance
2. **Oracle on random data.** Compare the optimized version with the simple
   version on many generated cases. Include *related* sequences (mutated
   copies with indels), because random pairs never exercise gaps or lazy-F.
   Include edge cases: empty sequence, length 1, length not a multiple of the
   SIMD width, CRLF, a final record with no newline, `N`s, lower case. Raise
   on any mismatch.
3. **Python cross-check** (optional): call Biopython/parasail/edlib through
   `std.python` (see `mojo-python-interop`) on a sample.
4. **Then time.** Use a warm page cache for parser throughput and say so. Time
   alignments in GCUPS = cells / ns. Report hardware, Mojo version and
   command. Use [`../mojo-kernel-benchmarking`](../mojo-kernel-benchmarking/SKILL.md)
   for proper methodology.

Measured here on an i5-13400 (AVX2, one thread), Mojo 1.4.0.dev2026121718,
`pixi run mojo run <example>`:

- `fastq_stats.mojo` parsed and computed stats on a 65.3 MB synthetic FASTQ
  (200k reads, 1–300 bp) from page cache in ~0.03 s (~2 GB/s).
- `smith_waterman_striped.mojo`: striped int16 at ~4.1 GCUPS. The
  bounds-checked scalar reference ran at ~0.24 GCUPS, which is not a tuned
  baseline.

## References

- [references/io-and-parsing.md](references/io-and-parsing.md): what the `std.io` file API offers, chunked reader design, SIMD memchr, FASTQ/FASTA edge cases, mmap via FFI, Phred handling, batching reads for threads.
- [references/kmers-and-encoding.md](references/kmers-and-encoding.md): 2-bit codes, SIMD reverse complement, canonical rolling k-mers, `Dict` internals vs custom tables, minimizers, ntHash, Hamming.
- [references/alignment.md](references/alignment.md): Myers bit-vector, Gotoh, Farrar striped (with the bugs to avoid), precision ladder, anti-diagonal and inter-sequence layouts, GPU batch design (unverified).
- [references/community-projects.md](references/community-projects.md): ExtraMojo, ish, BlazeSeq, AffineGaps and others, with their Mojo version pins, licenses, and the status of benchmark claims.

## Related skills

- `mojo-syntax` (upstream): all syntax. Always pair with it.
- `mojo-gpu-fundamentals` (upstream): kernel API for any GPU alignment work.
- `mojo-python-interop` (upstream): Biopython/parasail cross-checks.
- [`../mojo-cpu-optimization/SKILL.md`](../mojo-cpu-optimization/SKILL.md): SIMD, `vectorize`, `parallelize`, asm inspection.
- [`../mojo-gpu-optimization/SKILL.md`](../mojo-gpu-optimization/SKILL.md): GPU occupancy and memory.
- [`../mojo-kernel-benchmarking/SKILL.md`](../mojo-kernel-benchmarking/SKILL.md): timing methodology.
- [`../mojo-numerical-computing/SKILL.md`](../mojo-numerical-computing/SKILL.md): numerically careful statistics.
