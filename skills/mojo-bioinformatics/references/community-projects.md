# Mojo bioinformatics projects: status, techniques and benchmark claims

Checked 2026-12-18 against GitHub repo pages/API, raw source files, Crossref
and the linked posts. Mojo changes fast, so re-check `pixi.toml` pins before
reusing anything.

**Rule for agents:** these projects are for *reading* techniques. Do not paste
their code. Old-syntax code (`fn`, `alias`, `inout`, `UnsafePointer`, `@value`)
will not compile on the pinned nightly, and licenses differ. When porting an
idea, rewrite it in current syntax (`mojo-syntax`) and keep the attribution the
license requires.

## Status table

| Project | What | License | Mojo target / syntax | Last activity | Status |
|---|---|---|---|---|---|
| [ExtraMojo](https://github.com/ExtraMojo/ExtraMojo) (Seth Stadick) | Utility lib: `BufferedReader` (`read_until`, `read_bytes`, 128 KiB buffer), `BufferedWriter`, `for_each_line`, delimited reader, SIMD `memchr` (aligned, 4×-unrolled) in `bstr`, BBHash, BitVec, CLI parser. **No regex** in the current tree | MIT or Unlicense | pins `mojo-compiler =1.2.0`; **new syntax** (`def`, `comptime`) | commit 2026-11-10 (v0.24.0) | maintained; closest to current. Still a minor version behind the 1.4 nightly |
| [ish](https://github.com/BioRadOpenSource/ish) (Stadick, Bio-Rad) | grep-like CLI that keeps records whose alignment score to a query passes a threshold. Striped local SW (Farrar/SSW-style), striped semi-global (SIMD + GPU kernel), basic global/local/semi-global, SSE/AVX2/AVX-512, kseq-style FASTA/FASTQ input | Apache-2.0 | pins `mojo-compiler =0.25.6`; **old syntax (`fn`)** | commit 2025-10-31 | good algorithm reference; code will not compile on 1.x |
| [BlazeSeq](https://github.com/MoSafi2/BlazeSeq) (Mohamed Mabrouk; formerly MojoFastTrim) | FASTQ/FASTA parser: needletail-inspired SIMD scanning, zero-copy record views, SoA `FastqBatch` for GPU upload, `.fai` support, rapidgzip (disabled in the README at check time) | MIT | Mojo 1.2.0 / MAX 26.7.0 | release v0.4, 2026-10-26 | maintained; the most complete Mojo FASTQ parser found |
| [AffineGaps](https://github.com/unum-science/AffineGaps) (Ash Vardanian) | Gotoh NW/SW with traceback on GPU, Hirschberg linear memory, Zuker/Sankoff RNA folding; NumPy references as oracles | Apache-2.0 | Mojo 1.1 / MAX 26.6 | push 2026-12-01 | active; GPU alignment design reference |
| kokyriakidis/karan, kokyriakidis/sporos | exact pairwise alignment (CPU/GPU); minimizers, syncmers, MEMs/SMEMs | MIT | 1.3.0.dev nightly | created 2026-10 | very new, 0 stars, unreviewed claims |
| mattfaltyn/mojomics, Uhm-J/MojoBam, lee101/mojo-* | notebooks, BAM toy, mostly-Python wrappers | mixed / none | pre-1.0 | 2023–2026 | inactive or not substantive |

No Mojo k-mer counter was found.

## Benchmark claims and how much weight they carry

All of these are the projects' own numbers. None is peer-reviewed, and none
was reproduced here.

- **Modular blog, 2024-02-02**, "Outperforming Rust … benchmarks with Mojo"
  (MojoFastTrim):
  - Claimed about 50% faster than needletail on Apple Silicon and 100× faster
    than Biopython SeqIO.
  - Modular later added an editor's note saying the numbers and methodology are
    out of date and drew criticism.
  - The page returned 404 at check time, so these figures come from secondary
    copies.
- **Jakob Nybo Andersen's rebuttal**, ["A look at the Mojo language for
  bioinformatics"](https://viralinstruction.com/posts/mojo/), 2024-02-09, with
  an addendum dated 2024-04-01; code at
  [MojoFQBenchmark](https://github.com/jakobnissen/MojoFQBenchmark):
  - On one VM: Julia 213 ms, Mojo 320–332 ms, needletail with LTO 356 ms,
    standard needletail 471 ms.
  - His conclusion: the Mojo advantage came from doing less validation, not
    from the language.
  - The [HN thread](https://news.ycombinator.com/item?id=39325821) reports that
    the original Rust baseline was a debug build.
  - **Lesson:** any parser comparison must match validation work (header and
    `+` checks, seq/qual length, alphabet), release builds, IO caching, and
    gzip versus plain input.
- **BlazeSeq forum post**, 2026-03-01: "5+ GB/s" single-threaded parsing, and
  gzip about 5–6× faster than kseq+zlib at 12 cores. Only "12 cores" is given
  as hardware.
- **ish preprint** (bioRxiv, doi:10.1101/2025.06.04.657890, 2025, not
  peer-reviewed):
  - Mojo v25.2 versus parasail 2.6.2 on AWS c7a/c8g and an NVIDIA L4.
  - Claims the core algorithms "meet or exceed" their reference
    implementations, ish is 3× faster than agrep single-threaded and 75× faster
    with threads plus GPU, and 1.38× faster than glsearch36 in the best case.
- **AffineGaps README:** up to "467 GCUPS" on "132× Nvidia SM90".
- **karan / sporos READMEs:**
  - karan claims 1.4–7.0× faster than the next-fastest exact aligner at unit
    costs, and 1.3–3.7× at gap-affine costs.
  - sporos claims 2.0–2.7× faster than simd-minimizers.
  - Hardware: i9-7900X at a fixed 3.3 GHz.

Our own numbers (this skill, i5-13400, Mojo 1.4.0.dev2026121718) are in
[alignment.md §4](alignment.md) and the `SKILL.md` verification section.

## Papers on Mojo for science

- Godoy W. et al., "Mojo: MLIR-Based Performance-Portable HPC Science Kernels on GPUs for the Python Ecosystem", SC'25 Workshops (WACCPD), arXiv:2509.21039, doi:10.1145/3731599.3767573:
  - Kernels: stencil, BabelStream, miniBUDE and Hartree–Fock on H100 and MI300A.
  - Finding: competitive with CUDA/HIP on memory-bound kernels, with gaps on
    AMD atomics and fast-math compute-bound kernels.
  - **No sequence workloads.**
- MojoBench (arXiv:2410.17736) is about LLM code generation for Mojo and is not
  relevant here.
- No other peer-reviewed Mojo bioinformatics paper was found. The ish
  preprint is the only sequence-analysis one.

## Sources

- https://github.com/ExtraMojo/ExtraMojo (redirect from sstadick/ExtraMojo)
- https://github.com/BioRadOpenSource/ish ; https://forum.modular.com/t/ish-a-grep-like-cli-tool-for-filtering-using-alignment/1613
- Stadick S., "Ish: SIMD and GPU Accelerated Local and Semi-Global Alignment as a CLI Filtering Tool", bioRxiv 2025. https://doi.org/10.1101/2025.06.04.657890
- https://github.com/MoSafi2/BlazeSeq ; https://forum.modular.com/t/blazeseq-zero-copy-gpu-friendly-fastq-parsing/2795
- https://modular.com/blog/outperforming-rust-benchmarks-with-mojo (404 at check time) ; https://modular.com/blog/mojo-vs-rust-is-mojo-faster-than-rust
- https://viralinstruction.com/posts/mojo/ ; https://github.com/jakobnissen/MojoFQBenchmark ; https://news.ycombinator.com/item?id=39325821
- https://github.com/unum-science/AffineGaps
- https://github.com/kokyriakidis/karan ; https://github.com/kokyriakidis/sporos
- https://github.com/onecodex/needletail ; https://github.com/markschl/seq_io
- Godoy et al., https://arxiv.org/abs/2509.21039 ; https://github.com/tdehoff/Mojo-workloads
- Raihan et al., MojoBench, https://arxiv.org/abs/2410.17736
