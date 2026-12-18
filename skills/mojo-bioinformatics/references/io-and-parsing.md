# File IO and FASTA/FASTQ parsing in current Mojo

Pair with `mojo-syntax` for pointer/Span syntax. Everything below was compiled
on Mojo 1.4.0.dev2026121718 unless marked otherwise.

## 1. What `std.io` gives you (and what it does not)

Source: `Mojo/stdlib/std/io/file.mojo`, `file_descriptor.mojo`.

| API | Behaviour | Use for sequences? | Status |
|---|---|---|---|
| `open(path, "r")` → `FileHandle` | modes `"r" "w" "rw" "a"`; raises `IOError` | yes | native |
| `f.read(size=-1) -> String` | reads bytes **then validates UTF-8** (`String(from_utf8=...)`) | no: extra pass + copy | native |
| `f.read_bytes(size=-1) -> List[UInt8]` | whole file (doubling growth) or `size` bytes | small files only | native |
| `f.read(span) -> Int` | `read(2)` into a **mutable** `Span[Scalar[dt], origin]`; returns bytes read, `0` at EOF | **yes: the building block of a chunked reader** | native |
| `f.seek(offset, whence)` | `lseek`; `SEEK_SET/CUR/END` from `std.os` | random access (`.fai`) | native |
| `f.write_bytes(span)`, `f.write(...)` | `Writer` conformance | output | native |
| `f^.close()` / implicit close at end of life | `close` **consumes** the handle | — | native |
| buffered reader, `readline`, `read_until` | **not in stdlib** for files (only private `_FDOpen` on stdio) | write your own (below) or use ExtraMojo | — |
| gzip/zlib/BGZF | **not in stdlib** | decompress outside (`zcat file | tool /dev/stdin`), FFI to zlib/libdeflate, or Python `gzip` | external |
| `mmap` | only private `std.sys._libc.mmap`; works via `external_call` | see §5 | internal / external |

Gotchas seen while compiling:

```mojo
f.close()                 # WRONG: "FileHandle cannot be implicitly copied"
f^.close()                # CORRECT (or just let it die; errors are then ignored)

var s = f.read()          # WRONG for FASTQ: UTF-8 validation + String alloc
var n = f.read(Span(buf)[start:])   # CORRECT: fill part of a List[UInt8]
```

`Span(list)` of a `var` list is mutable, so `Span(buf)[end:]` is a valid
destination. Reading into a slice is how a reader appends after leftover bytes
without copying.

## 2. Chunked reader design (what needletail / kseq / BlazeSeq do)

1. One `List[UInt8]` buffer (64 KiB–1 MiB). Keep `pos` (first unconsumed
   byte) and `end` (valid bytes).
2. To get a record, find the 4 newlines (FASTQ) from `pos`. If the record is
   complete, return **offsets** (zero-copy), and advance `pos`.
3. If it is not complete: move `[pos, end)` to the front, refill the rest with
   `f.read(Span(buf)[end:])`. If the buffer is still full, the record is bigger
   than the buffer: double the buffer.
4. At EOF, a last record with no trailing newline is legal. Append `\n`, or
   handle the record specially.

The record views are valid only until the next call, as with needletail's
`SequenceRecord`. To keep a record, copy its bytes out explicitly.

Moving `[pos, end)` to the front of the **same** `List` is rejected by the
exclusivity checker. The message is "aliasing values passed mutably to 'dest'
... and immutably to 'src'". Do what `List.insert` does in the stdlib and cast
to an untracked origin for that one call:

```mojo
from std.memory import unsafe_memmove
var data = self.buf.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
unsafe_memmove(dest=data, src=data.unsafe_offset(self.pos), count=live)
```

Full, verified implementation: [`examples/fastq_stats.mojo`](../examples/fastq_stats.mojo).

## 3. SIMD newline / delimiter search (memchr)

The stdlib's own `_memchr` (`collections/string/string_span.mojo`) is private.
Its pattern is public API and works on any byte span:

```mojo
from std.bit import count_trailing_zeros
from std.memory import pack_bits
from std.sys import simd_width_of
comptime W = simd_width_of[DType.uint8]()      # 32 on AVX2

def find_byte(data: Span[UInt8, _], start: Int, end: Int, needle: UInt8) -> Int:
    var p = data.unsafe_ptr()
    var i = start
    while i + W <= end:
        var mask = pack_bits(p.unsafe_load[width=W](i).eq(SIMD[DType.uint8, W](needle)))
        if mask != 0:
            return i + Int(count_trailing_zeros(mask))
        i += W
    while i < end:                               # scalar tail
        if p.unsafe_offset(i)[] == needle: return i
        i += 1
    return -1
```

- `pack_bits` turns a `SIMD[bool, W]` compare into a `W`-bit integer: the
  "movemask". `count_trailing_zeros` then gives the first hit.
  `pop_count(mask)` counts hits, which is useful for counting lines or `N`s.
- The FASTQ line lengths are short (~100–300 bytes), so the 4 calls per record
  dominate. For long-read or FASTA files, find *all* newlines in a block at once
  (bitmask iteration: `mask &= mask - 1`), as simdjson-style structural
  indexing does.
- `StringSpan.find` is public too, but it needs a `StringSpan`, and getting one
  from raw bytes means UTF-8 validation. Stay in `Span[UInt8]`.
- ExtraMojo's `bstr.memchr` is a tuned version (aligned, 4×-unrolled) under
  MIT/Unlicense. See [community-projects.md](community-projects.md).

## 4. Format rules parsers get wrong

| Case | Rule |
|---|---|
| FASTQ line 3 | `+` optionally followed by a repeat of the header. Do not compare it. |
| Quality starts with `@` | Legal (Phred 31 in Phred+33). This is why FASTQ is parsed as **exactly 4 lines per record**. Never resync on `@`. |
| Multi-line FASTQ | Old Sanger spec allows wrapped seq/qual. Almost no modern tool emits it. Reject it explicitly (seq/qual length check) or support it deliberately. |
| CRLF | Strip a trailing `\r` from each line (the example does). |
| Missing final newline | Accept. |
| FASTA | Header `>`, sequence wraps over many lines until the next `>`. Concatenate lines into a reusable `List[UInt8]` (clear, don't reallocate), or keep line offsets. |
| Empty sequence | Legal in both formats (length-0 seq and qual). |
| Lower-case / soft-masked bases, `N`, IUPAC codes | Expect them. Decide per algorithm (see [kmers-and-encoding.md](kmers-and-encoding.md)). |

## 5. Memory mapping (`external`)

There is no public mmap API. The libc call works via `external_call`. This was
verified on Linux x86-64: it mapped a file and counted newlines through a `Span`.

```mojo
from std.ffi import external_call, c_int
from std.memory import MutOpaquePointer
from std.os import stat

var size = stat(path).st_size
var fd = external_call["open", c_int, num_fixed_args=2](path.as_c_string_span(), c_int(0))
# PROT_READ=1, MAP_PRIVATE=2 are the Linux values; check <sys/mman.h> elsewhere.
var p = external_call["mmap", MutOpaquePointer[MutUntrackedOrigin]](
    Int(0), UInt(size), c_int(1), c_int(2), fd, Int64(0))
if Int(p) == -1: raise Error("mmap failed")
var data = Span(unsafe_ptr=p.unsafe_bitcast[UInt8](), length=size)
...
_ = external_call["munmap", c_int](p, UInt(size))
_ = external_call["close", c_int](fd)
```

Trade-offs:

- mmap removes the refill logic, and records can be returned as views that live
  as long as the mapping.
- But page faults replace `read` syscalls, and mmap gives no help with gzip.
  Most FASTQ is gzipped, so a chunked reader is the general solution.
- `std.sys._libc.mmap` exists, but it is `_`-prefixed (internal). Its `Optional`
  pointer argument also does not accept a bare `None` without an origin.

## 6. Quality scores (Phred)

- Phred+33 (Sanger and Illumina 1.8+) is the default: `Q = byte - 33`, error
  probability `p = 10^(-Q/10)`. Phred+64 (Illumina 1.3–1.7) only shows up in
  very old data. A quality byte `< 59` (`;`) proves +33.
- "Mean quality" is ambiguous. Averaging Q values overstates quality relative
  to averaging the **error probabilities** and converting back. Long-read QC
  tools (NanoPlot via nanomath) use the probability form. Document which one
  you compute and match the tool you compare against. A lookup table of 94
  `Float64` values beats calling `pow` per base.
- SIMD sums: load `W` quality bytes, widen with `.cast[DType.uint32]()` before
  accumulating, and subtract `33 * count` once at the end. Count `Q >= t` with
  `pop_count(pack_bits(v.ge(33 + t)))`. Both appear in the example's
  `phred_stats`.
- Trimming (sliding-window or Mott/BWA-style `-q`) is a scalar prefix scan. It
  is not worth vectorizing before parsing and IO are fast.

## 7. Parallelism across reads

Parse on one thread, hand **batches** of records (e.g. 10k reads stored as SoA
offsets into an owned block) to workers, and merge per-thread results. Note
that `parallelize` is in `max.algorithm`, not `std.algorithm`. API and
thread-count pitfalls are in
[`../../mojo-cpu-optimization/SKILL.md`](../../mojo-cpu-optimization/SKILL.md).
For gzip input, decompression is usually the bottleneck. Parallel decompressors
(rapidgzip, BGZF block-parallel) matter more than parser speed.

## Sources

- Mojo stdlib at modular/modular `d2c19f4acb126a0de9b2f555aad60716e4d422e7`:
  `Mojo/stdlib/std/io/file.mojo`, `io/file_descriptor.mojo`,
  `collections/string/string_span.mojo` (`_memchr_impl`), `memory/unsafe.mojo`
  (`pack_bits`), `memory/memory.mojo` (`unsafe_memmove`), `collections/list.mojo`
  (`insert` uses `unsafe_origin_cast[MutUntrackedOrigin]`), `sys/_libc.mojo` (`mmap`).
- FASTQ format: Cock et al., "The Sanger FASTQ file format…", NAR 38(6):1767–1771, 2010. https://doi.org/10.1093/nar/gkp1137
- needletail (Rust): https://github.com/onecodex/needletail
- seq_io (Rust): https://github.com/markschl/seq_io
- kseq.h (klib): https://github.com/attractivechaos/klib/blob/master/kseq.h
- BlazeSeq (Mojo): https://github.com/MoSafi2/BlazeSeq
- ExtraMojo `io/buffered.mojo`, `bstr`: https://github.com/ExtraMojo/ExtraMojo
- nanomath (`ave_qual`): https://github.com/wdecoster/nanomath
