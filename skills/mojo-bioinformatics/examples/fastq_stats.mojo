# BlueMojoSkill example: chunked FASTQ reader (SIMD newline search, zero-copy record offsets) + read/base/Phred stats
# Skill: mojo-bioinformatics
# Status: verified
# Verified-on: Intel i5-13400 (AVX2), Mojo 1.4.0.dev2026121718
# Requires: cpu
# Run: pixi run mojo run skills/mojo-bioinformatics/examples/fastq_stats.mojo [path.fastq]
#
# Without an argument it writes a deterministic synthetic FASTQ to a temp dir,
# keeps the ground-truth stats while generating, parses the file back with two
# buffer sizes (a tiny one forces the refill/compact/grow paths), and raises
# if any statistic differs. With a path argument it only prints stats.

from std.bit import count_trailing_zeros, pop_count
from std.memory import pack_bits, unsafe_memmove
from std.os import remove, rmdir
from std.sys import argv, simd_width_of
from std.tempfile import mkdtemp
from std.time import perf_counter_ns

comptime NL = UInt8(ord("\n"))
comptime W = simd_width_of[DType.uint8]()  # 32 on AVX2, 64 on AVX-512


def find_byte(data: Span[UInt8, _], start: Int, end: Int, needle: UInt8) -> Int:
    """Index of the first `needle` in data[start:end], or -1. SIMD memchr."""
    var p = data.unsafe_ptr()
    var splat = SIMD[DType.uint8, W](needle)
    var i = start
    while i + W <= end:
        var mask = pack_bits(p.unsafe_load[width=W](i).eq(splat))
        if mask != 0:
            return i + Int(count_trailing_zeros(mask))
        i += W
    while i < end:
        if p.unsafe_offset(i)[] == needle:
            return i
        i += 1
    return -1


struct FastqReader(Movable):
    """Owns one byte buffer; a record is four [start, end) offsets into it.

    Offsets are valid only until the next call to `next()` (the buffer is
    compacted and refilled in place), exactly like needletail's RefRecord.
    """

    var file: FileHandle
    var buf: List[UInt8]
    var pos: Int  # first unconsumed byte
    var end: Int  # one past the last valid byte
    var eof: Bool
    var line_no: Int
    # current record: header (without '@'), sequence, quality
    var h0: Int
    var h1: Int
    var s0: Int
    var s1: Int
    var q0: Int
    var q1: Int

    def __init__(out self, path: String, capacity: Int) raises:
        self.file = open(path, "r")
        self.buf = List[UInt8](length=capacity, fill=0)
        self.pos = 0
        self.end = 0
        self.eof = False
        self.line_no = 0
        self.h0 = 0
        self.h1 = 0
        self.s0 = 0
        self.s1 = 0
        self.q0 = 0
        self.q1 = 0

    def _refill(mut self) raises:
        var live = self.end - self.pos
        if self.pos > 0 and live > 0:
            # Overlapping move to the front of the buffer. Two pointers into
            # one List trip the exclusivity checker, so drop to an untracked
            # origin for this one call (the stdlib's List.insert does the same).
            var data = self.buf.unsafe_ptr().unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            unsafe_memmove(dest=data, src=data.unsafe_offset(self.pos), count=live)
        self.pos = 0
        self.end = live
        if self.end == len(self.buf):  # one record larger than the buffer
            self.buf.resize(2 * len(self.buf), 0)
        var got = self.file.read(Span(self.buf)[self.end :])
        if got == 0:
            self.eof = True
        self.end += got

    def _line_end(self, nl: Int) -> Int:
        """Strip a trailing '\r' (CRLF files)."""
        if nl > 0 and self.buf[nl - 1] == UInt8(ord("\r")):
            return nl - 1
        return nl

    def _try_parse(mut self) raises -> Bool:
        var span = Span(self.buf)
        var n1 = find_byte(span, self.pos, self.end, NL)
        if n1 < 0:
            return False
        var n2 = find_byte(span, n1 + 1, self.end, NL)
        if n2 < 0:
            return False
        var n3 = find_byte(span, n2 + 1, self.end, NL)
        if n3 < 0:
            return False
        var n4 = find_byte(span, n3 + 1, self.end, NL)
        if n4 < 0:
            return False
        if self.buf[self.pos] != UInt8(ord("@")):
            raise Error("FASTQ: expected '@' at line ", self.line_no + 1)
        if self.buf[n2 + 1] != UInt8(ord("+")):
            raise Error("FASTQ: expected '+' at line ", self.line_no + 3)
        self.h0 = self.pos + 1
        self.h1 = self._line_end(n1)
        self.s0 = n1 + 1
        self.s1 = self._line_end(n2)
        self.q0 = n3 + 1
        self.q1 = self._line_end(n4)
        if self.s1 - self.s0 != self.q1 - self.q0:
            raise Error(
                "FASTQ: sequence/quality length mismatch at line ",
                self.line_no + 2,
            )
        self.pos = n4 + 1
        self.line_no += 4
        return True

    def next(mut self) raises -> Bool:
        while True:
            if self._try_parse():
                return True
            if self.eof:
                if self.pos == self.end:
                    return False
                if self.buf[self.end - 1] != NL:
                    # Last record without a trailing newline: add one.
                    if self.end == len(self.buf):
                        self.buf.resize(len(self.buf) + 1, 0)
                    self.buf[self.end] = NL
                    self.end += 1
                    continue
                raise Error("FASTQ: truncated record at line ", self.line_no + 1)
            self._refill()


@fieldwise_init
struct Stats(Equatable, Writable):
    var reads: Int
    var bases: Int
    var a: Int
    var c: Int
    var g: Int
    var t: Int
    var n: Int
    var qual_sum: Int  # sum of Phred scores (offset 33 removed)
    var q30: Int  # bases with Phred >= 30


def zero_stats() -> Stats:
    return Stats(0, 0, 0, 0, 0, 0, 0, 0, 0)


def phred_stats(qual: Span[UInt8, _], mut stats: Stats):
    """SIMD Phred+33 sum and Q>=30 count over one quality line."""
    var p = qual.unsafe_ptr()
    var n = len(qual)
    var q30_thr = SIMD[DType.uint8, W](33 + 30)
    var acc = SIMD[DType.uint32, W](0)
    var i = 0
    while i + W <= n:
        var v = p.unsafe_load[width=W](i)
        acc += v.cast[DType.uint32]()
        stats.q30 += Int(pop_count(pack_bits(v.ge(q30_thr))))
        i += W
    var total = Int(acc.reduce_add()) - 33 * i
    while i < n:
        var q = Int(p.unsafe_offset(i)[]) - 33
        total += q
        if q >= 30:
            stats.q30 += 1
        i += 1
    stats.qual_sum += total


def fastq_stats(path: String, capacity: Int) raises -> Stats:
    var r = FastqReader(path, capacity)
    var s = zero_stats()
    var counts = List[Int](length=256, fill=0)
    while r.next():
        s.reads += 1
        s.bases += r.s1 - r.s0
        var p = r.buf.unsafe_ptr()
        for i in range(r.s0, r.s1):
            counts[Int(p.unsafe_offset(i)[])] += 1
        phred_stats(Span(r.buf)[r.q0 : r.q1], s)
    s.a = counts[ord("A")]
    s.c = counts[ord("C")]
    s.g = counts[ord("G")]
    s.t = counts[ord("T")]
    s.n = counts[ord("N")]
    return s^


def write_synthetic_fastq(
    path: String, n_reads: Int, seed: UInt64, crlf_every: Int
) raises -> Stats:
    """Deterministic xorshift64* generator; returns the ground-truth stats."""
    var state = seed
    var expected = zero_stats()
    var out = List[UInt8](capacity=n_reads * 260)
    var bases: StaticString = "ACGT"
    for r in range(n_reads):
        state ^= state >> 12
        state ^= state << 25
        state ^= state >> 27
        var x = state * 0x2545F4914F6CDD1D
        var length = 1 + Int(x % 300)  # 1..300 bp
        var crlf = crlf_every > 0 and r % crlf_every == 0
        out.append(UInt8(ord("@")))
        for ch in String("read_", r, " synthetic").as_bytes():
            out.append(ch)
        if crlf:
            out.append(UInt8(ord("\r")))
        out.append(NL)
        var quals = List[UInt8](capacity=length)
        for _ in range(length):
            state ^= state >> 12
            state ^= state << 25
            state ^= state >> 27
            var y = state * 0x2545F4914F6CDD1D
            var b: UInt8
            if (y >> 32) % 50 == 0:
                b = UInt8(ord("N"))
                expected.n += 1
            else:
                var k = Int((y >> 40) % 4)
                b = bases.as_bytes()[k]
                if k == 0:
                    expected.a += 1
                elif k == 1:
                    expected.c += 1
                elif k == 2:
                    expected.g += 1
                else:
                    expected.t += 1
            out.append(b)
            var q = Int((y >> 8) % 42)  # Phred 0..41
            expected.qual_sum += q
            if q >= 30:
                expected.q30 += 1
            quals.append(UInt8(33 + q))
        if crlf:
            out.append(UInt8(ord("\r")))
        out.append(NL)
        out.append(UInt8(ord("+")))
        if crlf:
            out.append(UInt8(ord("\r")))
        out.append(NL)
        out.extend(Span(quals))
        # Leave the very last record without a trailing newline (edge case).
        if r != n_reads - 1:
            if crlf:
                out.append(UInt8(ord("\r")))
            out.append(NL)
        expected.reads += 1
        expected.bases += length
    print("synthetic FASTQ:", n_reads, "reads,", len(out), "bytes")
    var f = open(path, "w")
    f.write_bytes(Span(out))
    f^.close()
    return expected^


def check_known_tiny(dir: String) raises:
    """Hand-verified 2-record file."""
    var path = dir + "/tiny.fastq"
    var f = open(path, "w")
    # read1: ACGTN, quals I(40) I(40) 5(20) !(0) +(10)   -> sum 110, q30 2
    # read2: GG,    quals ?(30) #(2)                    -> sum 32,  q30 1
    f.write("@read1 x\nACGTN\n+\nII5!+\n@read2\nGG\n+read2\n?#\n")
    f^.close()
    var s = fastq_stats(path, 8)  # 8-byte buffer: every record needs growth
    var want = Stats(2, 7, 1, 1, 3, 1, 1, 142, 3)
    if s != want:
        raise Error("tiny FASTQ mismatch: got ", s, " want ", want)
    remove(path)


def main() raises:
    var args = argv()
    if len(args) > 1:
        var t0 = perf_counter_ns()
        var s = fastq_stats(String(args[1]), 1 << 20)
        var dt = Float64(perf_counter_ns() - t0) / 1e9
        print(s)
        print("seconds:", dt)
        return

    var dir = mkdtemp(prefix="fastq_example")
    check_known_tiny(dir)
    print("tiny hand-verified FASTQ: OK")

    var path = dir + "/synthetic.fastq"
    var expected = write_synthetic_fastq(path, 200_000, 42, crlf_every=97)
    for cap in [4096, 1 << 20]:
        var t0 = perf_counter_ns()
        var got = fastq_stats(path, cap)
        var dt = Float64(perf_counter_ns() - t0) / 1e9
        if got != expected:
            raise Error("mismatch (buffer ", cap, "): ", got, " vs ", expected)
        print("buffer", cap, "bytes: OK,", dt, "s")
    print(expected)
    var gc = Float64(expected.g + expected.c) / Float64(expected.bases)
    print("GC fraction:", gc, " mean Phred:",
          Float64(expected.qual_sum) / Float64(expected.bases))
    remove(path)
    rmdir(dir)
