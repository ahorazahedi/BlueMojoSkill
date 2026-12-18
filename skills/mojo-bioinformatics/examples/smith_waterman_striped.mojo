# BlueMojoSkill example: Smith-Waterman (affine gaps) scalar Gotoh reference vs Farrar striped SIMD, identical scores
# Skill: mojo-bioinformatics
# Status: verified
# Verified-on: Intel i5-13400 (AVX2), Mojo 1.4.0.dev2026121718
# Requires: cpu
# Run: pixi run mojo run skills/mojo-bioinformatics/examples/smith_waterman_striped.mojo
#
# Score-only local alignment of DNA. Scoring: match +2, mismatch -3,
# a gap of length k costs GAP_OPEN + (k - 1) * GAP_EXTEND (SSW/parasail
# convention). Raises if any SIMD score differs from the scalar reference.

from std.math import ceildiv, max
from std.time import perf_counter_ns

comptime MATCH = 2
comptime MISMATCH = -3
comptime GAP_OPEN = 5
comptime GAP_EXTEND = 2
comptime V = 16  # int16 lanes: 16 x 16 bit = one 256-bit AVX2 register
comptime Vec = SIMD[DType.int16, V]
comptime NEG_INF = Int16(-16384)  # "minus infinity" with headroom: no wrap


@inline(.always)
def shift_in_neg_inf(v: Vec) -> Vec:
    """Lane k -> lane k+1; lane 0 gets -inf (no vertical gap enters row 0)."""
    var r = v.shift_right[1]()
    r[0] = NEG_INF
    return r


@inline(.always)
def code(c: UInt8) -> Int:
    """2-bit DNA code, case-insensitive: A=0 C=1 T=2 G=3 ((c >> 1) & 3)."""
    return Int((c >> 1) & 3)


def score(a: UInt8, b: UInt8) -> Int:
    return MATCH if code(a) == code(b) else MISMATCH


# --------------------------------------------------------------------------
# Scalar reference: Gotoh affine-gap local alignment, O(n) memory.
# H = best score ending at (i, j); E = ending with a gap in the query
# (horizontal); F = ending with a gap in the database (vertical).
# --------------------------------------------------------------------------
def sw_scalar(query: Span[UInt8, _], db: Span[UInt8, _]) -> Int:
    var m = len(query)
    var h = List[Int](length=m + 1, fill=0)  # H of previous column
    var e = List[Int](length=m + 1, fill=0)
    var best = 0
    for j in range(len(db)):
        var diag = 0  # H[i-1][j-1]
        var f = 0
        var h_up = 0  # H[i-1][j]
        for i in range(1, m + 1):
            e[i] = max(e[i] - GAP_EXTEND, h[i] - GAP_OPEN)
            f = max(f - GAP_EXTEND, h_up - GAP_OPEN)
            var hv = max(0, max(diag + score(query[i - 1], db[j]), max(e[i], f)))
            diag = h[i]
            h[i] = hv
            h_up = hv
            best = max(best, hv)
    return best


# --------------------------------------------------------------------------
# Farrar (2007) striped SIMD. Query position q lives in segment q % seg_len,
# lane q // seg_len, so the vertical dependency inside one column runs along
# segments and only wraps between lanes once per column. The "lazy F" loop
# repairs the few cells where a vertical gap crosses a lane boundary.
# --------------------------------------------------------------------------
struct StripedProfile(Movable):
    var seg_len: Int
    var profile: List[Vec]  # [4 * seg_len]: profile[c * seg_len + s]

    def __init__(out self, query: Span[UInt8, _]):
        var m = len(query)
        self.seg_len = ceildiv(m, V)
        self.profile = List[Vec](length=4 * self.seg_len, fill=Vec(0))
        for c in range(4):
            for s in range(self.seg_len):
                var v = Vec(MISMATCH)  # padding (q >= m) never beats a real cell
                for lane in range(V):
                    var q = lane * self.seg_len + s
                    if q < m:
                        v[lane] = Int16(MATCH if code(query[q]) == c else MISMATCH)
                self.profile[c * self.seg_len + s] = v


def sw_striped(prof: StripedProfile, db: Span[UInt8, _]) -> Int:
    var seg_len = prof.seg_len
    var gap_o = Vec(GAP_OPEN)
    var gap_e = Vec(GAP_EXTEND)
    var zero = Vec(0)
    var h_store = List[Vec](length=seg_len, fill=zero)
    var h_load = List[Vec](length=seg_len, fill=zero)
    var e = List[Vec](length=seg_len, fill=zero)
    var v_max = zero

    for j in range(len(db)):
        var base = code(db[j]) * seg_len
        # F must start at -inf, not 0: in signed arithmetic 0 is a real score
        # and would keep the lazy-F loop below spinning forever.
        var v_f = Vec(NEG_INF)
        # H[q-1][j-1] for segment 0 = last segment of the previous column,
        # moved up one lane (lane 0 gets the boundary value 0).
        var v_h = h_store[seg_len - 1].shift_right[1]()
        var tmp = h_load^
        h_load = h_store^
        h_store = tmp^

        for s in range(seg_len):
            v_h = v_h + prof.profile[base + s]
            v_h = max(v_h, e[s])
            v_h = max(v_h, v_f)
            v_h = max(v_h, zero)
            v_max = max(v_max, v_h)
            h_store[s] = v_h
            var h_gap = v_h - gap_o
            e[s] = max(e[s] - gap_e, h_gap)
            v_f = max(v_f - gap_e, h_gap)
            v_h = h_load[s]

        # Lazy F: carry F across the lane boundary until it can no longer
        # improve any H. At most V passes over the column.
        v_f = shift_in_neg_inf(v_f)
        var s = 0
        while v_f.gt(h_store[s] - gap_o).reduce_or():
            var hv = max(h_store[s], v_f)
            h_store[s] = hv
            # Keep E exact: SSW skips this update (it forbids a deletion
            # directly followed by an insertion); we keep it so the score
            # equals full Gotoh for any scoring scheme.
            e[s] = max(e[s], hv - gap_o)
            v_f = v_f - gap_e
            s += 1
            if s == seg_len:
                s = 0
                v_f = shift_in_neg_inf(v_f)
    return Int(v_max.reduce_max())


# --------------------------------------------------------------------------
# Test data
# --------------------------------------------------------------------------
struct Rng(Movable):
    var state: UInt64

    def __init__(out self, seed: UInt64):
        self.state = seed

    def next(mut self) -> UInt64:  # xorshift64*
        self.state ^= self.state >> 12
        self.state ^= self.state << 25
        self.state ^= self.state >> 27
        return self.state * 0x2545F4914F6CDD1D

    def below(mut self, n: Int) -> Int:
        return Int((self.next() >> 33) % UInt64(n))


def random_dna(mut rng: Rng, n: Int) -> List[UInt8]:
    var alphabet: StaticString = "ACGT"
    var out = List[UInt8](capacity=n)
    for _ in range(n):
        out.append(alphabet.as_bytes()[rng.below(4)])
    return out^


def mutate(mut rng: Rng, src: List[UInt8]) -> List[UInt8]:
    """~10% substitutions, ~3% insertions, ~3% deletions (exercises gaps)."""
    var alphabet: StaticString = "ACGT"
    var out = List[UInt8](capacity=len(src) + 16)
    for i in range(len(src)):
        var r = rng.below(100)
        if r < 3:
            continue  # deletion
        if r < 6:
            out.append(alphabet.as_bytes()[rng.below(4)])  # insertion
            out.append(src[i])
        elif r < 16:
            out.append(alphabet.as_bytes()[rng.below(4)])  # substitution
        else:
            out.append(src[i])
    return out^


def check_case(query: StaticString, db: StaticString, want: Int) raises:
    var q = query.as_bytes()
    var d = db.as_bytes()
    var got_scalar = sw_scalar(q, d)
    var got_simd = sw_striped(StripedProfile(q), d)
    if got_scalar != want or got_simd != want:
        raise Error(
            "hand case ", query, "/", db, ": scalar=", got_scalar,
            " simd=", got_simd, " want=", want,
        )


def main() raises:
    # shift_right[1] must move lane k to lane k+1 and zero lane 0.
    var probe = SIMD[DType.int16, 4](1, 2, 3, 4).shift_right[1]()
    if probe != SIMD[DType.int16, 4](0, 1, 2, 3):
        raise Error("unexpected shift_right semantics: ", probe)

    # Hand-verified: 4 matches = 8; ACGT-ACG = 7 matches - one gap = 9.
    check_case("ACGT", "ACGT", 8)
    check_case("ACGTTACG", "ACGTACG", 9)
    check_case("AAAA", "CCCC", 0)
    check_case("acgt", "ACGT", 8)  # 2-bit code is case-insensitive
    print("hand-verified cases: OK")

    var rng = Rng(7)
    var cells = 0
    var t_scalar = 0
    var t_simd = 0
    var n_pairs = 300
    for k in range(n_pairs):
        var q = random_dna(rng, 1 + rng.below(400))
        var d: List[UInt8]
        if k % 2 == 0:
            d = mutate(rng, q)  # related: long gapped alignments
            d.extend(Span(random_dna(rng, rng.below(600))))
        else:
            d = random_dna(rng, 1 + rng.below(1000))  # unrelated
        var t0 = perf_counter_ns()
        var a = sw_scalar(Span(q), Span(d))
        var t1 = perf_counter_ns()
        var b = sw_striped(StripedProfile(Span(q)), Span(d))
        var t2 = perf_counter_ns()
        if a != b:
            raise Error("pair ", k, ": scalar ", a, " != striped ", b)
        t_scalar += t1 - t0
        t_simd += t2 - t1
        cells += len(q) * len(d)
    print(n_pairs, "random pairs: scalar == striped for every pair")
    print(
        "cells:", cells,
        " scalar GCUPS:", Float64(cells) / Float64(t_scalar),
        " striped GCUPS:", Float64(cells) / Float64(t_simd),
    )
