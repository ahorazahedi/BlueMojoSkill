# BlueMojoSkill example: Kahan/Neumaier/pairwise sums, Welford variance, stable logsumexp, deterministic parallel sum
# Skill: mojo-numerical-computing
# Status: verified
# Verified-on: Intel i5-13400 (AVX2), Mojo 1.4.0.dev2026121718
# Requires: cpu
# Run: pixi run mojo run skills/mojo-numerical-computing/examples/stable_reductions.mojo

from std.math import exp, log, isnan, inf, nan, sqrt
from std.benchmark import black_box
from std.random import Random
from max.algorithm import parallelize


# ---------------------------------------------------------------- summation
def naive_sum(x: List[Float32]) -> Float32:
    var s = Float32(0)
    for v in x:
        s += v
    return s


def neumaier_sum(x: List[Float32]) -> Float32:
    """Kahan-Babuska (Neumaier): also correct when |v| > |s|."""
    var s = Float32(0)
    var c = Float32(0)  # running compensation
    for v in x:
        var t = s + v
        if abs(s) >= abs(v):
            c += (s - t) + v
        else:
            c += (v - t) + s
        s = t
    return s + c


def pairwise_sum(x: List[Float32], lo: Int, hi: Int) -> Float32:
    """Error grows O(log n) instead of O(n); the base case is a plain loop."""
    if hi - lo <= 128:
        var s = Float32(0)
        for i in range(lo, hi):
            s += x[i]
        return s
    var mid = lo + (hi - lo) // 2
    return pairwise_sum(x, lo, mid) + pairwise_sum(x, mid, hi)


def ref_sum(x: List[Float32]) -> Float64:
    var s = Float64(0)
    var c = Float64(0)
    for v in x:  # Neumaier in float64: reference
        var vv = Float64(v)
        var t = s + vv
        c += ((s - t) + vv) if abs(s) >= abs(vv) else ((vv - t) + s)
        s = t
    return s + c


# ----------------------------------------------------------------- variance
@fieldwise_init
struct Welford(Copyable):
    var n: Int
    var mean: Float64
    var m2: Float64

    def update(mut self, x: Float64):
        self.n += 1
        var d = x - self.mean
        self.mean += d / Float64(self.n)
        self.m2 += d * (x - self.mean)

    def merge(mut self, other: Welford):
        """Chan et al. parallel combine: lets per-thread partials be reduced."""
        if other.n == 0:
            return
        var n = self.n + other.n
        var d = other.mean - self.mean
        self.mean += d * Float64(other.n) / Float64(n)
        self.m2 += other.m2 + d * d * Float64(self.n) * Float64(
            other.n
        ) / Float64(n)
        self.n = n

    def variance(self) -> Float64:  # population variance
        return self.m2 / Float64(self.n)


def naive_variance(x: List[Float64]) -> Float64:
    var s = Float64(0)
    var s2 = Float64(0)
    for v in x:
        s += v
        s2 += v * v
    var n = Float64(len(x))
    return s2 / n - (s / n) * (s / n)  # catastrophic cancellation


# --------------------------------------------------------------- logsumexp
def logsumexp_naive(x: List[Float32]) -> Float32:
    var s = Float32(0)
    for v in x:
        s += exp(v)
    return log(s)


def logsumexp_stable(x: List[Float32]) -> Float32:
    var m = -inf[DType.float32]()
    for v in x:
        if isnan(v):  # std.math.exp(NaN) returns +inf, so propagate NaN by hand
            return nan[DType.float32]()
        m = max(m, v)
    if m == -inf[DType.float32]():
        return m  # all -inf (empty mass)
    var s = Float32(0)
    for v in x:
        s += exp(v - m)
    return m + log(s)


# ----------------------------------------------- deterministic parallel sum
def parallel_sum_deterministic(x: List[Float32]) -> Float64:
    """Fixed chunking -> same partials and same combine order on every run,
    independent of thread count or scheduling."""
    comptime CHUNK = 4096
    var nchunks = (len(x) + CHUNK - 1) // CHUNK
    var partial = List[Float64](length=nchunks, fill=0.0)  # one slot per chunk
    var xp = x.unsafe_ptr()
    var pp = partial.unsafe_ptr()
    var n = len(x)

    def chunk(c: Int) {imm xp, imm pp, imm n}:
        var s = Float64(0)  # local accumulator: no false sharing in the loop
        for i in range(c * CHUNK, min((c + 1) * CHUNK, n)):
            s += Float64(xp.unsafe_load(i))
        pp.unsafe_store(c, s)

    parallelize(chunk, nchunks)
    var total = Float64(0)
    for p in partial:  # serial, fixed-order combine
        total += p
    return total


def main() raises:
    comptime N = 1_000_000
    var rng = Random(seed=42)
    var x = List[Float32](capacity=N)
    while len(x) < N:
        var u = rng.step_uniform()
        for k in range(4):
            x.append(u[k] + 0.1)  # all positive, mean ~0.6

    # 1. summation error (relative to float64 Neumaier reference)
    var r = ref_sum(x)
    var e_naive = abs(Float64(naive_sum(x)) - r) / r
    var e_pair = abs(Float64(pairwise_sum(x, 0, N)) - r) / r
    var e_neu = abs(Float64(neumaier_sum(x)) - r) / r
    print("rel err  naive:", e_naive, " pairwise:", e_pair, " neumaier:", e_neu)
    if not (e_neu < 1e-7 and e_pair < 1e-6 and e_naive > 10 * e_neu):
        raise Error("summation accuracy ordering not as expected")
    # The compiler must not reassociate the compensation away:
    var cancel: List[Float32] = [1.0e8, 1.0, -1.0e8]
    if neumaier_sum(cancel) != 1.0 or naive_sum(cancel) != 0.0:
        raise Error("compensated sum was optimized away")

    # 2. variance of small spread on a large offset
    var y = List[Float64](capacity=10_000)
    for i in range(10_000):
        y.append(
            1.0e9 + Float64(i % 4) * 0.25
        )  # values 1e9 + {0, .25, .5, .75}
    comptime true_var = 0.078125  # var of {0,.25,.5,.75}
    var w = Welford(0, 0.0, 0.0)
    for v in y:
        w.update(v)
    # merge check: two halves combined equals one pass
    var wa = Welford(0, 0.0, 0.0)
    var wb = Welford(0, 0.0, 0.0)
    for i in range(len(y)):
        if i < 3000:
            wa.update(y[i])
        else:
            wb.update(y[i])
    wa.merge(wb)
    var nv = naive_variance(y)
    print(
        "variance true:",
        true_var,
        " welford:",
        w.variance(),
        " merged:",
        wa.variance(),
        " naive:",
        nv,
    )
    if (
        abs(w.variance() - true_var) > 1e-6
        or abs(wa.variance() - true_var) > 1e-6
    ):
        raise Error("Welford variance wrong")
    if abs(nv - true_var) < 1e-3:
        raise Error("expected naive variance to fail at offset 1e9")

    # 3. logsumexp
    var big: List[Float32] = [1000.0, 1000.0, 999.0]
    var lse = logsumexp_stable(big)
    var expect = Float32(1000.0) + log(Float32(2.0) + exp(Float32(-1.0)))
    print("logsumexp stable:", lse, " naive:", logsumexp_naive(big))
    if abs(lse - expect) > 1e-4 or logsumexp_naive(big) != inf[DType.float32]():
        raise Error("logsumexp check failed")
    var with_nan: List[Float32] = [1.0, black_box(nan[DType.float32]())]
    print(
        "exp(NaN) =",
        exp(black_box(nan[DType.float32]())),
        " guarded lse(NaN) =",
        logsumexp_stable(with_nan),
    )
    if not isnan(logsumexp_stable(with_nan)):
        raise Error("NaN not propagated")

    # 4. deterministic parallel reduction: bitwise identical across repeats
    var p1 = parallel_sum_deterministic(x)
    for _ in range(5):
        if parallel_sum_deterministic(x) != p1:
            raise Error("parallel sum not reproducible")
    print("parallel deterministic sum:", p1, " rel err:", abs(p1 - r) / r)
    if abs(p1 - r) / r > 1e-12:
        raise Error("parallel sum inaccurate")
    print("all checks passed")
