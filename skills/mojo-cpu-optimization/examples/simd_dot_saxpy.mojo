# BlueMojoSkill example: vectorized SAXPY and dot product with 1 vs 4 SIMD accumulators
# Skill: mojo-cpu-optimization
# Status: verified
# Verified-on: Intel i5-13400 (AVX2, 6P+4E), Mojo 1.4.0.dev2026121718
# Requires: cpu
# Run: pixi run mojo run skills/mojo-cpu-optimization/examples/simd_dot_saxpy.mojo

from std.algorithm import vectorize
from std.benchmark import run, keep
from std.sys import simd_width_of

comptime dtype = DType.float32
comptime W = simd_width_of[dtype]()  # 8 on AVX2, 16 on AVX-512
comptime N = 1 << 16  # 2 x 256 KiB: stays in L2, so we time compute, not DRAM


def saxpy(a: Float32, x: List[Float32], mut y: List[Float32]):
    """Computes y = a*x + y with std.algorithm.vectorize (tail runs at width 1).
    """
    var xp = x.unsafe_ptr()
    var yp = y.unsafe_ptr()

    def body[width: Int](i: Int) {imm xp, imm yp, imm a}:
        var v = xp.unsafe_load[width=width](i) * a + yp.unsafe_load[
            width=width
        ](i)
        yp.unsafe_store(i, v)

    vectorize[W](len(y), body)


def dot_1acc(x: List[Float32], y: List[Float32]) -> Float32:
    """One vector accumulator: every FMA waits on the previous one."""
    var xp = x.unsafe_ptr()
    var yp = y.unsafe_ptr()
    var n = len(x)
    var acc = SIMD[dtype, W](0)
    var i = 0
    while i + W <= n:
        acc = xp.unsafe_load[width=W](i).fma(yp.unsafe_load[width=W](i), acc)
        i += W
    var s = acc.reduce_add()
    while i < n:
        s += xp.unsafe_load(i) * yp.unsafe_load(i)
        i += 1
    return s


def dot_4acc(x: List[Float32], y: List[Float32]) -> Float32:
    """Four independent accumulators hide FMA latency (4 cycles, 2/cycle)."""
    comptime U = 4
    var xp = x.unsafe_ptr()
    var yp = y.unsafe_ptr()
    var n = len(x)
    var acc = Array[SIMD[dtype, W], U](fill=SIMD[dtype, W](0))
    var i = 0
    while i + U * W <= n:
        comptime for u in range(U):
            acc[u] = xp.unsafe_load[width=W](i + u * W).fma(
                yp.unsafe_load[width=W](i + u * W), acc[u]
            )
        i += U * W
    var total = SIMD[dtype, W](0)
    comptime for u in range(U):
        total += acc[u]
    while i + W <= n:
        total = xp.unsafe_load[width=W](i).fma(
            yp.unsafe_load[width=W](i), total
        )
        i += W
    var s = total.reduce_add()
    while i < n:
        s += xp.unsafe_load(i) * yp.unsafe_load(i)
        i += 1
    return s


def dot_ref(x: List[Float32], y: List[Float32]) -> Float64:
    var s = Float64(0)
    for i in range(len(x)):
        s += Float64(x[i]) * Float64(y[i])
    return s


def main() raises:
    # Odd length on purpose so tail code runs in the correctness check.
    comptime n_check = 1000 * W + 13
    var x = List[Float32](
        length=n_check, fill_with=lambda i: Float32(i % 7) * 0.25
    )
    var y = List[Float32](
        length=n_check, fill_with=lambda i: Float32(i % 5) - 2.0
    )

    # --- correctness first ---
    var y2 = y.copy()
    saxpy(2.0, x, y2)
    for i in range(n_check):
        if y2[i] != 2.0 * x[i] + y[i]:
            raise Error(t"saxpy mismatch at {i}: {y2[i]}")
    var ref_val = dot_ref(x, y)
    for got in [Float64(dot_1acc(x, y)), Float64(dot_4acc(x, y))]:
        if abs(got - ref_val) > 1e-5 * abs(ref_val) + 1e-3:
            raise Error(t"dot mismatch: {got} vs {ref_val}")
    print("correctness OK (n =", n_check, ", W =", W, ")")

    # --- then timing (L2-resident) ---
    var a = List[Float32](length=N, fill_with=lambda i: Float32(i % 3))
    var b = List[Float32](length=N, fill=Float32(0.5))
    var c = b.copy()

    def bench_saxpy() raises {mut c, imm a}:
        saxpy(1.0001, a, c)
        keep(c.unsafe_ptr())

    def bench_dot1() raises {imm a, imm b}:
        var r = dot_1acc(a, b)
        keep(r)

    def bench_dot4() raises {imm a, imm b}:
        var r = dot_4acc(a, b)
        keep(r)

    var t_saxpy = run(
        bench_saxpy, min_runtime_secs=0.2, max_runtime_secs=0.5
    ).mean("ns")
    var t1 = run(bench_dot1, min_runtime_secs=0.2, max_runtime_secs=0.5).mean(
        "ns"
    )
    var t4 = run(bench_dot4, min_runtime_secs=0.2, max_runtime_secs=0.5).mean(
        "ns"
    )
    var flops = 2.0 * Float64(N)
    print("saxpy     :", t_saxpy, "ns  ", flops / t_saxpy, "GFLOP/s")
    print("dot 1 acc :", t1, "ns  ", flops / t1, "GFLOP/s")
    print("dot 4 acc :", t4, "ns  ", flops / t4, "GFLOP/s")
    print("speedup 4acc/1acc:", t1 / t4)
