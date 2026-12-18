# BlueMojoSkill example: naive vs loop-reordered vs cache-blocked + register-tiled + parallel matmul
# Skill: mojo-cpu-optimization
# Status: verified
# Verified-on: Intel i5-13400 (AVX2, 6P+4E), Mojo 1.4.0.dev2026121718
# Requires: cpu
# Run: pixi run mojo run skills/mojo-cpu-optimization/examples/matmul_blocked.mojo
#
# C[M,N] = A[M,K] @ B[K,N], row-major float32. `parallelize` lives in the MAX
# package (`max.algorithm`), not in `std.algorithm`.

from std.benchmark import run, keep
from std.sys import simd_width_of
from std.time import perf_counter_ns
from max.algorithm import parallelize

comptime dtype = DType.float32
comptime W = simd_width_of[dtype]()
comptime MR = 4  # register tile rows    } 4 x 3 vectors = 12 accumulators,
comptime NR = 3 * W  # register tile cols } +3 B vectors +1 broadcast = 16 ymm
comptime KC = 256  # K block: MR x KC A panel + KC x NR B panel stay in L1/L2


def matmul_naive(
    mut c: List[Float32],
    a: List[Float32],
    b: List[Float32],
    m: Int,
    n: Int,
    k: Int,
):
    """Textbook i-j-k: inner loop walks B down a column (stride n) -> cache misses.
    """
    for i in range(m):
        for j in range(n):
            var s = Float32(0)
            for p in range(k):
                s += a[i * k + p] * b[p * n + j]
            c[i * n + j] = s


def matmul_ikj(
    mut c: List[Float32],
    a: List[Float32],
    b: List[Float32],
    m: Int,
    n: Int,
    k: Int,
):
    """Same work, i-k-j order: inner loop is unit-stride over B and C rows, so it vectorizes.
    """
    var ap = a.unsafe_ptr()
    var bp = b.unsafe_ptr()
    var cp = c.unsafe_ptr()
    for i in range(m):
        for j in range(n):
            cp.unsafe_store(i * n + j, Float32(0))
        for p in range(k):
            var aval = SIMD[dtype, W](ap.unsafe_load(i * k + p))
            var j = 0
            while j + W <= n:
                var cv = cp.unsafe_load[width=W](i * n + j)
                cp.unsafe_store(
                    i * n + j, bp.unsafe_load[width=W](p * n + j).fma(aval, cv)
                )
                j += W
            while j < n:
                cp.unsafe_store(
                    i * n + j,
                    cp.unsafe_load(i * n + j)
                    + ap.unsafe_load(i * k + p) * bp.unsafe_load(p * n + j),
                )
                j += 1


def matmul_tiled_parallel(
    mut c: List[Float32],
    a: List[Float32],
    b: List[Float32],
    m: Int,
    n: Int,
    k: Int,
):
    """K-blocked, MR x NR register-tiled micro-kernel, rows of tiles spread over threads.

    Requires m % MR == 0 and n % NR == 0 (real kernels add edge handling / packing).
    """
    var ap = a.unsafe_ptr()
    var bp = b.unsafe_ptr()
    var cp = c.unsafe_ptr()
    for i in range(m * n):
        cp.unsafe_store(i, Float32(0))

    def row_tile(t: Int) {imm ap, imm bp, imm cp, imm n, imm k}:
        var i0 = t * MR
        for p0 in range(0, k, KC):
            var pend = min(p0 + KC, k)
            for j0 in range(0, n, NR):
                # 12 accumulators live in registers for the whole K block.
                var acc = Array[SIMD[dtype, W], MR * 3](fill=SIMD[dtype, W](0))
                for p in range(p0, pend):
                    var b0 = bp.unsafe_load[width=W](p * n + j0)
                    var b1 = bp.unsafe_load[width=W](p * n + j0 + W)
                    var b2 = bp.unsafe_load[width=W](p * n + j0 + 2 * W)
                    comptime for r in range(MR):
                        var av = SIMD[dtype, W](
                            ap.unsafe_load((i0 + r) * k + p)
                        )
                        acc[r * 3 + 0] = b0.fma(av, acc[r * 3 + 0])
                        acc[r * 3 + 1] = b1.fma(av, acc[r * 3 + 1])
                        acc[r * 3 + 2] = b2.fma(av, acc[r * 3 + 2])
                comptime for r in range(MR):
                    comptime for q in range(3):
                        var off = (i0 + r) * n + j0 + q * W
                        cp.unsafe_store(
                            off, cp.unsafe_load[width=W](off) + acc[r * 3 + q]
                        )

    parallelize(row_tile, m // MR)


def check(got: List[Float32], expected: List[Float32], name: String) raises:
    for i in range(len(got)):
        var tol = 1e-4 * abs(expected[i]) + 1e-3
        if abs(got[i] - expected[i]) > tol:
            raise Error(t"{name}: mismatch at {i}: {got[i]} vs {expected[i]}")


def main() raises:
    comptime M = 480  # multiples of MR and NR (=24 on AVX2)
    comptime N = 480
    comptime K = 480
    comptime assert M % MR == 0 and N % NR == 0, "tile sizes must divide M, N"
    var a = List[Float32](
        length=M * K, fill_with=lambda i: Float32((i * 7) % 13) * 0.1 - 0.6
    )
    var b = List[Float32](
        length=K * N, fill_with=lambda i: Float32((i * 3) % 11) * 0.1 - 0.5
    )
    var c_ref = List[Float32](length=M * N, fill=Float32(0))
    var c = List[Float32](length=M * N, fill=Float32(0))

    # Correctness: every variant against the naive reference.
    var t0 = perf_counter_ns()
    matmul_naive(c_ref, a, b, M, N, K)
    var naive_ns = Float64(perf_counter_ns() - t0)
    matmul_ikj(c, a, b, M, N, K)
    check(c, c_ref, "ikj")
    matmul_tiled_parallel(c, a, b, M, N, K)
    check(c, c_ref, "tiled_parallel")
    print("correctness OK", M, "x", N, "x", K)

    def bench_ikj() raises {mut c, imm a, imm b}:
        matmul_ikj(c, a, b, M, N, K)
        keep(c.unsafe_ptr())

    def bench_tiled() raises {mut c, imm a, imm b}:
        matmul_tiled_parallel(c, a, b, M, N, K)
        keep(c.unsafe_ptr())

    var flops = 2.0 * Float64(M) * Float64(N) * Float64(K)
    var t_ikj = run(bench_ikj, min_runtime_secs=0.3, max_runtime_secs=1).mean(
        "ns"
    )
    var t_tiled = run(
        bench_tiled, min_runtime_secs=0.3, max_runtime_secs=1
    ).mean("ns")
    print(
        "naive ijk (1 run)   :",
        naive_ns / 1e6,
        "ms ",
        flops / naive_ns,
        "GFLOP/s",
    )
    print("ikj vectorized      :", t_ikj / 1e6, "ms ", flops / t_ikj, "GFLOP/s")
    print(
        "tiled + parallelize :",
        t_tiled / 1e6,
        "ms ",
        flops / t_tiled,
        "GFLOP/s",
    )
