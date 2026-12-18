# BlueMojoSkill example: SGEMM -- naive vs shared-memory tiled vs shared + register-tiled (4x4 per thread)
# Skill: mojo-gpu-optimization
# Status: verified
# Verified-on: NVIDIA RTX 3090 (sm_86), Mojo 1.4.0.dev2026121718
# Requires: gpu
# Run: pixi run mojo run skills/mojo-gpu-optimization/examples/matmul_tiling.mojo
#
# FP32 CUDA-core math only (no tensor cores). Each variant is checked on 4096
# sampled outputs against a float64 CPU dot product, then timed.
# Throughput = 2 * M * N * K flops / mean kernel time.

from std.benchmark import Bench, BenchConfig, Bencher, BenchId, BenchMetric
from std.benchmark import ThroughputMeasure
from std.random import rand, random_ui64, seed
from std.sys import has_accelerator
from max.benchmark import bencher_iter_custom
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from layout import ImmTileTensor, MutTileTensor, TileTensor, row_major
from layout import stack_allocation

comptime dtype = DType.float32
comptime S = 2048
comptime M = S
comptime N = S
comptime K = S
comptime a_layout = row_major[M, K]()
comptime b_layout = row_major[K, N]()
comptime c_layout = row_major[M, N]()
comptime A_T = ImmTileTensor[dtype, type_of(a_layout), ImmUntrackedOrigin]
comptime B_T = ImmTileTensor[dtype, type_of(b_layout), ImmUntrackedOrigin]
comptime C_T = MutTileTensor[dtype, type_of(c_layout), MutUntrackedOrigin]
comptime Sc = Scalar[dtype]


# v0: one thread per output, K loads of A and K loads of B from global memory.
def mm_naive(a: A_T, b: B_T, c: C_T):
    comptime assert a.flat_rank == 2 and b.flat_rank == 2 and c.flat_rank == 2
    var row = block_idx.y * 16 + thread_idx.y
    var col = block_idx.x * 16 + thread_idx.x
    var acc: Sc = 0
    for k in range(K):
        acc += rebind[Sc](a[row, k]) * rebind[Sc](b[k, col])
    c[row, col] = acc


# v1: 32x32 tiles staged in shared memory; each global element is loaded
# once per tile instead of once per output. Still 2 smem loads per FMA.
comptime T1 = 32


def mm_smem(a: A_T, b: B_T, c: C_T):
    comptime assert a.flat_rank == 2 and b.flat_rank == 2 and c.flat_rank == 2
    var sa = stack_allocation[dtype, address_space=AddressSpace.shared](
        row_major[T1, T1]()
    )
    var sb = stack_allocation[dtype, address_space=AddressSpace.shared](
        row_major[T1, T1]()
    )
    comptime assert sa.flat_rank == 2 and sb.flat_rank == 2
    var tx = thread_idx.x
    var ty = thread_idx.y
    var row = block_idx.y * T1 + ty
    var col = block_idx.x * T1 + tx
    var acc: Sc = 0
    for kt in range(0, K, T1):
        sa[ty, tx] = rebind[sa.ElementType](a[row, kt + tx])
        sb[ty, tx] = rebind[sb.ElementType](b[kt + ty, col])
        barrier()
        comptime for k in range(T1):
            acc += rebind[Sc](sa[ty, k]) * rebind[Sc](sb[k, tx])
        barrier()
    c[row, col] = acc


# v2: 64x64 block tile, BK = 8, 256 threads, each thread owns a TM x TN = 4x4
# register tile. Per k step a thread loads 4 + 4 values from smem and does 16
# FMAs (vs 2 loads per FMA in v1): arithmetic intensity moves into registers.
comptime BM = 64
comptime BN = 64
comptime BK = 8
comptime TM = 4
comptime TN = 4
comptime NT = (BM // TM) * (BN // TN)  # 256 threads


def mm_regtile(a: A_T, b: B_T, c: C_T):
    comptime assert a.flat_rank == 2 and b.flat_rank == 2 and c.flat_rank == 2
    var sa = stack_allocation[dtype, address_space=AddressSpace.shared](
        row_major[BK, BM]()  # A tile stored transposed: sa[k, m]
    )
    var sb = stack_allocation[dtype, address_space=AddressSpace.shared](
        row_major[BK, BN]()
    )
    comptime assert sa.flat_rank == 2 and sb.flat_rank == 2
    var tid = thread_idx.x
    var trow = tid // (BN // TN)  # 0..15
    var tcol = tid % (BN // TN)  # 0..15
    var m0 = block_idx.y * BM
    var n0 = block_idx.x * BN
    var acc = stack_allocation[dtype](row_major[TM, TN]()).fill(0)
    comptime assert acc.flat_rank == 2
    var ra = SIMD[dtype, TM](0)
    var rb = SIMD[dtype, TN](0)
    for kt in range(0, K, BK):
        # 512 elements of A and of B per tile -> 2 each per thread. A reads
        # walk k fastest (coalescing is partial: rows of 8 floats); B reads
        # walk n fastest (fully coalesced).
        comptime for r in range(2):
            var ia = tid + r * NT
            var am = ia // BK
            var ak = ia % BK
            sa[ak, am] = rebind[sa.ElementType](a[m0 + am, kt + ak])
            var bk = ia // BN
            var bn = ia % BN
            sb[bk, bn] = rebind[sb.ElementType](b[kt + bk, n0 + bn])
        barrier()
        comptime for k in range(BK):
            comptime for i in range(TM):
                ra[i] = rebind[Sc](sa[k, trow * TM + i])
            comptime for j in range(TN):
                rb[j] = rebind[Sc](sb[k, tcol * TN + j])
            comptime for i in range(TM):
                comptime for j in range(TN):
                    acc[i, j] = acc[i, j] + rebind[acc.ElementType](ra[i] * rb[j])
        barrier()
    comptime for i in range(TM):
        comptime for j in range(TN):
            c[m0 + trow * TM + i, n0 + tcol * TN + j] = rebind[c.ElementType](
                acc[i, j]
            )


def main() raises:
    comptime assert has_accelerator(), "requires a GPU"
    comptime assert S % BM == 0 and S % T1 == 0
    var ctx = DeviceContext()
    var ha = ctx.enqueue_create_host_buffer[dtype](M * K)
    var hb = ctx.enqueue_create_host_buffer[dtype](K * N)
    var hc = ctx.enqueue_create_host_buffer[dtype](M * N)
    ctx.synchronize()
    seed(7)
    rand(ha.unsafe_ptr(), M * K)
    rand(hb.unsafe_ptr(), K * N)
    var da = ctx.enqueue_create_buffer[dtype](M * K)
    var db = ctx.enqueue_create_buffer[dtype](K * N)
    var dc = ctx.enqueue_create_buffer[dtype](M * N)
    ctx.enqueue_copy(da, ha)
    ctx.enqueue_copy(db, hb)
    var a = TileTensor(da, a_layout).as_imm()
    var b = TileTensor(db, b_layout).as_imm()
    var c = TileTensor(dc, c_layout)

    var names: List[String] = ["naive_16x16", "smem_32x32", "smem_reg_64x64_4x4"]

    @inline(.always)
    def launch(ctx: DeviceContext[], v: Int) raises {imm}:
        if v == 0:
            ctx.enqueue_function[mm_naive](
                a, b, c, grid_dim=(N // 16, M // 16), block_dim=(16, 16)
            )
        elif v == 1:
            ctx.enqueue_function[mm_smem](
                a, b, c, grid_dim=(N // T1, M // T1), block_dim=(T1, T1)
            )
        else:
            ctx.enqueue_function[mm_regtile](
                a, b, c, grid_dim=(N // BN, M // BM), block_dim=NT
            )

    # Correctness: 4096 sampled outputs vs float64 CPU dot products.
    for v in range(3):
        dc.enqueue_fill(0)
        launch(ctx, v)
        ctx.enqueue_copy(hc, dc)
        ctx.synchronize()
        seed(123)
        for _ in range(4096):
            var i = Int(random_ui64(0, M - 1))
            var j = Int(random_ui64(0, N - 1))
            var expect: Float64 = 0
            for k in range(K):
                expect += Float64(ha[i * K + k]) * Float64(hb[k * N + j])
            var got = Float64(hc[i * N + j])
            if abs(got - expect) > 1e-4 * abs(expect):
                raise Error(t"{names[v]}: C[{i},{j}] = {got}, expected {expect}")
        print(t"  {names[v]}: 4096 sampled outputs match (rtol 1e-4)")

    var bench = Bench(BenchConfig(max_iters=100, num_warmup_iters=3))
    for v in range(3):

        @inline(.always)
        def bench_fn(mut b: Bencher) raises {imm}:
            @inline(.always)
            def run(ctx: DeviceContext[]) raises {imm}:
                launch(ctx, v)

            bencher_iter_custom(b, run, ctx)

        bench.bench_function(
            bench_fn,
            BenchId(names[v]),
            [ThroughputMeasure(BenchMetric.flops, 2 * M * N * K)],
        )
    print(bench)
    _ = ha^
    _ = hb^
    _ = hc^
