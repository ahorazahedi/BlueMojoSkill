# BlueMojoSkill example: sum-reduction progression (smem tree -> warp shuffle + vector loads -> block.sum)
# Skill: mojo-gpu-optimization
# Status: verified
# Verified-on: NVIDIA RTX 3090 (sm_86), Mojo 1.4.0.dev2026121718
# Requires: gpu
# Run: pixi run mojo run skills/mojo-gpu-optimization/examples/reduction_progression.mojo
#
# Each variant is checked against a float64 CPU sum before it is timed.
# Throughput = bytes read (N * 4) / mean kernel time, reported by Bench as GB/s.

from std.benchmark import Bench, BenchConfig, Bencher, BenchId, BenchMetric
from std.benchmark import ThroughputMeasure
from std.bit import log2_floor
from std.math import ceildiv
from std.memory import stack_allocation
from std.random import rand, seed
from std.sys import has_accelerator, simd_width_of
from max.benchmark import bencher_iter_custom
from max.gpu import WARP_SIZE, block_dim, block_idx, global_idx, grid_dim
from max.gpu import lane_id, thread_idx
from max.gpu.host import DeviceAttribute, DeviceContext
from max.gpu.host.info import get_gpu_target
from max.gpu.memory import AddressSpace
from max.gpu.primitives import block, warp
from max.gpu.sync import barrier
from layout import ImmTileTensor, TileTensor, row_major

comptime dtype = DType.float32
comptime N = 1 << 25  # 32 Mi floats = 128 MiB (far larger than the 6 MB L2)
comptime layout = row_major[N]()
comptime Input = ImmTileTensor[dtype, type_of(layout), ImmUntrackedOrigin]
comptime TPB = 256
# 16-byte vector loads on every current GPU target (4 x f32).
comptime W = simd_width_of[dtype, target=get_gpu_target()]()


comptime Partials = MutPointer[Scalar[dtype], MutUntrackedOrigin]
comptime ImmPartials = ImmPointer[Scalar[dtype], ImmUntrackedOrigin]


# v1: classic shared-memory tree, one element per thread, one partial per
# block. Half the threads idle after every step; log2(TPB) barriers; the
# grid is N / TPB blocks, so the second pass has 128K partials to sum.
def reduce_smem_tree(x: Input, partials: Partials):
    comptime assert x.flat_rank == 1
    var smem = stack_allocation[
        TPB, Scalar[dtype], address_space=AddressSpace.shared
    ]()
    var tid = thread_idx.x
    var i = global_idx.x
    smem.unsafe_offset(tid)[] = rebind[Scalar[dtype]](x[i]) if i < N else 0
    barrier()
    var active = TPB
    comptime for _ in range(log2_floor(TPB)):
        active >>= 1
        if tid < active:
            smem.unsafe_offset(tid)[] += smem.unsafe_offset(tid + active)[]
        barrier()
    if tid == 0:
        partials.unsafe_offset(block_idx.x)[] = smem.unsafe_offset(0)[]


# v2: grid-stride loop + 16-byte vector loads + register accumulation, then
# warp.sum (shuffles, no smem) and one smem slot per warp. The grid is sized
# to the machine (a few blocks per SM), not to N.
def reduce_warp_shuffle(x: Input, partials: Partials):
    var xv = x.vectorize[W]()
    comptime assert xv.flat_rank == 1
    var acc = SIMD[dtype, W](0)
    var i = global_idx.x
    var stride = grid_dim.x * block_dim.x
    while i < N // W:
        acc += rebind[SIMD[dtype, W]](xv[i])
        i += stride
    var v = warp.sum(acc.reduce_add())
    comptime NWARPS = TPB // WARP_SIZE
    var per_warp = stack_allocation[
        NWARPS, Scalar[dtype], address_space=AddressSpace.shared
    ]()
    var wid = thread_idx.x // WARP_SIZE
    if lane_id() == 0:
        per_warp.unsafe_offset(wid)[] = v
    barrier()
    if wid == 0:
        var p = per_warp.unsafe_offset(lane_id())[] if lane_id() < NWARPS else 0
        p = warp.sum(p)
        if lane_id() == 0:
            partials.unsafe_offset(block_idx.x)[] = p


# v3: same loop, but the block-level step is the library primitive.
def reduce_block_sum(x: Input, partials: Partials):
    var xv = x.vectorize[W]()
    comptime assert xv.flat_rank == 1
    var acc = SIMD[dtype, W](0)
    var i = global_idx.x
    var stride = grid_dim.x * block_dim.x
    while i < N // W:
        acc += rebind[SIMD[dtype, W]](xv[i])
        i += stride
    var s = block.sum[block_size=TPB, broadcast=False](acc.reduce_add())
    if thread_idx.x == 0:
        partials.unsafe_offset(block_idx.x)[] = s


# Second pass: one block sums the per-block partials. Two passes instead of
# a float atomic per block: deterministic, and Atomic.fetch_add on Float32
# lowers to a CAS loop on NVIDIA (see references/atomics-and-numerics.md).
def reduce_partials(partials: ImmPartials, count: Int32, result: Partials):
    var acc: Scalar[dtype] = 0
    var i = thread_idx.x
    while i < Int(count):
        acc += partials.unsafe_offset(i)[]
        i += TPB
    var s = block.sum[block_size=TPB, broadcast=False](acc)
    if thread_idx.x == 0:
        result.unsafe_offset(0)[] = s


def check(name: String, got: Float64, ref_sum: Float64, rtol: Float64) raises:
    var rel = abs(got - ref_sum) / abs(ref_sum)
    print(t"  {name}: got={got} ref={ref_sum} rel_err={rel}")
    if rel > rtol:
        raise Error(t"{name}: relative error {rel} > {rtol}")


def main() raises:
    comptime assert has_accelerator(), "requires a GPU"
    comptime assert N % W == 0
    var ctx = DeviceContext()
    var sms = ctx.device().get_attribute(DeviceAttribute.MULTIPROCESSOR_COUNT)
    var stride_grid = sms * 8  # enough resident blocks to saturate DRAM
    comptime tree_grid = ceildiv(N, TPB)
    print(t"device={ctx.device().get_name()} SMs={sms} W={W} N={N}")

    # Pinned host init + float64 CPU reference.
    var host = ctx.enqueue_create_host_buffer[dtype](N)
    ctx.synchronize()
    seed(42)
    rand(host.unsafe_ptr(), N)  # uniform [0, 1)
    var ref_sum: Float64 = 0
    for i in range(N):
        ref_sum += Float64(host[i])

    var xb = ctx.enqueue_create_buffer[dtype](N)
    var pb = ctx.enqueue_create_buffer[dtype](tree_grid)
    var rb = ctx.enqueue_create_buffer[dtype](1)
    ctx.enqueue_copy(xb, host)
    var x = TileTensor(xb, layout).as_imm()
    var partials = pb.unsafe_ptr()
    var result = rb.unsafe_ptr()

    var names: List[String] = [
        "v1_smem_tree",
        "v2_warp_shuffle_vec4",
        "v3_block_sum_vec4",
    ]

    @inline(.always)
    def launch(ctx: DeviceContext[], v: Int) raises {imm}:
        var grid = tree_grid if v == 1 else stride_grid
        if v == 1:
            ctx.enqueue_function[reduce_smem_tree](
                x, partials, grid_dim=grid, block_dim=TPB
            )
        elif v == 2:
            ctx.enqueue_function[reduce_warp_shuffle](
                x, partials, grid_dim=grid, block_dim=TPB
            )
        else:
            ctx.enqueue_function[reduce_block_sum](
                x, partials, grid_dim=grid, block_dim=TPB
            )
        ctx.enqueue_function[reduce_partials](
            pb.unsafe_ptr().as_imm(), Int32(grid), result, grid_dim=1, block_dim=TPB
        )

    print("correctness (float32 accumulate vs float64 CPU):")
    for v in range(1, 4):
        launch(ctx, v)
        with rb.map_to_host() as h:
            check(names[v - 1], Float64(h[0]), ref_sum, 1e-5)

    # Timing: both passes, mean of Bench batches. Bytes = input read once.
    var bench = Bench(BenchConfig(max_iters=500, num_warmup_iters=10))
    for v in range(1, 4):

        @inline(.always)
        def bench_fn(mut b: Bencher) raises {imm}:
            @inline(.always)
            def run(ctx: DeviceContext[]) raises {imm}:
                launch(ctx, v)

            bencher_iter_custom(b, run, ctx)

        bench.bench_function(
            bench_fn,
            BenchId(names[v - 1]),
            [ThroughputMeasure(BenchMetric.bytes, N * 4)],
        )
    print(bench)
    # Buffers are referenced through raw pointers captured above; keep them
    # alive until every enqueued launch has finished.
    ctx.synchronize()
    _ = host^
    _ = xb^
    _ = pb^
    _ = rb^
