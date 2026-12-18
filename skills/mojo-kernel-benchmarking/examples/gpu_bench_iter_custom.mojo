# BlueMojoSkill example: GPU kernel benchmark with bencher_iter_custom + ThroughputMeasure, and three pitfalls
# Skill: mojo-kernel-benchmarking
# Status: verified
# Verified-on: NVIDIA RTX 3090 (sm_86), Mojo 1.4.0.dev2026121718
# Requires: gpu
# Run: pixi run mojo run skills/mojo-kernel-benchmarking/examples/gpu_bench_iter_custom.mojo
#
# Pitfalls shown (numbers printed, not asserted):
#   1. the first launch includes module load; time it separately, never in the loop
#   2. a working set that fits in L2 reports bandwidth above DRAM peak
#   3. Bench's min/mean/max are over *batches*; force several batches with
#      max_batch_size, otherwise one batch makes min == mean == max.

from std.benchmark import Bench, BenchConfig, Bencher, BenchId, BenchMetric
from std.benchmark import ThroughputMeasure
from std.math import ceildiv
from std.sys import has_accelerator, simd_width_of
from std.time import perf_counter_ns
from max.benchmark import bencher_iter_custom
from max.gpu import block_dim, global_idx, grid_dim
from max.gpu.host import DeviceContext
from max.gpu.host.info import get_gpu_target
from layout import ImmTileTensor, MutTileTensor, TileTensor, TensorLayout
from layout import row_major

comptime dtype = DType.float32
comptime W = simd_width_of[dtype, target=get_gpu_target()]()
comptime BIG = 1 << 26  # 256 MiB per buffer: far beyond the 6 MB L2
comptime SMALL = 1 << 18  # 1 MiB per buffer: L2-resident across iterations


# y = a * x + y, vectorized grid-stride loop. 12 bytes moved per element.
def saxpy[
    L: TensorLayout
](
    x: ImmTileTensor[dtype, L, ImmUntrackedOrigin],
    y: MutTileTensor[dtype, L, MutUntrackedOrigin],
    alpha: Float32,
    n_vec: Int32,
):
    var xv = x.vectorize[W]()
    var yv = y.vectorize[W]()
    comptime assert xv.flat_rank == 1 and yv.flat_rank == 1
    var i = global_idx.x
    while i < Int(n_vec):
        yv[i] = rebind[yv.ElementType](
            alpha * rebind[SIMD[dtype, W]](xv[i]) + rebind[SIMD[dtype, W]](yv[i])
        )
        i += grid_dim.x * block_dim.x


def run_size[n: Int](ctx: DeviceContext[], mut bench: Bench, label: String) raises:
    comptime layout = row_major[n]()
    comptime kernel = saxpy[type_of(layout)]
    var xb = ctx.enqueue_create_buffer[dtype](n)
    var yb = ctx.enqueue_create_buffer[dtype](n)
    xb.enqueue_fill(1.0)
    yb.enqueue_fill(2.0)
    var x = TileTensor(xb, layout).as_imm()
    var y = TileTensor(yb, layout)
    var blocks = min(ceildiv(n // W, 256), 82 * 16)

    @inline(.always)
    def launch(ctx: DeviceContext[]) raises {imm}:
        ctx.enqueue_function[kernel](
            x, y, Float32(0.5), Int32(n // W), grid_dim=blocks, block_dim=256
        )

    # Pitfall 1: the first launch of a kernel pays for loading its module.
    var t0 = perf_counter_ns()
    launch(ctx)
    ctx.synchronize()
    var first_us = Float64(perf_counter_ns() - t0) / 1e3
    var t1 = perf_counter_ns()
    launch(ctx)
    ctx.synchronize()
    var second_us = Float64(perf_counter_ns() - t1) / 1e3
    print(t"{label}: first launch {first_us} us, second launch {second_us} us")

    # Correctness: after two launches y = 2 + 0.5 + 0.5 = 3.
    with yb.map_to_host() as h:
        for i in range(0, n, 4099):
            if h[i] != 3.0:
                raise Error(t"{label}: y[{i}] = {h[i]}, expected 3.0")

    @inline(.always)
    def bench_fn(mut b: Bencher) raises {imm}:
        bencher_iter_custom(b, launch, ctx)

    bench.bench_function(
        bench_fn,
        BenchId("saxpy", label),
        [ThroughputMeasure(BenchMetric.bytes, 3 * n * 4)],
    )
    ctx.synchronize()
    _ = xb^
    _ = yb^


def main() raises:
    comptime assert has_accelerator(), "requires a GPU"
    var ctx = DeviceContext()
    # Pitfall 3: max_batch_size fixes iterations per batch, so Bench records
    # several batches and min/max become informative. verbose_timing prints
    # them (same as passing --verbose).
    var cfg = BenchConfig(max_iters=1000, max_batch_size=50, num_warmup_iters=20)
    cfg.verbose_timing = True
    var bench = Bench(cfg^)
    run_size[BIG](ctx, bench, "256MiB_dram")
    run_size[SMALL](ctx, bench, "1MiB_l2_resident")
    print(bench)
    for ref info in bench.info_vec:
        print(t"{info.name}: {len(info.result.runs)} batches")
