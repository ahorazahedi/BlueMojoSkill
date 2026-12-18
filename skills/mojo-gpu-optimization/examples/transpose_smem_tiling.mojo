# BlueMojoSkill example: matrix transpose -- naive vs shared-memory tiled vs tiled + padding (bank conflicts)
# Skill: mojo-gpu-optimization
# Status: verified
# Verified-on: NVIDIA RTX 3090 (sm_86), Mojo 1.4.0.dev2026121718
# Requires: gpu
# Run: pixi run mojo run skills/mojo-gpu-optimization/examples/transpose_smem_tiling.mojo
#
# Every variant is compared element-by-element with the input before timing.
# Throughput = (read + write) = 2 * M * N * 4 bytes / mean kernel time.

from std.benchmark import Bench, BenchConfig, Bencher, BenchId, BenchMetric
from std.benchmark import ThroughputMeasure
from std.math import ceildiv
from std.sys import has_accelerator
from max.benchmark import bencher_iter_custom
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from layout import ImmTileTensor, MutTileTensor, TileTensor, row_major
from layout import stack_allocation

comptime dtype = DType.float32
comptime M = 8192  # rows of the input
comptime N = 8192  # cols of the input
comptime in_layout = row_major[M, N]()
comptime out_layout = row_major[N, M]()
comptime In = ImmTileTensor[dtype, type_of(in_layout), ImmUntrackedOrigin]
comptime Out = MutTileTensor[dtype, type_of(out_layout), MutUntrackedOrigin]
comptime TILE = 32  # one warp spans a tile row
comptime ROWS = 8  # block = TILE x ROWS threads; each thread moves TILE/ROWS elements


# Reads are coalesced (consecutive threads -> consecutive columns), writes are
# strided by M elements: each warp store touches 32 different cache lines.
def transpose_naive(src: In, dst: Out):
    comptime assert src.flat_rank == 2 and dst.flat_rank == 2
    var col = block_idx.x * TILE + thread_idx.x
    var row0 = block_idx.y * TILE + thread_idx.y
    comptime for k in range(0, TILE, ROWS):
        dst[col, row0 + k] = src[row0 + k, col]


# Stage a TILE x (TILE + PAD) tile in shared memory so both the global read
# and the global write are row-contiguous. With PAD = 0 the column read
# smem[x, y] by a warp hits one bank 32 times (32-way conflict); PAD = 1
# shifts each row by one bank so the 32 lanes land on 32 distinct banks.
def transpose_tiled[PAD: Int](src: In, dst: Out):
    comptime assert src.flat_rank == 2 and dst.flat_rank == 2
    var tile = stack_allocation[dtype, address_space=AddressSpace.shared](
        row_major[TILE, TILE + PAD]()
    )
    comptime assert tile.flat_rank == 2
    var tx = thread_idx.x
    var ty = thread_idx.y
    var in_col = block_idx.x * TILE + tx
    var in_row0 = block_idx.y * TILE + ty
    comptime for k in range(0, TILE, ROWS):
        tile[ty + k, tx] = rebind[tile.ElementType](src[in_row0 + k, in_col])
    barrier()
    # Swap the block coordinates for the output tile; threads still walk
    # along a row (tx), so the global store is coalesced.
    var out_col = block_idx.y * TILE + tx
    var out_row0 = block_idx.x * TILE + ty
    comptime for k in range(0, TILE, ROWS):
        dst[out_row0 + k, out_col] = rebind[dst.ElementType](tile[tx, ty + k])


def main() raises:
    comptime assert has_accelerator(), "requires a GPU"
    comptime assert M % TILE == 0 and N % TILE == 0
    var ctx = DeviceContext()

    var host = ctx.enqueue_create_host_buffer[dtype](M * N)
    var back = ctx.enqueue_create_host_buffer[dtype](M * N)
    ctx.synchronize()
    for i in range(M * N):
        host[i] = Float32(i % 1_000_003)  # exact in f32, distinct per row

    var src_buf = ctx.enqueue_create_buffer[dtype](M * N)
    var dst_buf = ctx.enqueue_create_buffer[dtype](M * N)
    ctx.enqueue_copy(src_buf, host)
    var src = TileTensor(src_buf, in_layout).as_imm()
    var dst = TileTensor(dst_buf, out_layout)

    var names: List[String] = [
        "naive",
        "smem_tiled_pad0",
        "smem_tiled_pad1",
    ]

    @inline(.always)
    def launch(ctx: DeviceContext[], v: Int) raises {imm}:
        comptime grid = (N // TILE, M // TILE)
        comptime blk = (TILE, ROWS)
        if v == 0:
            ctx.enqueue_function[transpose_naive](
                src, dst, grid_dim=grid, block_dim=blk
            )
        elif v == 1:
            ctx.enqueue_function[transpose_tiled[0]](
                src, dst, grid_dim=grid, block_dim=blk
            )
        else:
            ctx.enqueue_function[transpose_tiled[1]](
                src, dst, grid_dim=grid, block_dim=blk
            )

    for v in range(3):
        dst_buf.enqueue_fill(-1)
        launch(ctx, v)
        ctx.enqueue_copy(back, dst_buf)
        ctx.synchronize()
        for r in range(M):
            for c in range(N):
                if back[c * M + r] != host[r * N + c]:
                    raise Error(t"{names[v]}: mismatch at ({r}, {c})")
        print(t"  {names[v]}: correct")

    var bench = Bench(BenchConfig(max_iters=300, num_warmup_iters=10))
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
            [ThroughputMeasure(BenchMetric.bytes, 2 * M * N * 4)],
        )
    print(bench)
    _ = host^
    _ = back^
