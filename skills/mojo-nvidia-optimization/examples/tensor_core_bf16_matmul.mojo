# BlueMojoSkill example: BF16 tensor-core (mma.sync m16n8k16) matmul with an N-stage cp.async pipeline
# Skill: mojo-nvidia-optimization
# Status: verified
# Verified-on: NVIDIA GeForce RTX 3090 (sm_86), Mojo 1.4.0.dev2026121718 + MAX 27.1 nightly
# Requires: gpu (nvidia sm_80+)
# Run: pixi run mojo run skills/mojo-nvidia-optimization/examples/tensor_core_bf16_matmul.mojo
#
# Uses `layout.tensor_core.TensorCore` (lowers to PTX mma.sync on sm_80+) and
# `layout.tile_io.copy_dram_to_sram_async` (PTX cp.async) with
# `async_copy_commit_group` / `async_copy_wait_group` for a STAGES-deep ring of
# shared-memory buffers. Checks every output (1024^3) or a sample (4096^3)
# against an fp32 CPU reference on the same bf16 inputs, then times it.
# Measured on the 3090 (see SKILL.md): ~46 TFLOP/s at 4096^3, 3 stages.

from std.sys import has_accelerator
from std.time import perf_counter_ns
from max.gpu import thread_idx, block_idx, WARP_SIZE
from max.gpu.sync import barrier
from max.gpu.memory import async_copy_commit_group, async_copy_wait_group
from max.gpu.host import DeviceContext
from layout import TileTensor, ImmTileTensor, MutTileTensor, row_major, coord
from layout import stack_allocation
from layout.tensor_core import TensorCore
from layout.tile_io import copy_dram_to_sram_async

comptime in_t = DType.bfloat16
comptime acc_t = DType.float32
comptime BM = 128
comptime BN = 128
comptime BK = 32
comptime WM = 64  # warp tile
comptime WN = 32
comptime MMA_M = 16  # NVIDIA half-precision mma.sync shape
comptime MMA_N = 8
comptime MMA_K = 16
comptime MT = WM // MMA_M
comptime NT = WN // MMA_N
comptime NUM_WARPS = (BM // WM) * (BN // WN)
comptime NUM_THREADS = NUM_WARPS * WARP_SIZE
comptime VEC = 8  # 8 x bf16 = 16 B per cp.async (the only size that bypasses L1)


@__name(t"tc_matmul_bf16_{M}x{N}x{K}_s{STAGES}")  # readable name in nsys/ncu
def tc_matmul[
    M: Int, N: Int, K: Int, STAGES: Int
](
    A: ImmTileTensor[in_t, type_of(row_major[M, K]()), ImmUntrackedOrigin],
    B: ImmTileTensor[in_t, type_of(row_major[K, N]()), ImmUntrackedOrigin],
    C: MutTileTensor[acc_t, type_of(row_major[M, N]()), MutUntrackedOrigin],
):
    comptime assert A.flat_rank == 2 and B.flat_rank == 2 and C.flat_rank == 2
    var warp_id = thread_idx.x // WARP_SIZE
    var warp_m, warp_n = divmod(warp_id, BN // WN)

    var mma = TensorCore[acc_t, in_t, coord[MMA_M, MMA_N, MMA_K]]()

    # STAGES ring buffers: stage s is rows [s*BM, (s+1)*BM) of a_smem.
    var a_smem = stack_allocation[in_t, address_space=.shared](
        row_major[STAGES * BM, BK]()
    )
    var b_smem = stack_allocation[in_t, address_space=.shared](
        row_major[STAGES * BK, BN]()
    )
    # Per-THREAD accumulator: one 4-register C fragment per 16x8 MMA tile
    # (MT*NT*4 = 64 floats). Do NOT allocate a [WM, WN] local tile per thread
    # and round-trip it through load_c/store_d: that is 2048 floats/thread,
    # spills to local memory, and measured ~200x slower here.
    var acc = stack_allocation[acc_t, address_space=.local](
        row_major[MT * NT, 4]()
    ).fill(0)

    comptime num_k_tiles = K // BK

    @inline(.always)
    def issue(k_tile: Int, stage: Int) {mut a_smem, mut b_smem, imm A, imm B}:
        copy_dram_to_sram_async[
            thread_layout=row_major[NUM_THREADS // (BK // VEC), BK // VEC](),
            num_threads=NUM_THREADS,
        ](
            a_smem.tile[BM, BK](stage, 0).vectorize[1, VEC](),
            A.tile[BM, BK](block_idx.y, k_tile).vectorize[1, VEC](),
        )
        copy_dram_to_sram_async[
            thread_layout=row_major[NUM_THREADS // (BN // VEC), BN // VEC](),
            num_threads=NUM_THREADS,
        ](
            b_smem.tile[BK, BN](stage, 0).vectorize[1, VEC](),
            B.tile[BK, BN](k_tile, block_idx.x).vectorize[1, VEC](),
        )
        async_copy_commit_group()  # one cp.async group per k-tile

    comptime for s in range(STAGES - 1):  # prologue
        issue(s, s)

    for k_tile in range(num_k_tiles):
        var stage = k_tile % STAGES
        comptime if STAGES > 1:
            var next_tile = k_tile + STAGES - 1
            if next_tile < num_k_tiles:
                issue(next_tile, next_tile % STAGES)
            else:
                async_copy_commit_group()  # empty group keeps counting uniform
            # Allow STAGES-1 groups in flight => the group for `k_tile` is done.
            async_copy_wait_group(Int32(STAGES - 1))
        else:
            issue(k_tile, 0)
            async_copy_wait_group(0)
        barrier()  # make every thread's cp.async data visible

        var a_warp = a_smem.tile[BM, BK](stage, 0).tile[WM, BK](warp_m, 0)
        var b_warp = b_smem.tile[BK, BN](stage, 0).tile[BK, WN](0, warp_n)
        comptime for kk in range(BK // MMA_K):
            comptime for mi in range(MT):
                var a_frag = mma.load_a(a_warp.tile[MMA_M, MMA_K](mi, kk))
                comptime for ni in range(NT):
                    var b_frag = mma.load_b(b_warp.tile[MMA_K, MMA_N](kk, ni))
                    var c_frag = acc.tile[1, 4](mi * NT + ni, 0)
                    c_frag.copy_from(mma.mma_op(a_frag, b_frag, c_frag))
        barrier()  # this stage is refilled by a later issue()

    var c_warp = C.tile[BM, BN](block_idx.y, block_idx.x).tile[WM, WN](
        warp_m, warp_n
    )
    comptime for mi in range(MT):
        comptime for ni in range(NT):
            mma.store_d(
                c_warp.tile[MMA_M, MMA_N](mi, ni),
                acc.tile[1, 4](mi * NT + ni, 0),
            )


def run[
    M: Int, N: Int, K: Int, STAGES: Int, check_full: Bool
](ctx: DeviceContext) raises:
    comptime assert M % BM == 0 and N % BN == 0 and K % BK == 0
    var a_h = ctx.enqueue_create_host_buffer[in_t](M * K)
    var b_h = ctx.enqueue_create_host_buffer[in_t](K * N)
    ctx.synchronize()
    for i in range(M * K):
        a_h[i] = (Float32((i * 7) % 17) / 17.0 - 0.5).cast[in_t]()
    for i in range(K * N):
        b_h[i] = (Float32((i * 13) % 11) / 11.0 - 0.5).cast[in_t]()
    var a_d = ctx.enqueue_create_buffer[in_t](M * K)
    var b_d = ctx.enqueue_create_buffer[in_t](K * N)
    var c_d = ctx.enqueue_create_buffer[acc_t](M * N)
    ctx.enqueue_copy(a_d, a_h)
    ctx.enqueue_copy(b_d, b_h)
    var A = TileTensor(a_d, row_major[M, K]())
    var B = TileTensor(b_d, row_major[K, N]())
    var C = TileTensor(c_d, row_major[M, N]())
    comptime kernel = tc_matmul[M, N, K, STAGES]
    comptime grid = (N // BN, M // BM)

    ctx.enqueue_function[kernel](
        A.as_imm(), B.as_imm(), C, grid_dim=grid, block_dim=NUM_THREADS
    )
    ctx.synchronize()

    # Correctness: fp32 CPU reference on the same bf16-rounded inputs.
    var max_err: Float32 = 0
    with c_d.map_to_host() as c_h:
        var rows = M if check_full else 16
        for ii in range(rows):
            var i = ii if check_full else (ii * 997) % M
            for j in range(N):
                if not check_full and j % 61 != 0:
                    continue
                var expect: Float32 = 0
                for k in range(K):
                    expect += (
                        a_h[i * K + k].cast[DType.float32]()
                        * b_h[k * N + j].cast[DType.float32]()
                    )
                var err = abs(c_h[i * N + j] - expect) / max(
                    Float32(1), abs(expect)
                )
                max_err = max(max_err, err)
    print(t"M=N=K={M} stages={STAGES} max_rel_err={max_err}")
    if max_err > 1e-3:
        raise Error("tensor-core result mismatch vs CPU reference")

    comptime iters = 50
    for _ in range(5):  # warm-up
        ctx.enqueue_function[kernel](
            A.as_imm(), B.as_imm(), C, grid_dim=grid, block_dim=NUM_THREADS
        )
    ctx.synchronize()
    var t0 = perf_counter_ns()
    for _ in range(iters):
        ctx.enqueue_function[kernel](
            A.as_imm(), B.as_imm(), C, grid_dim=grid, block_dim=NUM_THREADS
        )
    ctx.synchronize()
    var sec = Float64(perf_counter_ns() - t0) / 1e9 / Float64(iters)
    var tflops = 2.0 * Float64(M) * Float64(N) * Float64(K) / sec / 1e12
    print(t"  {sec * 1e3} ms/iter, {tflops} TFLOP/s")


def main() raises:
    comptime assert has_accelerator(), "requires an NVIDIA sm_80+ GPU"
    var ctx = DeviceContext()
    run[1024, 1024, 1024, 1, True](ctx)
    run[1024, 1024, 1024, 2, True](ctx)
    run[4096, 4096, 4096, 1, False](ctx)
    run[4096, 4096, 4096, 3, False](ctx)
