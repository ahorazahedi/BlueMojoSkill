# BlueMojoSkill example: a portable threadgroup reduction checked against Apple GPU (Metal/AIR) codegen without a Mac
# Skill: mojo-metal-optimization
# Status: verified (runs on NVIDIA; Apple paths cross-compiled for apple-m1/apple-m4/apple-m5-metal4 and checked in the emitted AIR, not executed on Apple hardware)
# Verified-on: RTX 3090 (sm_86) host run + offline Apple AIR codegen on Linux, Mojo 1.4.0.dev2026121718
# Requires: gpu (any vendor for the run step; Apple codegen is offline)
# Run: pixi run mojo run skills/mojo-metal-optimization/examples/metal_offline_codegen_check.mojo

from std.compile import compile_info
from std.math import ceildiv
from std.memory import stack_allocation
from std.sys import has_accelerator
from std.testing import assert_equal, assert_true
from max.gpu import WARP_SIZE, block_idx, lane_id, thread_idx
from max.gpu.compute.mma import mma
from max.gpu.host import (
    DeviceContext,
    _end_metal_trace_capture,
    _start_metal_trace_capture,
)
from max.gpu.host.info import get_gpu_target
from max.gpu.memory import AddressSpace
from max.gpu.primitives import warp
from max.gpu.sync import barrier

comptime BLOCK = 256
comptime NUM_SIMDGROUPS = BLOCK // WARP_SIZE


def block_sum(
    src: ImmPointer[Float32, ImmUntrackedOrigin],
    dst: MutPointer[Float32, MutUntrackedOrigin],
    n: Int32,
):
    # Float32 accumulation on purpose: Apple GPUs have no float64, and a
    # Float64 accumulator fails when the Metal IR is verified.
    var i = block_idx.x * BLOCK + thread_idx.x
    var v: Float32 = src.unsafe_offset(i)[] if i < Int(n) else 0.0
    var partial = stack_allocation[
        NUM_SIMDGROUPS, Float32, address_space=AddressSpace.shared
    ]()
    var s = warp.sum(v)  # simd_shuffle_xor on Apple
    if lane_id() == 0:
        partial.unsafe_offset(thread_idx.x // WARP_SIZE)[] = s
    barrier()  # threadgroup_barrier(mem_threadgroup) on Apple
    if thread_idx.x == 0:
        var total: Float32 = 0
        comptime for w in range(NUM_SIMDGROUPS):
            total += partial.unsafe_offset(w)[]
        dst.unsafe_offset(block_idx.x)[] = total


def simdgroup_mma_16x16x16(dst: MutPointer[Float32, MutUntrackedOrigin]):
    # Generic `mma` reaches Apple hardware only on M5+ with a -metal4 target:
    # 8 f16 per lane for A and B, 8 f32 for C/D (32-lane simdgroup).
    var a = SIMD[DType.float16, 8](1)
    var b = SIMD[DType.float16, 8](1)
    var c = SIMD[DType.float32, 8](0)
    var d = SIMD[DType.float32, 8](0)
    mma(d, a, b, c)
    dst.unsafe_offset(lane_id() * 8).unsafe_store(d)


def check_apple_codegen() raises:
    # The default .asm emission runs the Metal IR verifier; "llvm" does not.
    comptime for arch in ["apple-m1", "apple-m4"]:
        var air = compile_info[block_sum, target=get_gpu_target[arch]()]().asm
        assert_true("air.simd_shuffle_xor" in air, "simdgroup shuffle")
        assert_true("air.wg.barrier" in air, "threadgroup barrier")
        assert_true("addrspace(3)" in air, "threadgroup memory")
    var m5 = compile_info[
        simdgroup_mma_16x16x16, target=get_gpu_target["apple-m5-metal4"]()
    ]().asm
    assert_true("simdgroup_matrix_16x16x16" in m5, "M5 simdgroup MMA")
    print("Apple codegen checks passed (apple-m1, apple-m4, apple-m5-metal4)")


def main() raises:
    check_apple_codegen()

    comptime if not has_accelerator():
        print("No GPU: skipped the run")
    else:
        comptime N = 65_537
        comptime NB = ceildiv(N, BLOCK)
        var ctx = DeviceContext()
        var host = List[Float32](length=N, fill_with=lambda i: Float32(i % 5))
        var src = ctx.enqueue_create_buffer[DType.float32](N)
        var dst = ctx.enqueue_create_buffer[DType.float32](NB)
        ctx.enqueue_copy(src, host.unsafe_ptr())

        # Metal GPU capture: only on a Metal context, and only with
        # MTL_CAPTURE_ENABLED=1 set before launch. Elsewhere these raise.
        var capturing = False
        if ctx.api() == "metal":
            try:
                _start_metal_trace_capture(ctx, "block_sum.gputrace")
                capturing = True
            except e:
                print("capture unavailable:", e)
        else:
            # Off Metal the capture API must refuse, not silently no-op.
            var raised = False
            try:
                _end_metal_trace_capture(ctx)
            except:
                raised = True
            assert_true(raised, "capture API must raise on non-Metal contexts")

        ctx.enqueue_function[block_sum](
            src.unsafe_ptr(), dst.unsafe_ptr(), Int32(N),
            grid_dim=NB, block_dim=BLOCK,
        )
        if capturing:
            _end_metal_trace_capture(ctx)

        with dst.map_to_host() as out:
            for b in range(NB):
                var ref_sum: Float32 = 0
                for j in range(b * BLOCK, min((b + 1) * BLOCK, N)):
                    ref_sum += host[j]
                assert_equal(out[b], ref_sum)
        _ = host^  # async copy source: keep alive past the sync
        print("block_sum correct on", ctx.api(), "WARP_SIZE =", WARP_SIZE)
