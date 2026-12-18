# BlueMojoSkill example: wave-size-portable block sum with an AMD buffer-load path, cross-compiled for CDNA without AMD hardware
# Skill: mojo-amd-optimization
# Status: verified (runs on NVIDIA; AMD paths cross-compiled for gfx942/gfx950/gfx1100 and checked in the emitted ISA, not executed on AMD hardware)
# Verified-on: RTX 3090 (sm_86) host run + offline gfx942/gfx950/gfx1100 codegen, Mojo 1.4.0.dev2026121718
# Requires: gpu (any vendor for the run step; AMD codegen is offline)
# Run: pixi run mojo run skills/mojo-amd-optimization/examples/amd_offline_codegen_check.mojo

from std.compile import compile_info
from std.math import ceildiv
from std.memory import stack_allocation
from std.sys import has_accelerator
from std.sys.info import is_amd_gpu
from std.testing import assert_equal, assert_true
from max.gpu import WARP_SIZE, block_idx, lane_id, thread_idx
from max.gpu.compute.mma import mma
from max.gpu.host import DeviceContext
from max.gpu.host.info import get_gpu_target
from max.gpu.intrinsics import AMDBufferResource
from max.gpu.memory import AddressSpace
from max.gpu.primitives import warp
from max.gpu.sync import barrier

comptime BLOCK = 256
# Never hard-code 32: CDNA (gfx9xx) is wave64, RDNA/NVIDIA/Apple are 32.
comptime NUM_WARPS = BLOCK // WARP_SIZE


def block_sum(
    src: ImmPointer[Float32, ImmUntrackedOrigin],
    dst: MutPointer[Float32, MutUntrackedOrigin],
    n: Int32,
):
    var i = block_idx.x * BLOCK + thread_idx.x
    var v: Float32
    comptime if is_amd_gpu():
        # Buffer load: the descriptor's num_records bound makes the hardware
        # return 0 for out-of-range lanes, so the tail needs no branch.
        var rsrc = AMDBufferResource(src, Int(n))
        v = rsrc.load[DType.float32, 1](Int32(i))[0]
    else:
        v = src.unsafe_offset(i)[] if i < Int(n) else 0.0

    var partial = stack_allocation[
        NUM_WARPS, Float32, address_space=AddressSpace.shared
    ]()
    var s = warp.sum(v)
    if lane_id() == 0:
        partial.unsafe_offset(thread_idx.x // WARP_SIZE)[] = s
    barrier()
    if thread_idx.x == 0:
        var total: Float32 = 0
        comptime for w in range(NUM_WARPS):
            total += partial.unsafe_offset(w)[]
        dst.unsafe_offset(block_idx.x)[] = total


def mfma_16x16x16_bf16(dst: MutPointer[Float32, MutUntrackedOrigin]):
    # 16x16x16 bf16 -> f32: 4 bf16 per lane for A and B, 4 f32 for C/D (wave64).
    var a = SIMD[DType.bfloat16, 4](1)
    var b = SIMD[DType.bfloat16, 4](1)
    var c = SIMD[DType.float32, 4](0)
    var d = SIMD[DType.float32, 4](0)
    mma(d, a, b, c)
    dst.unsafe_offset(lane_id() * 4).unsafe_store(d)


def check_amd_codegen() raises:
    # compile_info with an explicit target needs no AMD GPU or ROCm install.
    var cdna3 = compile_info[block_sum, target=get_gpu_target["gfx942"]()]().asm
    assert_true("buffer_load_dword" in cdna3, "expected a MUBUF buffer load")
    assert_true(".wavefront_size: 64" in cdna3, "CDNA3 must be wave64")
    # 256 threads / 64 lanes = 4 partials * 4 bytes of LDS.
    assert_true(".group_segment_fixed_size: 16" in cdna3, "LDS size")

    var rdna3 = compile_info[block_sum, target=get_gpu_target["gfx1100"]()]().asm
    assert_true(".wavefront_size: 32" in rdna3, "RDNA3 must be wave32")
    assert_true(".group_segment_fixed_size: 32" in rdna3, "LDS size")

    var mfma942 = compile_info[
        mfma_16x16x16_bf16, target=get_gpu_target["gfx942"]()
    ]().asm
    assert_true("v_mfma_f32_16x16x16_bf16" in mfma942, "gfx942 MFMA")
    var mfma950 = compile_info[
        mfma_16x16x16_bf16, target=get_gpu_target["gfx950"]()
    ]().asm
    assert_true("v_mfma_f32_16x16x16_bf16" in mfma950, "gfx950 MFMA")
    print("AMD codegen checks passed (gfx942, gfx950, gfx1100)")


def main() raises:
    check_amd_codegen()

    comptime if not has_accelerator():
        print("No GPU: skipped the run")
    else:
        comptime N = 100_003  # prime: exercises the tail block
        comptime NB = ceildiv(N, BLOCK)
        var ctx = DeviceContext()
        var host = List[Float32](length=N, fill_with=lambda i: Float32(i % 7))
        var src = ctx.enqueue_create_buffer[DType.float32](N)
        var dst = ctx.enqueue_create_buffer[DType.float32](NB)
        ctx.enqueue_copy(src, host.unsafe_ptr())
        ctx.enqueue_function[block_sum](
            src.unsafe_ptr(), dst.unsafe_ptr(), Int32(N),
            grid_dim=NB, block_dim=BLOCK,
        )
        with dst.map_to_host() as out:
            for b in range(NB):
                var ref_sum: Float32 = 0
                for j in range(b * BLOCK, min((b + 1) * BLOCK, N)):
                    ref_sum += host[j]
                assert_equal(out[b], ref_sum)
        _ = host^  # async copy source: keep alive past the sync
        print("block_sum correct on", ctx.api(), "WARP_SIZE =", WARP_SIZE)
