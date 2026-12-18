# BlueMojoSkill example: compile-time NVIDIA architecture dispatch inside a kernel + host-side device query
# Skill: mojo-nvidia-optimization
# Status: verified (runs on sm_86); sm_90a/sm_100a paths compile-checked only via
#         `mojo build --target-accelerator sm_90a|sm_100a` (binary then fails at
#         load with CUDA_ERROR_INVALID_PTX on the 3090, as expected)
# Verified-on: NVIDIA GeForce RTX 3090 (sm_86), Mojo 1.4.0.dev2026121718 + MAX 27.1 nightly
# Requires: gpu (nvidia)
# Run: pixi run mojo run skills/mojo-nvidia-optimization/examples/arch_dispatch.mojo
#
# Shows: which predicates exist (public vs `_`-prefixed), that
# `_is_sm_100x_or_newer()` is also true on consumer Blackwell sm_120 (which has
# NO tcgen05), and how to gate tcgen05 code with `_has_blackwell_tcgen05()`.

from std.sys import has_accelerator
from std.sys.info import (
    CompilationTarget,
    is_nvidia_gpu,
    _is_sm_9x_or_newer,
    _is_sm_100x_or_newer,
)
from max.gpu.host import DeviceContext, DeviceAttribute
from max.gpu.host.info import get_gpu_info
from layout import TileTensor, MutTileTensor, row_major

comptime layout = row_major[1]()


def arch_kernel(
    res: MutTileTensor[DType.int32, type_of(layout), MutUntrackedOrigin]
):
    comptime tgt = CompilationTarget.current()
    var code: Int32
    comptime if tgt._has_blackwell_tcgen05():  # sm_100/101/103/107 (+a)
        code = 100  # tcgen05 / TMEM / UMMA path would go here
    elif tgt._is_sm_120x_or_newer():  # RTX 50xx / DGX Spark: no tcgen05
        code = 120
    elif _is_sm_9x_or_newer():  # sm_90/sm_90a: wgmma + TMA + clusters
        code = 90
    elif tgt._is_sm_8x():  # sm_80/86/89 (NOT sm_87 Orin)
        code = 80  # mma.sync + ldmatrix + cp.async
    elif is_nvidia_gpu():
        code = 1  # pre-Ampere: no cp.async, no bf16 mma
    else:
        code = 0
    res[0] = code


def main() raises:
    comptime assert has_accelerator(), "requires a GPU"
    var ctx = DeviceContext()
    var dev = ctx.device()
    var arch = dev.get_arch()  # runtime: "sm_86"
    var major = dev.get_attribute(DeviceAttribute.COMPUTE_CAPABILITY_MAJOR)
    var minor = dev.get_attribute(DeviceAttribute.COMPUTE_CAPABILITY_MINOR)
    print("device:", dev.get_name(), arch, t"cc {major}.{minor}")
    print(
        "max dynamic smem/block (opt-in):",
        dev.get_attribute(DeviceAttribute.MAX_SHARED_MEMORY_PER_BLOCK_OPTIN),
        "default/block:",
        dev.max_shared_memory_per_block(),
        "per SM:",
        dev.get_attribute(DeviceAttribute.MAX_SHARED_MEMORY_PER_MULTIPROCESSOR),
    )
    # Compile-time info comes from the *target table*, not the device: an
    # RTX 3090 resolves to the "A10" entry (sm_86), so sm_count etc. differ.
    var info = get_gpu_info()
    print(
        "compile-time target:", info.name, info.version,
        "sm_count", info.sm_count,
        "| runtime SMs:", dev.multiprocessor_count(),
    )

    var buf = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_function[arch_kernel](
        TileTensor(buf, layout), grid_dim=1, block_dim=1
    )
    var expected: Int32
    if major >= 12:
        expected = 120
    elif major == 10:
        expected = 100
    elif major == 9:
        expected = 90
    elif major == 8 and minor != 7:
        expected = 80
    else:
        expected = 1
    with buf.map_to_host() as h:
        print("kernel took path:", h[0], "expected:", expected)
        if h[0] != expected:
            raise Error("arch dispatch mismatch")
