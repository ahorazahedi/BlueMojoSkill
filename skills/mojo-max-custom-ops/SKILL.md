---
name: mojo-max-custom-ops
description: Write Mojo kernels that run as custom operations inside MAX graphs, eager MAX tensors, or PyTorch (max.experimental.torch). Use when registering a Mojo op with @extensibility.register, calling it with ops.custom / custom_op.declare / CustomOpLibrary, passing compile-time parameters, writing shape functions, making an op fusible (ElementwiseUnaryOp), packaging kernels (custom_extensions, mojo precompile .mojoc), or debugging KernelRegistrationError and wrong output shapes.
license: Apache-2.0
compatibility: Requires the `max` package (pip/uv "max[all]" or pixi "max"), Python 3.10+, and numpy; PyTorch path also needs torch. CPU works everywhere; GPU path needs a MAX-supported GPU.
metadata:
  version: "0.1.0"
  mojo-version: "1.4.0.dev2026121718"
  max-version: "27.1.0.dev2026121718"
  verified-on: "RTX 3090 (sm_86), Linux"
---

Custom ops put a Mojo kernel inside a graph that MAX compiles, places on a
device, and can fuse with neighbours. Pair with `mojo-syntax` (current Mojo)
and `mojo-gpu-fundamentals` (kernel bodies); this skill covers only the op
boundary: registration, the Python call site, parameters, shapes, packaging.

**The API was renamed.** Pretrained code uses `import compiler` /
`@compiler.register` and `InputTensor`/`OutputTensor` (`ManagedTensorSlice`).
Current MAX uses `import extensibility`, `@extensibility.register`, and
`Some[Input & Tensor]` / `Some[Output & Tensor]` arguments.

## When to use

| Goal | Use |
|---|---|
| Run a hand-written kernel inside a MAX model/graph | `ops.custom` in a `Graph` |
| Call one op on tensors without building a graph by hand | `custom_op.declare(...)`, then call it eagerly or as a graph `forward` |
| Speed up one op in a PyTorch model | `max.experimental.torch.CustomOpLibrary` (status: experimental) |
| Prototype a PyTorch op from built-in MAX ops, no Mojo | `@max.experimental.torch.graph_op` |
| A standalone Mojo program on a GPU | not this skill: `mojo-gpu-fundamentals` |

## Minimal op (current API)

```mojo
import extensibility
from extensibility import Input, Output, Tensor, TileTensorable, get_kernel_simd_width
from max.algorithm import elementwise
from max.gpu.host import DeviceContext
from std.sys import align_of
from std.utils.coord import Coord

@extensibility.register("add_constant")        # name used from Python
struct AddConstant[value: Int]:               # struct params = Python `parameters`
    @staticmethod
    def execute(
        output: Some[Output & Tensor],         # outputs FIRST,
        x: Some[Input & Tensor],               # then inputs,
        ctx: DeviceContext,                    # then the context (optional)
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime dtype = type_of(output).dtype
        var out_t = output.to_tile_tensor[dtype]()
        var x_t = x.to_tile_tensor[dtype]().as_imm()

        @inline(.always)
        def body[width: Int, alignment: Int = 1](idx: Coord) {var}:
            var v = x_t.load[width=width, alignment=align_of[dtype]()](idx)
            out_t.store[width=width](idx, v + Scalar[dtype](Self.value))

        elementwise[simd_width=get_kernel_simd_width[dtype, ctx.target]()](
            body, output.shape(), ctx
        )
```

```python
y = ops.custom(
    name="add_constant", device=DeviceRef.from_device(device), values=[x],
    out_types=[TensorType(x.dtype, x.tensor.shape, DeviceRef.from_device(device))],
    parameters={"value": 5},          # bool | int | float | str | DType
)[0].tensor
# Graph(..., custom_extensions=[Path("kernels")])  # package dir with __init__.mojo
```

`elementwise` picks the CPU or GPU launch from `ctx.target`, so this one body
serves both. Write device-specific code with `comptime if ctx.target.is_cpu():`
/ `elif ctx.target.is_gpu():`, or register one struct per platform:
`@extensibility.register("op", CPU)` and `@extensibility.register("op", ACCELERATOR)`
(narrower: `CUDA`, `HIP`, `METAL`; the narrowest match wins).

## Decision guide

| Need | Technique | Status | Reference |
|---|---|---|---|
| Op fuses into neighbouring ops (e.g. matmul epilogue) | struct conforming to `ElementwiseUnaryOp` with `elementwise[dtype, width](x) -> SIMD` | native | [kernel-api.md](references/kernel-api.md#fusible-ops) |
| Output size depends on input *values* | `@extensibility.register_shape_function("op")` | native | [kernel-api.md](references/kernel-api.md#shape-functions) |
| Compile-time tuning knobs (tile size, algorithm, K) | struct parameters + `parameters={...}` | native | [python-api.md](references/python-api.md#parameters) |
| Mutate a buffer in place | `ops.inplace_custom` with a `BufferValue` input | native | [python-api.md](references/python-api.md#in-place-ops) |
| Raw GPU kernel inside an op | `ctx.enqueue_closure(closure, grid_dim=, block_dim=)` with captures | native | [kernel-api.md](references/kernel-api.md#launching-your-own-gpu-kernel) |
| Ship kernels without sources | `mojo precompile` → `.mojoc` in `custom_extensions` | native | [python-api.md](references/python-api.md#packaging) |
| PyTorch integration | `CustomOpLibrary(path).op_name[{"p": v}](out, in)` | experimental | [pytorch.md](references/pytorch.md) |

## Pitfalls

| WRONG | CORRECT |
|---|---|
| `@compiler.register("x")` / `import compiler` | `@extensibility.register("x")` / `import extensibility` |
| `output: OutputTensor[...]`, `x: InputTensor[...]` | `output: Some[Output & Tensor]`, `x: Some[Input & Tensor]` |
| Inputs before outputs in `execute` | Outputs first, then inputs, then `ctx` → else `KernelRegistrationError` |
| `custom_extensions=["op.mojo"]` or a `.mojopkg` | A package **directory** (with `__init__.mojo`) or a `.mojoc` |
| `out_types` smaller than what the kernel writes | MAX does **not** check; you get truncation or out-of-bounds writes. Derive `out_types` from input shapes, assert shapes in tests |
| `Int` / `Bool` captured into a GPU closure | Capture `Int32`/`UInt32` (rule: upstream [gpu-fundamentals](../../upstream/modular-skills/mojo-gpu-fundamentals/SKILL.md)) |
| Calling an undeclared op eagerly in a loop | `custom_op.declare` once; undeclared eager calls compile a graph first |
| `parameters={"value": 5}` with no matching struct param | Struct `[value: Int]`, read as `Self.value` |
| Using `Some[TileTensorable]` in a shape function that only needs shapes | `Some[Tensor]` — otherwise GPU inputs are copied to host and the host waits |

## Verification workflow

1. **Correctness first**: compare every op against NumPy (or PyTorch) with
   `np.testing.assert_allclose` and an explicit shape check — a wrong
   `out_types` truncates silently.
2. Test on **CPU and GPU**: `device = CPU() if accelerator_count() == 0 else Accelerator()`
   covers only one; run both explicitly.
3. Use shapes that are not multiples of the SIMD width/tile (e.g. 13, 63, 65).
4. **Benchmark** the kernel from Mojo with `std.benchmark` +
   `max.benchmark.bencher_iter_custom` (see the upstream
   [`benchmarks.mojo`](https://github.com/modular/modular/blob/d2c19f4acb126a0de9b2f555aad60716e4d422e7/max/examples/custom_ops/benchmarks.mojo)
   and [mojo-kernel-benchmarking](../mojo-kernel-benchmarking/SKILL.md)),
   not through Python timing of `model.execute`, which includes transfers.

## Worked examples (upstream, verified here)

Modular's [`max/examples/custom_ops`](https://github.com/modular/modular/tree/d2c19f4acb126a0de9b2f555aad60716e4d422e7/max/examples/custom_ops)
is the template library; copy from it rather than from older blog posts. Run
with MAX 27.1.0.dev2026121718 on an RTX 3090, all correct: `addition`,
`declared_addition`, `elementwise_addition` (fusible), `keep_positive`
(shape function, CPU-only), `parametric_addition`, `vector_addition`
(per-platform registration, `enqueue_closure`), `matrix_multiplication`
(including its tensor-core variant). The PyTorch examples in
[`max/examples/pytorch_custom_ops`](https://github.com/modular/modular/tree/d2c19f4acb126a0de9b2f555aad60716e4d422e7/max/examples/pytorch_custom_ops)
were **not** run here (torch not installed).

## References

- [references/kernel-api.md](references/kernel-api.md) — Mojo side: argument traits, `to_tile_tensor`, dispatch, fusion traits, shape functions, launching raw GPU kernels.
- [references/python-api.md](references/python-api.md) — `ops.custom`, `inplace_custom`, `custom_op.declare`, eager vs graph, sessions, packaging.
- [references/pytorch.md](references/pytorch.md) — `CustomOpLibrary`, `graph_op`, destination-passing style.

## Related skills

- `mojo-gpu-fundamentals`, `mojo-syntax` (upstream) — kernel bodies.
- [mojo-gpu-optimization](../mojo-gpu-optimization/SKILL.md) — making the kernel fast.
- [mojo-kernel-benchmarking](../mojo-kernel-benchmarking/SKILL.md) — timing it.
- `import-model`, `debug-model` (upstream) — using MAX's built-in model pipeline.
