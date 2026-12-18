# Mojo side of a custom op

Everything here comes from the `extensibility` package
(`max/kernels/src/graph_compiler/extensibility/` in modular/modular) and the
upstream `custom_ops` examples at the pinned commit. The `extensibility` and
`layout` packages ship in the `max` conda/pip package; a `mojo`-only install
can't import them.

## Registration

```mojo
import extensibility
from extensibility import CPU, ACCELERATOR, CUDA, HIP, METAL

@extensibility.register("my_op")              # any platform
struct MyOp: ...

@extensibility.register("my_op2", CPU)          # one registration per platform
struct MyOp2Cpu: ...
@extensibility.register("my_op2", ACCELERATOR)
struct MyOp2Gpu: ...
```

- One op = one `struct` with a `@staticmethod def execute(...)`.
- Platform predicates (`platforms.mojo`): `CPU = type("cpu")`,
  `ACCELERATOR = type("gpu")`, `CUDA/HIP/METAL = ACCELERATOR & api(...)`.
  Narrower ones combine atoms from `extensibility.platform_predicates`
  with `&`/`|`, e.g. `ACCELERATOR & CUDA & arch("sm_100a")`. The narrowest
  matching registration wins; two equally narrow matches are a compile error.
- An op that registers only `CPU` keeps its inputs on the CPU (the upstream
  `keep_positive` example).

## `execute` arguments

| Order | Argument | Type |
|---|---|---|
| 1 | outputs | `Some[Output & Tensor]` |
| 2 | inputs | `Some[Input & Tensor]` (read-only) or `Some[MutableInput & Tensor]` (side effects on the input) |
| 3 | context (optional) | `ctx: DeviceContext` — last; gives `ctx.target` and GPU launches |

Outputs must precede inputs, or Python raises
`max.graph.KernelRegistrationError` with the file, line and column.

Get data through a `TileTensor`:

```mojo
comptime assert conforms_to(type_of(output), TileTensorable)
comptime dtype = type_of(output).dtype
comptime rank = type_of(output).rank
comptime assert type_of(x).rank == rank
var out_t = output.to_tile_tensor[dtype]()
var x_t = x.to_tile_tensor[dtype]().as_imm()     # inputs: immutable view
var shape = output.shape()                        # runtime shape (Coord)
```

The `comptime assert conforms_to(..., TileTensorable)` is required before
`to_tile_tensor`. Rank and dtype are compile-time, so assert them instead of
checking at run time. Then index the tile per `mojo-gpu-fundamentals`
(`comptime assert t.flat_rank == N` before `t[i, j]`).

**Legacy spelling** you will find in older code and blog posts:
`import compiler`, `@compiler.register`, `OutputTensor`/`InputTensor`
(aliases of `ManagedTensorSlice`), and a `target: StaticString` parameter.
The graph compiler now rejects the `target` parameter; read `ctx.target`
instead. In-tree MAX kernels still use `ManagedTensorSlice` (status:
internal); new ops should use the trait form above.

## Device dispatch

```mojo
comptime if ctx.target.is_cpu():
    cpu_path(out_t, x_t)
elif ctx.target.is_gpu():
    gpu_path(out_t, x_t, ctx)
else:
    raise Error("unsupported target: ", ctx.target.device_kind_label())
```

For elementwise work prefer `max.algorithm.elementwise`, which handles the
CPU threading and the GPU grid itself:

```mojo
elementwise[simd_width=get_kernel_simd_width[dtype, ctx.target]()](
    body, output.shape(), ctx
)
```

`body[width: Int, alignment: Int = 1](idx: Coord) {var}` loads and stores
`width` lanes at `idx`. Captures are by value (`{var}`), because on GPU the
closure is copied to the device.

## Launching your own GPU kernel

Inside `execute`, `ctx.enqueue_closure(kernel, grid_dim=..., block_dim=...)`
launches a capturing closure (upstream `vector_addition.mojo`):

```mojo
var n_dev = Int32(n)                         # Int is not device-passable
def kernel() {var out_t, var a_t, var b_t, var n_dev}:
    var tid = block_dim.x * block_idx.x + thread_idx.x
    if tid < Int(n_dev):
        out_t.store[width=1](Coord(tid), a_t.load[width=1](Coord(tid)) + b_t.load[width=1](Coord(tid)))
ctx.enqueue_closure(kernel, grid_dim=ceildiv(n, 256), block_dim=256)
```

`ctx.enqueue_function[kernel_fn](...)` (the form in `mojo-gpu-fundamentals`)
works too. Work enqueued on `ctx` runs on the device stream MAX gives the op;
the simple upstream ops return without synchronizing, while
`tensor_core_mma.mojo` synchronizes between its own internal phases.

## Compile-time parameters

Struct parameters receive Python's `parameters={...}`:

```mojo
@extensibility.register("add_constant")
struct AddConstant[value: Int]:           # read as Self.value
```

Allowed Python value types: `bool | int | float | str | DType`. Use them for
tile sizes, algorithm selectors (`matrix_multiplication.mojo` switches on a
`StaticString` algorithm name with `comptime if`), and `K` in top-k.
Each distinct value compiles a new specialization; keep the set small.

The internal user guide also lists a special `synchronous: Bool` parameter
that the graph compiler sets when it runs the kernel synchronously (status:
internal; not in the public docs).

## Fusible ops

An op that only maps elements can conform to an operation trait instead of
writing `execute`; the graph compiler can then fuse it into neighbouring
kernels, e.g. a matmul epilogue (`operation_traits.mojo`):

| Trait | `elementwise` signature |
|---|---|
| `ElementwiseUnaryOp` | `[dtype, width](x: SIMD[dtype, width]) -> SIMD[dtype, width]` |
| `ElementwiseUnaryMixedOp` | `[dtype, out_dtype, width](x) -> SIMD[out_dtype, width]` |
| `ElementwiseBinaryOp` | `[dtype, width](lhs, rhs) -> SIMD[dtype, width]` |
| `ElementwiseBinaryComparisonOp` | `[dtype, width](lhs, rhs) -> SIMD[.bool, width]` |

```mojo
@extensibility.register("add_one_elementwise")
struct AddOneElementwise(ElementwiseUnaryOp):
    @staticmethod
    def elementwise[dtype: DType, width: SIMDLength](x: SIMD[dtype, width]) -> SIMD[dtype, width]:
        return x + 1
```

An `execute`-based op always runs as its own kernel, even if it calls
`elementwise()` internally. Use `execute` when an output element depends on
other positions of the input, or when you need device-specific code.

## Shape functions

Needed only when an output dimension can't be derived from input dimensions
(its size depends on input *values*):

```mojo
@extensibility.register_shape_function("keep_positive")
def keep_positive_shape(x: Some[TileTensorable]) raises -> DynamicCoord[.int, 1]:
    var t = x.to_tile_tensor()
    var count = 0
    for i in range(Int(x.shape()[0])):
        if t[i] > 0:
            count += 1
    return DynamicCoord[.int, 1](count)
```

- A standalone `def`, not a struct method. Returns a `Coord`
  (`DynamicCoord[.int, rank]` when computed); an `IndexList` is rejected.
- Take `Some[Tensor]` when you need only shapes. `Some[TileTensorable]`
  lets you read elements, but on GPU MAX then copies that input to the host
  and blocks until the copy finishes.
- `ManagedTensorSlice`, `VariadicTensors` and their aliases are rejected
  here. Use `TensorTuple` for variadic inputs.

## Sources

- <https://max.modular.com/develop/build-custom-ops/> (MAX 26.8 docs)
- modular/modular @ d2c19f4acb126a0de9b2f555aad60716e4d422e7:
  `max/kernels/src/graph_compiler/extensibility/{decorators,platforms,operation_traits,tensor_arg_traits}.mojo`,
  `GraphCompiler/docs/ExtensibilityUserGuide.md`,
  `max/examples/custom_ops/kernels/{add_one,add_constant,vector_addition,keep_positive,matrix_multiplication}.mojo`
- Verified: the `add_constant` op in `SKILL.md` compiled and matched NumPy on
  CPU and an RTX 3090 (13×65 float32) with MAX 27.1.0.dev2026121718.
