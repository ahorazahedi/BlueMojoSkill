# Python side of a custom op

Three ways to call a registered Mojo op. All need the kernels as a Mojo
package (directory with `__init__.mojo`, which may be empty) or a precompiled
`.mojoc`.

| API | Use when | Notes |
|---|---|---|
| `ops.custom(...)` inside a `Graph` | Building a MAX graph/model | You spell `out_types` by hand |
| `custom_op.declare(...)` | Reusable op callable eagerly **and** as a graph `forward` | Validates signature, compiles once |
| `F.custom(...)` eagerly, undeclared | Quick experiments only | Compiles a graph on first call (slow; cached) |

## `ops.custom` / `ops.inplace_custom`

```python
from max.graph import DeviceRef, Graph, TensorType, ops

ops.custom(
    name: str,                         # the @extensibility.register name
    device: Device | DeviceRef,        # kernel sees it as ctx.target
    values: Sequence[Value],           # inputs, in execute() order
    out_types: Sequence[Type],         # outputs, in execute() order
    parameters: Mapping[str, bool | int | float | str | DType] | None = None,
) -> list[Value]
```

`custom_extensions=[path]` goes on `Graph(...)`. Full flow (upstream
`addition.py`):

```python
device = CPU() if accelerator_count() == 0 else Accelerator()
dev = DeviceRef.from_device(device)
graph = Graph("addition",
    forward=lambda x: ops.custom(name="add_one", device=dev, values=[x],
        out_types=[TensorType(x.dtype, x.tensor.shape, dev)])[0].tensor,
    input_types=[TensorType(DType.float32, [rows, cols], device=dev)],
    custom_extensions=[Path(__file__).parent / "kernels"])
session = InferenceSession(devices=[device])
model = session.load(graph)          # or: session.init(session.compile(graph))
out = model.execute(Buffer.from_numpy(x).to(device))[0].to(CPU()).to_numpy()
```

### In-place ops

`ops.inplace_custom(name, device, values, out_types=None, parameters=None)`
requires at least one `BufferValue` among `values` (else `TypeError`); the
Mojo side takes it as `Some[MutableInput & Tensor]`.

### Parameters

`parameters={"value": 5}` binds the struct parameter `[value: Int]`. Each new
value is a new compiled specialization.

## `custom_op.declare`

```python
from max.functional import custom_op

rows, cols = custom_op.Symbols("rows", "cols")
add_one = custom_op.declare(
    "add_one",
    inputs={"x": custom_op.TemplateType(DType.float32, [rows, cols])},
    outputs=[custom_op.TemplateType(DType.float32, [rows, cols])],
    custom_extensions=[kernels_dir],
    # parameters={...}   optional; None declares a param without a value
)
y = add_one(Tensor.from_dlpack(x_np).to(device))          # eager
graph = Graph("g", forward=add_one, input_types=[...])     # graph
```

- `inputs` is ordered and keyed by names used in errors and as call
  keywords; order must match `execute`.
- `Symbol` dims are bound by inputs and reused in outputs. A `Symbol` that no
  input binds means "data-dependent": the kernel must register a shape
  function, or `declare` raises.
- `custom_op.Param("name")` puts a kernel parameter into a dim expression
  (`Param("g") // 2`). `custom_op.DTypeVar("T")` makes inputs agree on dtype.
- `op[{"k": 8}]` returns a copy specialized with more parameters;
  `op.is_complete` tells whether every parameter has a value.
- Calls check dtype, rank and sizes. There is **no broadcasting**, inputs must
  share a device, and eager `Tensor`s can't be mixed with graph values in one
  call.

## Output shapes are not checked

MAX allocates outputs from `out_types` / the declared template and does not
compare them with what the kernel writes. An understated output gives a
truncated result or an out-of-bounds write. Derive output types from input
types, and assert `result.shape == expected.shape` in tests (the upstream
`declared_addition.py` does).

## Packaging

| Form | Accepted by `custom_extensions` | Use |
|---|---|---|
| Package directory with `__init__.mojo` | yes; recompiled when the graph/session is built | development |
| `.mojoc` from `mojo precompile <dir> -o ops.mojoc` | yes | shipping without sources |
| Single `.mojo` file, `.mojopkg` | no | — |

A precompiled package is tied to the compiler version that built it, so build
it with the same `max`/`mojo` release the user runs (`mojo precompile --help`).

## Debugging checklist

1. `KernelRegistrationError` → signature problem (argument order, traits);
   the message gives file:line:col.
2. "No kernel registered" style failures → op name mismatch, wrong
   `custom_extensions` path, or no registration for the device's platform.
3. Wrong values but right shape → test the kernel body alone with a Mojo
   unit test (`std.testing`), on CPU first.
4. Version mismatch errors → `max` and `mojo` from different channels; see
   upstream `new-modular-project` ("Version alignment with MAX").

## Sources

- <https://max.modular.com/develop/build-custom-ops/> (MAX 26.8 docs)
- modular/modular @ d2c19f4acb126a0de9b2f555aad60716e4d422e7:
  `max/python/max/graph/ops/custom.py` (`custom`, `inplace_custom`),
  `max/python/max/functional/custom_op.py` (`declare`, `Symbol`, `Param`,
  `DTypeVar`, `CustomOp.__getitem__`, `is_complete`),
  `max/examples/custom_ops/{addition,declared_addition,parametric_addition,keep_positive}.py`
- `mojo precompile --help`, Mojo 1.4.0.dev2026121718
