# Mojo ops in PyTorch (`max.experimental.torch`)

> **Status: experimental** (marked so by Modular; may change between
> releases). **Not run here** — torch was not installed in the verification
> environment. Everything below is from the MAX 26.8 docs and the upstream
> examples at the pinned commit.

The Mojo kernel is the same `@extensibility.register` struct as for MAX
graphs ([kernel-api.md](kernel-api.md)). Only the Python side changes.

## `CustomOpLibrary`

```python
from pathlib import Path
import torch
from max.experimental.torch import CustomOpLibrary

ops = CustomOpLibrary(Path(__file__).parent / "operations")   # package dir

@torch.compile                                   # optional (upstream grayscale.py)
def grayscale(pic: torch.Tensor) -> torch.Tensor:
    out = pic.new_empty(pic.shape[:-1])          # caller allocates the output
    ops.grayscale(out, pic)                      # outputs first, written in place
    return out

add10 = ops.add_constant_custom[{"value": 10}]   # compile-time parameters
y = torch.zeros_like(x); add10(y, x)
```

- **Destination-passing style**: each `Output` argument of `execute` maps to
  a `torch.Tensor` you allocate and pass first; each `Input` maps to an input
  tensor. Nothing is returned.
- Parameters are bound by indexing the op with a dict, giving a new callable
  per parameter set.
- The op runs where the tensors live (`"cuda"` or `"cpu"`); the GPU must be
  MAX-supported (<https://mojolang.org/docs/requirements/>).
- The constructor accepts a package path, a `.mojoc`, or a `KernelLibrary`.
- The package compiles when the script runs; there is no separate build step.

## `@graph_op`

`max.experimental.torch.graph_op` wraps a function written with built-in
`max.graph.ops` (no Mojo) as a PyTorch op, also destination-passing. It
compiles on first call per input shape (upstream `torch-grayscale.py`,
`graph.py`). Use it to prototype; move to a Mojo op when you need a custom
kernel.

## Install

```bash
pixi add max pytorch numpy           # conda-forge pytorch (upstream pixi.toml)
uv add "max[all]" torch numpy        # docs' uv form
```

## Checks before trusting results

- Compare against the PyTorch reference op with `torch.testing.assert_close`.
- Verify `out.shape`: as with MAX graphs, the kernel can write past or short
  of the buffer you allocated without an error.
- Time with CUDA events or `torch.cuda.synchronize()` around the call; the
  first call includes compilation.

## Sources

- <https://max.modular.com/develop/custom-kernels-pytorch/> (MAX 26.8)
- <https://max.modular.com/api/python/generated/max.experimental.torch.CustomOpLibrary/>
- modular/modular @ d2c19f4acb126a0de9b2f555aad60716e4d422e7:
  `max/examples/pytorch_custom_ops/{addition,grayscale,torch-grayscale,graph}.py`,
  `max/examples/pytorch_custom_ops/operations/add_custom.mojo`,
  `max/examples/pytorch_custom_ops/pixi.toml`
