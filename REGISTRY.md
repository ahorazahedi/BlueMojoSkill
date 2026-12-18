# Skill registry

Every skill in BlueMojoSkill, who owns which topic, and what each one builds
on. Before adding content, find the owner here and put it there; elsewhere,
link to it.

## Skills

| Skill | Source | Owns | Depends on | Verified on |
|---|---|---|---|---|
| `mojo-syntax` | upstream | Current Mojo syntax, origins, pointers, closures, `match`, idiomatic-review rules | — | (Modular) |
| `mojo-gpu-fundamentals` | upstream | GPU programming model: `DeviceContext`, `TileTensor`, launch, shared memory, warps | `mojo-syntax` | (Modular) |
| `mojo-python-interop` | upstream | Python ↔ Mojo, extension modules | `mojo-syntax` | (Modular) |
| `new-modular-project` | upstream | pixi/uv/pip/conda setup, channels | — | (Modular) |
| `import-model`, `migrate-max-v2-to-v3`, `debug-model`, `serve-model`, `benchmark-model`, `profile-model`, `eval-model` | upstream | MAX model lifecycle | `new-modular-project` | (Modular) |
| [`mojo-cpu-optimization`](skills/mojo-cpu-optimization/SKILL.md) | custom | SIMD, `vectorize`, `parallelize`, cache blocking, threads, asm inspection | `mojo-syntax` | i5-13400 (AVX2) |
| [`mojo-numerical-computing`](skills/mojo-numerical-computing/SKILL.md) | custom | Floating point, `std.math` accuracy and edge cases, stable algorithms, RNG, tolerances | `mojo-syntax`, `mojo-cpu-optimization` | i5-13400 |
| [`mojo-gpu-optimization`](skills/mojo-gpu-optimization/SKILL.md) | custom | Vendor-neutral kernel performance: roofline reasoning for kernels (arithmetic intensity, which bound), coalescing, tiling, bank conflicts, occupancy, reductions | `mojo-gpu-fundamentals` | RTX 3090 |
| [`mojo-nvidia-optimization`](skills/mojo-nvidia-optimization/SKILL.md) | custom | NVIDIA arch dispatch, tensor cores, cp.async/TMA, clusters, Nsight | `mojo-gpu-optimization` | RTX 3090; sm_90a/sm_100a compile-only |
| [`mojo-amd-optimization`](skills/mojo-amd-optimization/SKILL.md) | custom | AMD support matrix, wave64, MFMA/WMMA, LDS, buffer loads, rocprof | `mojo-gpu-optimization` | compile-only (gfx942/gfx950/gfx1100) |
| [`mojo-metal-optimization`](skills/mojo-metal-optimization/SKILL.md) | custom | Apple GPU support matrix and limits, SIMD-groups, unified memory, Xcode tools | `mojo-gpu-optimization` | compile-only (apple-m1/m4/m5) |
| [`mojo-kernel-benchmarking`](skills/mojo-kernel-benchmarking/SKILL.md) | custom | `std.benchmark`, GPU timing, statistics, roofline measurement (% of peak, `scripts/roofline.py`), benchmarking pitfalls | `mojo-syntax`, `mojo-gpu-fundamentals` | i5-13400, RTX 3090 |
| [`mojo-rust-interop`](skills/mojo-rust-interop/SKILL.md) | custom | C-ABI interop with Rust in both directions, linking, ownership across FFI | `mojo-syntax` | Linux x86-64, rustc 1.100 |
| [`mojo-code-migration`](skills/mojo-code-migration/SKILL.md) | custom | Old Mojo → current (breaking-change table, scanner); Python/C++/CUDA/Rust → Mojo | `mojo-syntax`, `mojo-gpu-fundamentals` | Linux x86-64 |
| [`mojo-max-custom-ops`](skills/mojo-max-custom-ops/SKILL.md) | custom | Mojo kernels as MAX graph / eager / PyTorch custom ops | `mojo-gpu-fundamentals` | i5-13400, RTX 3090 |
| [`mojo-bioinformatics`](skills/mojo-bioinformatics/SKILL.md) | custom | FASTQ/FASTA IO, k-mers, 2-bit encoding, edit distance, Smith-Waterman | `mojo-cpu-optimization` | i5-13400 |

"compile-only" means the code was cross-compiled for that target and its
generated assembly inspected, but never run on the hardware.

## Dependency map

```mermaid
graph TD
  syntax[mojo-syntax]:::up --> gpuf[mojo-gpu-fundamentals]:::up
  syntax --> pyi[mojo-python-interop]:::up
  syntax --> cpu[mojo-cpu-optimization]
  syntax --> rust[mojo-rust-interop]
  syntax --> mig[mojo-code-migration]
  cpu --> num[mojo-numerical-computing]
  cpu --> bio[mojo-bioinformatics]
  gpuf --> gpu[mojo-gpu-optimization]
  gpu --> nv[mojo-nvidia-optimization]
  gpu --> amd[mojo-amd-optimization]
  gpu --> metal[mojo-metal-optimization]
  gpuf --> ops[mojo-max-custom-ops]
  gpuf --> bench[mojo-kernel-benchmarking]
  bench -.used by.-> cpu & gpu & bio & ops
  newp[new-modular-project]:::up --> maxlife[MAX model lifecycle skills]:::up
  classDef up fill:#eee,stroke:#999
```

Grey nodes are upstream Modular skills (`upstream/modular-skills/`).

## Topic owners for common questions

| Question | Owner |
|---|---|
| "Does this syntax still compile?" | `mojo-syntax`, then `mojo-code-migration` for old code |
| "How do I launch a kernel / allocate device memory?" | `mojo-gpu-fundamentals` |
| "Why is my kernel slow?" | `mojo-gpu-optimization`, then the vendor skill |
| "How do I time this correctly?" | `mojo-kernel-benchmarking` |
| "Is this result accurate enough?" | `mojo-numerical-computing` |
| "Where is `parallelize`?" | `mojo-cpu-optimization` (it moved to `max.algorithm`) |
| "How do I call a C or Rust library?" | `mojo-rust-interop` |
| "How do I use my kernel from Python / PyTorch / a MAX model?" | `mojo-max-custom-ops`; plain Python bindings: `mojo-python-interop` |
| "How do I profile a served model?" | upstream `profile-model` |
