#!/usr/bin/env python3
"""Report per-kernel AMDGPU resource usage for a Mojo program, without an AMD GPU.

Cross-compiles a Mojo file with `mojo build --target-accelerator <arch> --emit asm`,
which writes one `.amdgcn` sidecar per kernel, then reads each kernel's code-object
metadata (VGPR/AGPR/SGPR counts, spills, LDS and scratch bytes, wavefront size) and
prints a VGPR- and LDS-limited occupancy ESTIMATE.

The estimate follows the AMD ROCm workload-tuning guide for MI300X/MI350X: 512 VGPRs
per SIMD (EU) allocated in blocks of 16; LDS per CU is 64 KiB (gfx942) or 160 KiB
(gfx950). It ignores SGPRs, barriers and wave-slot limits other than --max-waves.
Treat it as a first-order check ("did my change double register use?"), not as
the value a profiler would report. Measure with rocprofv3/rocprof-compute on hardware.

Examples:
  scripts/amdgpu_kernel_resources.py kernel.mojo --arch gfx942
  scripts/amdgpu_kernel_resources.py kernel.mojo --arch gfx950 --mojo "pixi run mojo"
  scripts/amdgpu_kernel_resources.py --from-dir out/   # parse existing .amdgcn files
"""

from __future__ import annotations

import argparse
import math
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

LDS_BYTES = {"gfx90a": 64 * 1024, "gfx942": 64 * 1024, "gfx950": 160 * 1024}
FIELDS = (
    "vgpr_count",
    "agpr_count",
    "sgpr_count",
    "vgpr_spill_count",
    "sgpr_spill_count",
    "group_segment_fixed_size",
    "private_segment_fixed_size",
    "wavefront_size",
    "max_flat_workgroup_size",
)


def parse_amdgcn(text: str) -> list[dict]:
    """Parse the amdhsa.kernels metadata block of one .amdgcn/.s file."""
    meta = text.split("amdhsa.kernels:", 1)
    if len(meta) < 2:
        return []
    kernels = []
    # Each kernel entry starts with "  - ." at column 2.
    for chunk in re.split(r"\n  - (?=\.)", "\n" + meta[1]):
        entry: dict = {}
        for f in FIELDS:
            m = re.search(rf"\.{f}:\s+(\d+)", chunk)
            if m:
                entry[f] = int(m.group(1))
        m = re.search(r"\.name:\s+(\S+)", chunk)
        if m and "vgpr_count" in entry:
            entry["name"] = m.group(1)
            kernels.append(entry)
    # accum_offset lives in the kernel descriptor, not in the YAML metadata.
    for k in kernels:
        m = re.search(
            rf"\.amdhsa_kernel {re.escape(k['name'])}\n(?:.*\n)*?\s*\.amdhsa_accum_offset (\d+)",
            text,
        )
        if m:
            k["accum_offset"] = int(m.group(1))
    return kernels


def estimate(k: dict, arch: str, granule: int, max_waves: int) -> dict:
    vgprs = k["vgpr_count"]
    if k.get("agpr_count", 0) and "accum_offset" in k:
        # gfx90a+ unified file: AGPRs start at accum_offset.
        vgprs = max(vgprs, k["accum_offset"] + k["agpr_count"])
    alloc = max(granule, math.ceil(vgprs / granule) * granule)
    waves_vgpr = min(max_waves, 512 // alloc)
    out = {"vgprs_total": vgprs, "vgpr_alloc": alloc, "waves_per_simd_by_vgpr": waves_vgpr}
    lds = k.get("group_segment_fixed_size", 0)
    if lds and arch in LDS_BYTES:
        out["workgroups_per_cu_by_lds"] = LDS_BYTES[arch] // lds
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", nargs="?", help="Mojo file containing kernels launched via DeviceContext")
    ap.add_argument("--arch", default="gfx942", help="AMD target, e.g. gfx90a, gfx942, gfx950, gfx1100")
    ap.add_argument("--mojo", default="mojo", help='command that runs mojo, e.g. "pixi run mojo"')
    ap.add_argument("--from-dir", help="parse existing *.amdgcn files instead of compiling")
    ap.add_argument("--granule", type=int, default=16, help="VGPR allocation block (ROCm MI300X guide: 16)")
    ap.add_argument("--max-waves", type=int, default=8, help="wave-slot cap per SIMD used by the estimate")
    ap.add_argument("-I", dest="includes", action="append", default=[], help="extra import path")
    args = ap.parse_args()

    if args.from_dir:
        files = sorted(Path(args.from_dir).glob("*.amdgcn"))
    else:
        if not args.source:
            ap.error("source is required unless --from-dir is given")
        outdir = Path(tempfile.mkdtemp(prefix="amdgpu_res_"))
        cmd = shlex.split(args.mojo) + ["build", "--target-accelerator", args.arch, "--emit", "asm"]
        for inc in args.includes:
            cmd += ["-I", inc]
        cmd += ["-o", str(outdir / "out.s"), args.source]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            sys.stderr.write(r.stdout + r.stderr)
            return r.returncode
        files = sorted(outdir.glob("*.amdgcn"))
    if not files:
        print("no .amdgcn kernel files found (does the program launch a kernel?)", file=sys.stderr)
        return 1

    hdr = f"{'kernel':48} {'wave':>4} {'vgpr':>5} {'agpr':>5} {'sgpr':>5} {'spill':>5} {'lds_B':>7} {'scratch':>7} {'waves/SIMD*':>11} {'WG/CU(lds)*':>11}  (LDS-only bound)"
    print(hdr)
    print("-" * len(hdr))
    for f in files:
        text = f.read_text()
        tgt = re.search(r'\.amdgcn_target "[^"]*-(gfx\w+)"', text)
        # compile_info[..., target=...] calls in the source emit sidecars for
        # their own targets too; report only the requested arch.
        if tgt and not args.from_dir and tgt.group(1) != args.arch:
            continue
        for k in parse_amdgcn(text):
            e = estimate(k, args.arch, args.granule, args.max_waves)
            spill = k.get("vgpr_spill_count", 0) + k.get("sgpr_spill_count", 0)
            name = k["name"] if len(k["name"]) <= 48 else k["name"][:45] + "..."
            print(
                f"{name:48} {k.get('wavefront_size', 0):>4} {e['vgprs_total']:>5} {k.get('agpr_count', 0):>5} "
                f"{k.get('sgpr_count', 0):>5} {spill:>5} {k.get('group_segment_fixed_size', 0):>7} "
                f"{k.get('private_segment_fixed_size', 0):>7} {e['waves_per_simd_by_vgpr']:>11} "
                f"{e.get('workgroups_per_cu_by_lds', '-'):>11}"
            )
    print("* estimates; nonzero spill or scratch means registers went to memory.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
