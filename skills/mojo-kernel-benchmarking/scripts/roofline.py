#!/usr/bin/env python3
"""Roofline / percent-of-peak calculator for a measured kernel.

Given the bytes a kernel must move, the flops it performs and its measured
time, print achieved GB/s and GFLOP/s, arithmetic intensity, the roofline
bound at that intensity, which roof applies, and the percentage of it reached.

Peaks are datasheet numbers (or your own measured ceilings, which are better:
e.g. a large device-to-device copy for bandwidth). Only one preset is shipped,
for the hardware this repo verified on; pass --peak-gbs/--peak-gflops for
anything else.

Examples:
  # reduction of 32 Mi floats in 0.1565 ms
  roofline.py --bytes $((4*(1<<25))) --flops $((1<<25)) --time-ms 0.1565 --device rtx3090
  # 2048^3 SGEMM in 1.345 ms
  roofline.py --bytes $((3*4*2048*2048)) --flops $((2*2048**3)) --time-ms 1.345 --device rtx3090
  # custom peaks
  roofline.py --bytes 1e9 --flops 1e9 --time-ms 2 --peak-gbs 2039 --peak-gflops 19500
"""

from __future__ import annotations

import argparse
import sys

# name: (peak DRAM GB/s, peak FP32 non-tensor GFLOP/s, source)
PRESETS = {
    "rtx3090": (
        936.0,
        35580.0,
        "NVIDIA Ampere GA102 GPU Architecture whitepaper (RTX 3090: "
        "936 GB/s, 35.6 TFLOPS FP32 at 1695 MHz boost)",
    ),
}


def parse_num(s: str) -> float:
    return float(eval(s, {"__builtins__": {}}, {}))  # allows 2*2048**3


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--bytes", required=True, type=parse_num,
                   help="minimum bytes the kernel must move to/from DRAM")
    p.add_argument("--flops", default="0", type=parse_num,
                   help="floating-point operations (FMA = 2)")
    p.add_argument("--time-ms", required=True, type=float,
                   help="measured kernel time in milliseconds (mean or median)")
    p.add_argument("--device", choices=sorted(PRESETS),
                   help="use a datasheet preset")
    p.add_argument("--peak-gbs", type=float, help="peak bandwidth, GB/s (1e9)")
    p.add_argument("--peak-gflops", type=float, help="peak compute, GFLOP/s")
    a = p.parse_args(argv)

    peak_gbs, peak_gflops, src = None, None, "user-supplied"
    if a.device:
        peak_gbs, peak_gflops, src = PRESETS[a.device]
    if a.peak_gbs:
        peak_gbs = a.peak_gbs
    if a.peak_gflops:
        peak_gflops = a.peak_gflops
    if peak_gbs is None or (a.flops > 0 and peak_gflops is None):
        p.error("need --device or --peak-gbs (and --peak-gflops when --flops > 0)")

    t = a.time_ms * 1e-3
    gbs = a.bytes / t / 1e9
    print(f"achieved bandwidth : {gbs:10.1f} GB/s  ({100 * gbs / peak_gbs:5.1f}% of {peak_gbs:g})")
    if a.flops > 0:
        gflops = a.flops / t / 1e9
        ai = a.flops / a.bytes
        ridge = peak_gflops / peak_gbs
        bound = min(peak_gflops, ai * peak_gbs)
        roof = "memory" if ai < ridge else "compute"
        print(f"achieved compute   : {gflops:10.1f} GFLOP/s ({100 * gflops / peak_gflops:5.1f}% of {peak_gflops:g})")
        print(f"arith. intensity   : {ai:10.3f} flop/byte (ridge point {ridge:.2f})")
        print(f"roofline bound     : {bound:10.1f} GFLOP/s -> {roof}-bound; "
              f"reached {100 * gflops / bound:5.1f}% of the roof")
    if gbs > peak_gbs:
        print("warning: above DRAM peak -> working set is cache-resident or bytes are over-counted")
    print(f"peaks from: {src}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
