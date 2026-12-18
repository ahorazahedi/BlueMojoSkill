#!/usr/bin/env python3
"""Compare two std.benchmark Bench CSV files (written with `-o FILE`).

Rows are joined on the `name` column. For every name present in both files
the script prints baseline and candidate `met (ms)` and the speedup
(baseline / candidate, > 1 means the candidate is faster). Throughput columns
present in both files are compared the same way (candidate / baseline).

Bench writes one row per repetition (`-r N`); repeated names are reduced with
the median before comparing, so pass `-r 5` or more to both runs if you want
the comparison to be robust to noise.

Example:
  mojo run bench.mojo -- -r 5 -o base.csv     # before the change
  mojo run bench.mojo -- -r 5 -o new.csv      # after the change
  bench_compare.py base.csv new.csv --threshold 0.03
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from collections import defaultdict


def load(path: str) -> tuple[dict[str, dict[str, float]], list[str]]:
    rows: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        cols = [c for c in (reader.fieldnames or []) if c not in ("name", "iters")]
        for r in reader:
            for c in cols:
                try:
                    rows[r["name"]][c].append(float(r[c]))
                except (TypeError, ValueError):
                    pass  # N/A cells
    med = {n: {c: statistics.median(v) for c, v in d.items()} for n, d in rows.items()}
    return med, cols


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("baseline")
    p.add_argument("candidate")
    p.add_argument("--threshold", type=float, default=0.02,
                   help="relative change treated as noise (default 0.02 = 2%%)")
    a = p.parse_args(argv)

    base, bcols = load(a.baseline)
    cand, ccols = load(a.candidate)
    tcol = "met (ms)"
    extra = [c for c in bcols if c in ccols and c != tcol]
    names = [n for n in base if n in cand]
    if not names:
        print("no common benchmark names", file=sys.stderr)
        return 1
    w = max(len(n) for n in names)
    print(f"{'name':<{w}}  {'base ms':>12}  {'cand ms':>12}  {'speedup':>8}  verdict")
    for n in names:
        b, c = base[n][tcol], cand[n][tcol]
        s = b / c if c > 0 else float("inf")
        verdict = "same" if abs(s - 1) <= a.threshold else ("faster" if s > 1 else "SLOWER")
        line = f"{n:<{w}}  {b:12.6g}  {c:12.6g}  {s:8.3f}  {verdict}"
        for col in extra:
            if col in base[n] and col in cand[n] and base[n][col] > 0:
                line += f"  [{col}: x{cand[n][col] / base[n][col]:.3f}]"
        print(line)
    for n in base:
        if n not in cand:
            print(f"only in baseline: {n}")
    for n in cand:
        if n not in base:
            print(f"only in candidate: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
