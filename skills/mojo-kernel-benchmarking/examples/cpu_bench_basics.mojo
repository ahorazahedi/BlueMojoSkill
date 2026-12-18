# BlueMojoSkill example: std.benchmark Bench on CPU -- dead-code elimination, keep/black_box, CSV output
# Skill: mojo-kernel-benchmarking
# Status: verified
# Verified-on: x86-64 host of the RTX 3090 box, Mojo 1.4.0.dev2026121718
# Requires: cpu
# Run: pixi run mojo run skills/mojo-kernel-benchmarking/examples/cpu_bench_basics.mojo -- -o /tmp/cpu_bench.csv
#
# Bench parses its own CLI flags: -o FILE (CSV via dump_report), -r N
# (repetitions), --format csv|tabular|table, --no-progress, --verbose, -t (test
# mode: run each bench body once, no timing).

from std.benchmark import (
    Bench,
    BenchConfig,
    Bencher,
    BenchId,
    BenchMetric,
    ThroughputMeasure,
    black_box,
    keep,
)

comptime N = 1 << 16


def dot(a: List[Float32], b: List[Float32]) -> Float32:
    var s: Float32 = 0
    for i in range(len(a)):
        s += a[i] * b[i]
    return s


def main() raises:
    var a = List[Float32](length=N, fill=1.5)
    var b = List[Float32](length=N, fill=2.0)

    # Correctness first.
    var expect = Float32(N) * 3.0
    if dot(a, b) != expect:
        raise Error("dot product is wrong")

    var bench = Bench(BenchConfig(max_iters=10_000, num_warmup_iters=100))

    # WRONG: the result is unused and the inputs are visible to the
    # optimizer, so the loop may be deleted or hoisted; the timing can
    # collapse to (near) zero.
    @inline(.always)
    def bench_dce(mut bencher: Bencher) raises {imm}:
        @inline(.always)
        def body() {imm}:
            _ = dot(a, b)

        bencher.iter(body)

    # CORRECT: black_box the inputs so they are opaque, keep() the result so
    # the computation has an observable use.
    @inline(.always)
    def bench_kept(mut bencher: Bencher) raises {imm}:
        @inline(.always)
        def body() {imm}:
            var r = dot(black_box(a), black_box(b))
            keep(r)

        bencher.iter(body)

    var measures: List[ThroughputMeasure] = [
        ThroughputMeasure(BenchMetric.bytes, 2 * N * 4),
        ThroughputMeasure(BenchMetric.flops, 2 * N),
    ]
    bench.bench_function(bench_dce, BenchId("dot", "no_keep"), measures)
    bench.bench_function(bench_kept, BenchId("dot", "keep_black_box"), measures)

    # Per-benchmark statistics live in bench.info_vec[i].result (a Report):
    # mean/min/max/duration/iters. There is no median or stddev in Report.
    for ref info in bench.info_vec:
        print(
            t"{info.name}: mean={info.result.mean(unit='ns')} ns"
            t" min={info.result.min(unit='ns')} ns iters={info.result.iters()}"
            t" batches={len(info.result.runs)}"
        )

    # Prints the table; also writes CSV if -o FILE was given (or out_file set).
    bench.dump_report()
