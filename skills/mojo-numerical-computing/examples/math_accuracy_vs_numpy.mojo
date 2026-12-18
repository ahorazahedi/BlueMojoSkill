# BlueMojoSkill example: measure std.math accuracy (max ULP error) against NumPy float64
# Skill: mojo-numerical-computing
# Status: verified
# Verified-on: Intel i5-13400 (AVX2), Mojo 1.4.0.dev2026121718, NumPy 2.5.5 (pixi env)
# Requires: cpu (+ numpy)
# Run: pixi run mojo run skills/mojo-numerical-computing/examples/math_accuracy_vs_numpy.mojo
#
# Needs `numpy` importable from the Python that Mojo embeds (external). Python
# interop syntax: see the mojo-python-interop skill.

from std.math import exp, log, sin, tanh, erf, ulp, isfinite
from std.python import Python, PythonObject

comptime NPTS = 4001


def ulp_err64(got: Float64, expected: Float64) -> Float64:
    if got == expected:
        return 0
    return abs(got - expected) / ulp(expected)


def ulp_err32(got: Float32, expected: Float64) -> Float64:
    """Error in float32 ULPs against a float64 reference."""
    var e32 = Float32(expected)
    return abs(Float64(got) - expected) / Float64(ulp(e32))


def check_fn(
    name: String,
    lo: Float64,
    hi: Float64,
    np: PythonObject,
    npf: PythonObject,
    f64: Some[def(Float64) -> Float64],
    f32: Some[def(Float32) -> Float32],
    max_ulp: Float64,
) raises:
    var xs = np.linspace(lo, hi, NPTS)
    var ref_vals = npf(xs)
    var worst64 = Float64(0)
    var worst32 = Float64(0)
    for i in range(NPTS):
        var x = Float64(py=xs[i])
        var r = Float64(py=ref_vals[i])
        worst64 = max(worst64, ulp_err64(f64(x), r))
        # float32: reference is numpy float64 evaluated at the *rounded* input
        var x32 = Float32(x)
        var r32 = Float64(py=npf(Float64(x32)))
        if not isfinite(Float32(r32)) or abs(Float32(r32)) < 1.17549435e-38:
            continue  # outside float32's normal range: skip, not an error
        worst32 = max(worst32, ulp_err32(f32(x32), r32))
    print(t"{name} [{lo}, {hi}]  max ulp f64: {worst64}  f32: {worst32}")
    if worst64 > max_ulp or worst32 > max_ulp:
        raise Error(t"{name} exceeds {max_ulp} ulp")


def main() raises:
    var np = Python.import_module("numpy")
    print("numpy", String(py=np.__version__))
    check_fn(
        "exp", -80.0, 80.0, np, np.exp, lambda x: exp(x), lambda x: exp(x), 8
    )
    check_fn(
        "log", 1e-3, 1e4, np, np.log, lambda x: log(x), lambda x: log(x), 8
    )
    check_fn(
        "sin", -1e4, 1e4, np, np.sin, lambda x: sin(x), lambda x: sin(x), 8
    )
    check_fn(
        "tanh",
        -20.0,
        20.0,
        np,
        np.tanh,
        lambda x: tanh(x),
        lambda x: tanh(x),
        4,
    )
    # numpy has no erf ufunc; use math.erf through Python for a spot check
    var pymath = Python.import_module("math")
    var worst = Float64(0)
    for i in range(NPTS):
        var x = -5.0 + 10.0 * Float64(i) / Float64(NPTS - 1)
        worst = max(worst, ulp_err64(erf(x), Float64(py=pymath.erf(x))))
    print("erf   [-5, 5]  max ulp f64:", worst)
    if worst > 4:
        raise Error("erf exceeds 4 ulp")
    # Range edges: std.math.exp overflows/underflows earlier than libm and
    # returns 0 instead of subnormals (measured on this toolchain).
    print(
        "exp(88.5f32) =",
        exp(Float32(88.5)),
        " numpy:",
        np.exp(np.float32(88.5)),
    )
    print("exp(709.5)   =", exp(Float64(709.5)), " numpy:", np.exp(709.5))
    print("exp(-720.0)  =", exp(Float64(-720.0)), " numpy:", np.exp(-720.0))
    print("all within tolerance")
