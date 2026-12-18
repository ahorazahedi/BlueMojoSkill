# BlueMojoSkill example: Mojo shared library exported to a Rust host (@export + abi(.c))
# Skill: mojo-rust-interop
# Status: verified
# Verified-on: x86-64 Linux CPU, Mojo 1.4.0.dev2026121718, rustc 1.100.1
# Requires: cpu (+ cargo)
# Run: skills/mojo-rust-interop/scripts/build.sh rust-calls-mojo
#      (build.rs runs "mojo build --emit shared-lib"; a shared lib must not define main())
from std.ffi import c_char, c_int, c_size_t, CStringSpan, external_call
from std.math import sqrt
from std.memory.alloc import alloc, dealloc, Allocation, Layout
from std.runtime import initialize_runtime
from max.algorithm import parallelize

comptime RO[T: AnyType] = Pointer[T, ImmUntrackedOrigin]
comptime RW[T: AnyType] = Pointer[T, MutUntrackedOrigin]


@fieldwise_init
struct Vec3(RegisterPassable):  # == #[repr(C)] struct Vec3 { x, y, z: f64 }
    var x: Float64
    var y: Float64
    var z: Float64


@export("mojo_dot")
def mojo_dot(a: RO[Float64], b: RO[Float64], n: c_size_t) abi(.c) -> Float64:
    var total: Float64 = 0
    var sa = Span(unsafe_ptr=a, length=Int(n))
    var sb = Span(unsafe_ptr=b, length=Int(n))
    for i in range(Int(n)):
        total += sa[i] * sb[i]
    return total


@export("mojo_vec3_norm")
def mojo_vec3_norm(v: Vec3) abi(.c) -> Float64:
    return sqrt(v.x * v.x + v.y * v.y + v.z * v.z)


@export("mojo_vec3_add")
def mojo_vec3_add(a: Vec3, b: Vec3) abi(.c) -> Vec3:
    return Vec3(a.x + b.x, a.y + b.y, a.z + b.z)


@export("mojo_upper")
def mojo_upper(s: RO[c_char]) abi(.c) -> RW[c_char]:
    """Returns a NEW Mojo-allocated C string; free it with mojo_string_free."""
    var bytes = CStringSpan(unsafe_from_ptr=s).as_bytes()
    var n = len(bytes)
    var out = alloc(Layout[c_char](length=n + 1)).unsafe_leak()
    for i in range(n):
        var ch = bytes[i]
        if ch >= UInt8(ord("a")) and ch <= UInt8(ord("z")):
            ch -= 32
        out.unsafe_offset(i)[] = c_char(ch)
    out.unsafe_offset(n)[] = 0
    return out


@export("mojo_string_free")
def mojo_string_free(s: RW[c_char]) abi(.c):
    var n = Int(external_call["strlen", c_size_t](s))
    dealloc(Allocation(unsafe_owned_ptr=s, layout=Layout[c_char](length=n + 1)))


comptime MapFn = def(Float64) thin abi(.c) -> Float64


@export("mojo_map_inplace")
def mojo_map_inplace(x: RW[Float64], n: c_size_t, f: MapFn) abi(.c):
    """Calls a Rust `extern "C" fn(f64) -> f64` on every element."""
    var s = Span(unsafe_ptr=x, length=Int(n))
    for i in range(Int(n)):
        s[i] = f(s[i])


def _parse_positive(text: String) raises -> Int:
    var v = Int(text)  # raises on bad input
    if v <= 0:
        raise Error("not positive")
    return v


@export("mojo_parse_positive")
def mojo_parse_positive(s: RO[c_char], out_value: RW[Int64]) abi(.c) -> c_int:
    """An abi(.c) export can't raise: convert Mojo errors to a status code."""
    try:
        var text = String(from_utf8=CStringSpan(unsafe_from_ptr=s).as_bytes())
        out_value[] = Int64(_parse_positive(text))
        return 0
    except:
        return 1


@export("mojo_parallel_square")
def mojo_parallel_square(x: RW[Float64], n: c_size_t) abi(.c):
    initialize_runtime()  # no Mojo main() ran in a Rust host

    def body(i: Int) {imm x}:
        x.unsafe_offset(i)[] = x.unsafe_offset(i)[] * x.unsafe_offset(i)[]

    parallelize(body, Int(n))
