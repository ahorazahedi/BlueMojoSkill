# BlueMojoSkill example: Mojo calls a Rust cdylib/staticlib (scalars, buffers, structs, strings, callback, errors, handle)
# Skill: mojo-rust-interop
# Status: verified
# Verified-on: x86-64 Linux CPU, Mojo 1.4.0.dev2026121718, rustc 1.100.1
# Requires: cpu (+ cargo)
# Run: skills/mojo-rust-interop/scripts/build.sh mojo-calls-rust
#      (cargo build --release in rustlib/, then mojo build with -Xlinker flags)
from std.ffi import external_call, c_char, c_int, c_size_t, CStringSpan
from std.memory import MutOpaquePointer
from std.testing import assert_equal, assert_almost_equal, assert_true

comptime Ctx = MutOpaquePointer[MutUntrackedOrigin]
comptime RustStr = Optional[Pointer[c_char, MutUntrackedOrigin]]
comptime CounterHandle = Optional[MutOpaquePointer[MutUntrackedOrigin]]


@fieldwise_init
struct Pair(RegisterPassable):
    var a: Int32
    var b: Int32


@fieldwise_init
struct Vec3(RegisterPassable):
    var x: Float64
    var y: Float64
    var z: Float64


@fieldwise_init
struct SumState:
    var total: Float64
    var calls: Int


def on_value(v: Float64, ctx: Ctx) abi(.c):
    var st = ctx.unsafe_bitcast[SumState]()
    st[].total += v
    st[].calls += 1


def main() raises:
    # scalars
    assert_equal(external_call["rs_add_i32", c_int](c_int(40), c_int(2)), 42)

    # buffers
    var a = List[Float64](length=1000, fill_with=lambda i: Float64(i))
    var b = List[Float64](length=1000, fill=2.0)
    var d = external_call["rs_dot", Float64](
        a.unsafe_ptr(), b.unsafe_ptr(), c_size_t(len(a))
    )
    assert_almost_equal(d, 999000.0)
    var x = List[Float32](length=4, fill=1.5)
    external_call["rs_scale_inplace", NoneType](
        x.unsafe_ptr(), c_size_t(len(x)), Float32(2.0)
    )
    assert_equal(x[3], 3.0)

    # structs
    var p = external_call["rs_pair_swap", Pair](Pair(1, 2))
    assert_equal(p.a, 2)
    assert_almost_equal(
        external_call["rs_vec3_norm", Float64](Vec3(1.0, 2.0, 2.0)), 3.0
    )
    var c = external_call["rs_vec3_cross", Vec3](Vec3(1, 0, 0), Vec3(0, 1, 0))
    assert_equal(c.z, 1.0)

    # strings
    var name = String("Mojo ✓")
    assert_equal(
        external_call["rs_char_count", Int64](name.as_c_string_span()), 6
    )
    var text = String("Interoperability")
    var span = text.as_bytes()
    assert_equal(
        external_call["rs_count_vowels", c_size_t](
            span.unsafe_ptr(), c_size_t(len(span))
        ),
        7,
    )
    var greeting = external_call["rs_greet", RustStr](name.as_c_string_span())
    guard case .some(gp) = greeting else:
        raise Error("rs_greet returned null")
    var owned = String(from_utf8=CStringSpan(unsafe_from_ptr=gp).as_bytes())
    external_call["rs_string_free", NoneType](gp)  # Rust allocated -> Rust frees
    assert_equal(owned, "Hello, Mojo ✓ from Rust!")

    # callback + context
    var st = SumState(0.0, 0)
    external_call["rs_for_each", NoneType](
        a.unsafe_ptr(), c_size_t(10), on_value, Pointer(to=st)
    )
    assert_equal(st.calls, 10)
    assert_almost_equal(st.total, 45.0)

    # error codes; panic caught inside Rust
    var q: Int64 = 0
    assert_equal(external_call["rs_checked_div", c_int](Int64(9), Int64(2), Pointer(to=q)), 0)
    assert_equal(q, 4)
    assert_equal(external_call["rs_checked_div", c_int](Int64(1), Int64(0), Pointer(to=q)), 1)
    assert_equal(
        external_call["rs_checked_div", c_int](Int64.min, Int64(-1), Pointer(to=q)), 2
    )

    # opaque handle owned by Rust
    var h = external_call["rs_counter_new", CounterHandle]()
    guard case .some(hp) = h else:
        raise Error("rs_counter_new returned null")
    _ = external_call["rs_counter_add", Float64](hp, Float64(1.0))
    var mean = external_call["rs_counter_add", Float64](hp, Float64(3.0))
    external_call["rs_counter_free", NoneType](hp)
    assert_equal(mean, 2.0)

    print("call_rust: all checks passed")
