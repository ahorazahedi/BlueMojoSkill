//! C-ABI surface that a Mojo program calls. Every export is `extern "C"`,
//! `#[unsafe(no_mangle)]` (edition 2024), and uses only C-layout types.
use std::ffi::{CStr, CString, c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};

// ---------------------------------------------------------------- scalars
#[unsafe(no_mangle)]
pub extern "C" fn rs_add_i32(a: i32, b: i32) -> i32 {
    a.wrapping_add(b)
}

// ---------------------------------------------------------------- buffers
/// Dot product of two caller-owned f64 buffers of length `n`.
/// SAFETY contract (caller): `a` and `b` point to `n` readable f64 each.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rs_dot(a: *const f64, b: *const f64, n: usize) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let (a, b) = unsafe { (std::slice::from_raw_parts(a, n), std::slice::from_raw_parts(b, n)) };
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// In-place scale of a caller-owned mutable buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rs_scale_inplace(x: *mut f32, n: usize, s: f32) {
    if n == 0 {
        return;
    }
    for v in unsafe { std::slice::from_raw_parts_mut(x, n) } {
        *v *= s;
    }
}

// ---------------------------------------------------------------- structs
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Pair {
    pub a: i32,
    pub b: i32,
}

/// 8-byte struct by value in and out (fits in one register).
#[unsafe(no_mangle)]
pub extern "C" fn rs_pair_swap(p: Pair) -> Pair {
    Pair { a: p.b, b: p.a }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

/// 24-byte struct passed by value (memory class on SysV x86-64).
#[unsafe(no_mangle)]
pub extern "C" fn rs_vec3_norm(v: Vec3) -> f64 {
    (v.x * v.x + v.y * v.y + v.z * v.z).sqrt()
}

/// 24-byte struct returned by value (hidden sret pointer on SysV x86-64).
#[unsafe(no_mangle)]
pub extern "C" fn rs_vec3_cross(a: Vec3, b: Vec3) -> Vec3 {
    Vec3 {
        x: a.y * b.z - a.z * b.y,
        y: a.z * b.x - a.x * b.z,
        z: a.x * b.y - a.y * b.x,
    }
}

/// Struct through pointers: portable for any size.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rs_vec3_cross_ptr(a: *const Vec3, b: *const Vec3, out: *mut Vec3) {
    unsafe { *out = rs_vec3_cross(*a, *b) };
}

// ---------------------------------------------------------------- strings
/// Borrow a NUL-terminated C string; return its Unicode scalar count, or -1
/// if it is not valid UTF-8.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rs_char_count(s: *const c_char) -> i64 {
    let s = unsafe { CStr::from_ptr(s) };
    match s.to_str() {
        Ok(t) => t.chars().count() as i64,
        Err(_) => -1,
    }
}

/// Borrow a (ptr, len) UTF-8 slice (no NUL needed); return vowel count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rs_count_vowels(p: *const u8, len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    let bytes = unsafe { std::slice::from_raw_parts(p, len) };
    bytes.iter().filter(|c| b"aeiouAEIOU".contains(c)).count()
}

/// Return a NEW Rust-allocated C string. The caller must release it with
/// `rs_string_free` (never libc `free`, never Mojo `dealloc`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rs_greet(name: *const c_char) -> *mut c_char {
    let name = unsafe { CStr::from_ptr(name) }.to_string_lossy();
    match CString::new(format!("Hello, {name} from Rust!")) {
        Ok(c) => c.into_raw(),
        Err(_) => std::ptr::null_mut(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rs_string_free(s: *mut c_char) {
    if !s.is_null() {
        drop(unsafe { CString::from_raw(s) });
    }
}

// ---------------------------------------------------------------- callbacks
/// Calls `cb(value, ctx)` for every element; `ctx` is passed back untouched.
pub type ForEachCb = extern "C" fn(f64, *mut c_void);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rs_for_each(x: *const f64, n: usize, cb: ForEachCb, ctx: *mut c_void) {
    if n == 0 {
        return;
    }
    for &v in unsafe { std::slice::from_raw_parts(x, n) } {
        cb(v, ctx);
    }
}

// ---------------------------------------------------------------- errors + panics
pub const RS_OK: i32 = 0;
pub const RS_ERR_DIV_ZERO: i32 = 1;
pub const RS_ERR_PANIC: i32 = 2;

/// Status code + out-param. `i64::MIN / -1` panics ("attempt to divide with
/// overflow") even in release builds; the panic is caught here because
/// unwinding out of an `extern "C"` function aborts the process.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rs_checked_div(a: i64, b: i64, out: *mut i64) -> i32 {
    if b == 0 {
        return RS_ERR_DIV_ZERO;
    }
    match catch_unwind(AssertUnwindSafe(|| a / b)) {
        Ok(v) => {
            unsafe { *out = v };
            RS_OK
        }
        Err(_) => RS_ERR_PANIC,
    }
}

// ---------------------------------------------------------------- opaque handle
pub struct Counter {
    total: f64,
    count: u64,
}

#[unsafe(no_mangle)]
pub extern "C" fn rs_counter_new() -> *mut Counter {
    Box::into_raw(Box::new(Counter { total: 0.0, count: 0 }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rs_counter_add(c: *mut Counter, v: f64) -> f64 {
    let c = unsafe { &mut *c };
    c.total += v;
    c.count += 1;
    c.total / c.count as f64
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rs_counter_free(c: *mut Counter) {
    if !c.is_null() {
        drop(unsafe { Box::from_raw(c) });
    }
}

