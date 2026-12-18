//! Rust host calling a Mojo shared library through the C ABI.
use std::ffi::{CStr, CString, c_char, c_int};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Vec3 {
    x: f64,
    y: f64,
    z: f64,
}

// Edition 2024: extern blocks must be `unsafe extern`. Every signature here is
// an unchecked promise about mojo_kernels.mojo.
unsafe extern "C" {
    fn mojo_dot(a: *const f64, b: *const f64, n: usize) -> f64;
    fn mojo_vec3_norm(v: Vec3) -> f64;
    fn mojo_vec3_add(a: Vec3, b: Vec3) -> Vec3;
    fn mojo_upper(s: *const c_char) -> *mut c_char;
    fn mojo_string_free(s: *mut c_char);
    fn mojo_map_inplace(x: *mut f64, n: usize, f: extern "C" fn(f64) -> f64);
    fn mojo_parse_positive(s: *const c_char, out: *mut i64) -> c_int;
    fn mojo_parallel_square(x: *mut f64, n: usize);
}

/// Safe wrapper: owns the conversion and the free.
fn upper(s: &str) -> String {
    let c = CString::new(s).expect("interior NUL");
    unsafe {
        let p = mojo_upper(c.as_ptr());
        assert!(!p.is_null());
        let out = CStr::from_ptr(p).to_string_lossy().into_owned();
        mojo_string_free(p); // Mojo allocated -> Mojo frees
        out
    }
}

fn parse_positive(s: &str) -> Result<i64, ()> {
    let c = CString::new(s).map_err(|_| ())?;
    let mut v = 0i64;
    match unsafe { mojo_parse_positive(c.as_ptr(), &mut v) } {
        0 => Ok(v),
        _ => Err(()),
    }
}

extern "C" fn plus_one(x: f64) -> f64 {
    x + 1.0 // must not panic: a panic here would abort (cannot unwind into Mojo)
}

fn main() {
    let a: Vec<f64> = (0..1000).map(|i| i as f64).collect();
    let b = vec![2.0f64; 1000];
    let d = unsafe { mojo_dot(a.as_ptr(), b.as_ptr(), a.len()) };
    assert_eq!(d, a.iter().zip(&b).map(|(x, y)| x * y).sum::<f64>());

    let v = Vec3 { x: 1.0, y: 2.0, z: 2.0 };
    assert_eq!(unsafe { mojo_vec3_norm(v) }, 3.0);
    let s = unsafe { mojo_vec3_add(v, Vec3 { x: 1.0, y: 1.0, z: 1.0 }) };
    assert_eq!(s, Vec3 { x: 2.0, y: 3.0, z: 3.0 });

    assert_eq!(upper("hello, mojo"), "HELLO, MOJO");

    let mut x = vec![1.0f64, 2.0, 3.0];
    unsafe { mojo_map_inplace(x.as_mut_ptr(), x.len(), plus_one) };
    assert_eq!(x, [2.0, 3.0, 4.0]);

    assert_eq!(parse_positive("42"), Ok(42));
    assert_eq!(parse_positive("-3"), Err(()));
    assert_eq!(parse_positive("abc"), Err(()));

    let mut big: Vec<f64> = (0..100_000).map(|i| (i % 7) as f64).collect();
    let expect: Vec<f64> = big.iter().map(|v| v * v).collect();
    unsafe { mojo_parallel_square(big.as_mut_ptr(), big.len()) };
    assert_eq!(big, expect);

    println!("rust_calls_mojo: all checks passed");
}
