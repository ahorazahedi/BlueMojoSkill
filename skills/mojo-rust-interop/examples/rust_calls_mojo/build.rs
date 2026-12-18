//! Builds `mojo_kernels.mojo` into `libmojo_kernels.so` and links it.
//! The Mojo compiler command comes from `$MOJO` (whitespace-separated, e.g.
//! `pixi run --manifest-path /path/pixi.toml mojo`); default: `mojo` on PATH
//! inside an activated pixi/conda env.
use std::{env, path::PathBuf, process::Command};

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let src = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("mojo_kernels.mojo");
    let lib = out.join("libmojo_kernels.so");

    let mojo = env::var("MOJO").unwrap_or_else(|_| "mojo".into());
    let mut words = mojo.split_whitespace();
    let mut cmd = Command::new(words.next().expect("empty $MOJO"));
    cmd.args(words)
        .arg("build")
        .arg(&src)
        .args(["--emit", "shared-lib", "-o"])
        .arg(&lib);
    let status = cmd.status().expect("failed to spawn the Mojo compiler ($MOJO)");
    assert!(status.success(), "mojo build failed: {status}");

    println!("cargo:rerun-if-changed={}", src.display());
    println!("cargo:rerun-if-env-changed=MOJO");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=dylib=mojo_kernels");
    // Find the .so at run time without LD_LIBRARY_PATH. The Mojo .so itself
    // carries a RUNPATH to the Mojo runtime libs of the env that built it.
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", out.display());
}
