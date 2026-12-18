#!/usr/bin/env bash
# Build and run the mojo-rust-interop examples end to end.
#
# Usage: build.sh [all|mojo-calls-rust|rust-calls-mojo|static|clean] [-h|--help]
#
#   mojo-calls-rust  cargo-build examples/mojo_calls_rust/rustlib (cdylib +
#                    staticlib), mojo-build call_rust.mojo against the .so with
#                    -Xlinker -L/-l/-rpath, and run it.
#   static           same Mojo program, linked against librustlib.a instead.
#   rust-calls-mojo  cargo run examples/rust_calls_mojo (its build.rs runs
#                    `mojo build --emit shared-lib`).
#   all              (default) all three.
#   clean            remove build outputs.
#
# Environment:
#   MOJO   Mojo compiler command, whitespace-separated. Default: the repo's pinned
#          nightly via pixi (`pixi run --manifest-path <repo>/pixi.toml mojo`)
#          if that manifest exists, else `mojo` on PATH.
#   CARGO  cargo binary (default: cargo on PATH, else ~/.cargo/bin/cargo).
#   OUT    build directory (default: $TMPDIR or /tmp, under mojo-rust-interop-build).
set -euo pipefail

case "${1:-all}" in -h|--help) sed -n '2,20p' "$0"; exit 0 ;; esac

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SKILL="$(dirname "$HERE")"
REPO="$(cd "$SKILL/../.." && pwd)"
EX="$SKILL/examples"
OUT="${OUT:-${TMPDIR:-/tmp}/mojo-rust-interop-build}"
mkdir -p "$OUT"

if [[ -z "${MOJO:-}" ]]; then
  PIXI="$(command -v pixi || echo "$HOME/.pixi/bin/pixi")"
  if [[ -f "$REPO/pixi.toml" && -x "$PIXI" ]]; then
    MOJO="$PIXI run --manifest-path $REPO/pixi.toml mojo"
  else
    MOJO=mojo
  fi
fi
export MOJO
CARGO="${CARGO:-$(command -v cargo || echo "$HOME/.cargo/bin/cargo")}"
read -r -a MOJO_CMD <<<"$MOJO"

case "$(uname -s)" in
  Darwin) SO=dylib ;;
  *) SO=so ;;
esac

rustlib() {
  echo "== cargo build rustlib (cdylib + staticlib)"
  CARGO_TARGET_DIR="$OUT/rustlib-target" "$CARGO" build --release --quiet \
    --manifest-path "$EX/mojo_calls_rust/rustlib/Cargo.toml"
  RLIB="$OUT/rustlib-target/release"
}

mojo_calls_rust() {
  rustlib
  echo "== mojo build call_rust.mojo (dynamic: -Xlinker -L -l -rpath)"
  "${MOJO_CMD[@]}" build "$EX/mojo_calls_rust/call_rust.mojo" -o "$OUT/call_rust" \
    -Xlinker -L"$RLIB" -Xlinker -lrustlib \
    -Xlinker -rpath -Xlinker "$RLIB"
  # The deliberate i64::MIN / -1 panic is caught in Rust; its message goes to stderr.
  "$OUT/call_rust"
}

static_link() {
  rustlib
  echo "== mojo build call_rust.mojo (static: librustlib.a on the link line)"
  "${MOJO_CMD[@]}" build "$EX/mojo_calls_rust/call_rust.mojo" -o "$OUT/call_rust_static" \
    -Xlinker "$RLIB/librustlib.a"
  if ldd "$OUT/call_rust_static" 2>/dev/null | grep -q librustlib; then
    echo "expected no librustlib.$SO dependency" >&2; exit 1
  fi
  "$OUT/call_rust_static"
}

rust_calls_mojo() {
  echo "== cargo run rust_calls_mojo (build.rs -> mojo build --emit shared-lib)"
  CARGO_TARGET_DIR="$OUT/host-target" "$CARGO" run --release --quiet \
    --manifest-path "$EX/rust_calls_mojo/Cargo.toml"
}

case "${1:-all}" in
  mojo-calls-rust) mojo_calls_rust ;;
  static) static_link ;;
  rust-calls-mojo) rust_calls_mojo ;;
  all) mojo_calls_rust; static_link; rust_calls_mojo ;;
  clean) rm -rf "$OUT" ;;
  *) echo "unknown target: $1 (try --help)" >&2; exit 2 ;;
esac
echo "== OK"
