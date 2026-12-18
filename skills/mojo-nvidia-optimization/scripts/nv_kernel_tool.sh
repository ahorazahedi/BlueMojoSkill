#!/usr/bin/env bash
# nv_kernel_tool.sh - profile or cross-check NVIDIA kernels in a Mojo program.
#
# Subcommands:
#   nsys  FILE.mojo [args...]            build, run under nsys, print per-kernel GPU time table
#   ncu   REGEX FILE.mojo [args...]      build, profile first launch of kernels matching REGEX
#   ptx   ARCH FILE.mojo                 cross-compile kernels for ARCH (e.g. sm_90a, sm_100a)
#                                        to PTX and, if a new-enough ptxas is found, assemble them
#
# Environment:
#   PIXI_MANIFEST   pixi.toml providing mojo+max (default: <repo>/pixi.toml)
#   OUT_DIR         where binaries/reports go (default: ./nv_kernel_tool_out)
#   NCU_SET         ncu --set value (default: full)
#   PTXAS           ptxas binary for the `ptx` subcommand (default: first ptxas on PATH);
#                   Mojo nightly emits PTX ISA 8.5 (sm_90a) / 8.8 (sm_100a): needs CUDA >= 12.8 ptxas
#   MOJO_BUILD_FLAGS extra flags for `mojo build` (e.g. "-D MODULAR_ENABLE_GPU_PROFILING=1")
#
# Notes:
#   - Kernel names are "<module>_<function>_<mangled params>_<hash>" unless the kernel
#     carries @__name(t"..."), in which case "<name>_<hash>".
#   - ncu needs GPU performance-counter permission (ERR_NVGPUCTRPERM otherwise).
set -euo pipefail

usage() { sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'; }
[[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]] && { usage; exit 0; }

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
MANIFEST="${PIXI_MANIFEST:-$repo/pixi.toml}"
PIXI="${PIXI:-$(command -v pixi || echo "$HOME/.pixi/bin/pixi")}"
OUT_DIR="${OUT_DIR:-./nv_kernel_tool_out}"
mkdir -p "$OUT_DIR"
mojo() { "$PIXI" run --manifest-path "$MANIFEST" mojo "$@"; }
find_tool() { command -v "$1" 2>/dev/null || ls /usr/local/cuda*/bin/"$1" 2>/dev/null | head -1 || true; }

build() {  # build FILE -> prints binary path
  local src="$1" bin="$OUT_DIR/$(basename "${1%.mojo}")"
  # shellcheck disable=SC2086
  mojo build ${MOJO_BUILD_FLAGS:-} --debug-level=line-tables "$src" -o "$bin" >&2
  echo "$bin"
}

cmd="$1"; shift
case "$cmd" in
  nsys)
    NSYS="$(find_tool nsys)"; [[ -n "$NSYS" ]] || { echo "nsys not found" >&2; exit 1; }
    bin="$(build "$1")"; shift
    rep="$OUT_DIR/$(basename "$bin")"
    "$NSYS" profile --trace=cuda,nvtx -o "$rep" --force-overwrite=true "$bin" "$@"
    "$NSYS" stats --force-export=true --report cuda_gpu_kern_sum --timeunit msec "$rep.nsys-rep"
    "$NSYS" stats --force-export=true --report nvtx_sum "$rep.nsys-rep" || true
    ;;
  ncu)
    NCU="$(find_tool ncu)"; [[ -n "$NCU" ]] || { echo "ncu not found" >&2; exit 1; }
    regex="$1"; shift
    bin="$(build "$1")"; shift
    "$NCU" -k "regex:$regex" -c 1 --set "${NCU_SET:-full}" --import-source yes \
      -f -o "$OUT_DIR/$(basename "$bin")" "$bin" "$@"
    "$NCU" --import "$OUT_DIR/$(basename "$bin").ncu-rep" --page details | head -80
    ;;
  ptx)
    arch="$1"; src="$2"
    dir="$OUT_DIR/ptx_$arch"; mkdir -p "$dir"; rm -f "$dir"/*.ptx
    mojo build --target-accelerator "$arch" --emit asm "$src" -o "$dir/host.s"
    PTXAS="${PTXAS:-$(find_tool ptxas)}"
    for f in "$dir"/*.ptx; do
      [[ -e "$f" ]] || { echo "no kernels emitted" >&2; exit 1; }
      printf '%s  (%s)\n' "$(basename "$f")" "$(grep -m1 '^\.version' "$f")"
      if [[ -n "$PTXAS" ]]; then
        "$PTXAS" -arch="$arch" -v "$f" -o /dev/null 2>&1 | grep -E 'registers|error|fatal' || true
      fi
    done
    ;;
  *) usage; exit 2 ;;
esac
