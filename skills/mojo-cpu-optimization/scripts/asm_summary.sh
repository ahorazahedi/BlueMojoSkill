#!/usr/bin/env bash
# Emit x86/ARM assembly for a Mojo file and summarize vector/FMA usage.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: asm_summary.sh [--mojo CMD] [--out FILE.s] FILE.mojo [extra mojo build flags...]

Builds FILE.mojo with `mojo build --emit asm` (default -O3, host CPU) and prints
counts of vector register use and FMA / packed-float instructions, so you can
check that a loop vectorized and contracted to FMA.

  --mojo CMD   command that runs mojo (default: the repo's pinned toolchain,
               "pixi run --manifest-path <repo>/pixi.toml mojo", else "mojo")
  --out FILE   keep the assembly at FILE (default: a temp file, deleted)
  extra flags  passed to `mojo build`, e.g. --fp-mode contract=off,
               --target-cpu x86-64-v3, --target-features +avx512f

Example:
  scripts/asm_summary.sh --out /tmp/dot.s examples/simd_dot_saxpy.mojo
  grep -n vfmadd /tmp/dot.s | head
EOF
}

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PIXI="$(command -v pixi || echo "$HOME/.pixi/bin/pixi")"
if [[ -f "$ROOT/pixi.toml" && -x "$PIXI" ]]; then
  MOJO="$PIXI run --manifest-path $ROOT/pixi.toml mojo"
else
  MOJO="mojo"
fi
OUT=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --mojo) MOJO="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    *) break ;;
  esac
done
[[ $# -ge 1 ]] || { usage; exit 1; }
SRC="$1"; shift

KEEP=1
if [[ -z "$OUT" ]]; then OUT="$(mktemp --suffix=.s)"; KEEP=0; fi
# shellcheck disable=SC2086
$MOJO build --emit asm -o "$OUT" "$@" "$SRC"

count() { grep -cE "$1" "$OUT" || true; }
echo "assembly: $OUT ($(wc -l <"$OUT") lines)"
printf '%-34s %s\n' "zmm (512-bit) operands"   "$(count '%zmm')"
printf '%-34s %s\n' "ymm (256-bit) operands"   "$(count '%ymm')"
printf '%-34s %s\n' "xmm (128-bit/scalar) ops"  "$(count '%xmm')"
printf '%-34s %s\n' "x86 FMA (vfmadd/vfnmadd...)" "$(count 'vf(n)?m(add|sub)[0-9]+[ps][sd]')"
printf '%-34s %s\n' "  of which packed (ps/pd)" "$(count 'vf(n)?m(add|sub)[0-9]+p[sd]')"
printf '%-34s %s\n' "  of which scalar (ss/sd)" "$(count 'vf(n)?m(add|sub)[0-9]+s[sd]')"
printf '%-34s %s\n' "ARM fmla (NEON/SVE)"       "$(count '\bfmla\b')"
printf '%-34s %s\n' "gathers (vgather/vpgather)" "$(count 'v(p)?gather')"
[[ $KEEP -eq 1 ]] || rm -f "$OUT"
