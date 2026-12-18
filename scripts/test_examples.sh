#!/usr/bin/env bash
# Compile and run every custom skill example; each example raises (non-zero
# exit) when its own correctness check fails.
#
# Usage:
#   scripts/test_examples.sh                 # all skills
#   scripts/test_examples.sh mojo-cpu-optimization mojo-bioinformatics
#
# Environment:
#   MOJO           command used to run Mojo (default: "pixi run mojo")
#   GPU_EXAMPLES=0 skip examples whose header says "Requires: gpu"
#   TIMEOUT        per-example timeout in seconds (default 600)
#
# Examples marked "Status: untested" in their header are skipped and listed.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PIXI="$(command -v pixi || echo "$HOME/.pixi/bin/pixi")"
MOJO="${MOJO:-$PIXI run --manifest-path $ROOT/pixi.toml mojo}"
TIMEOUT="${TIMEOUT:-600}"
GPU_EXAMPLES="${GPU_EXAMPLES:-1}"

if [[ $# -gt 0 ]]; then
  skills=("$@")
else
  mapfile -t skills < <(cd "$ROOT/skills" && ls -d */ | tr -d /)
fi

pass=0; fail=0; skip=0
failed=(); skipped=()
for s in "${skills[@]}"; do
  dir="$ROOT/skills/$s/examples"
  [[ -d "$dir" ]] || continue
  while IFS= read -r -d '' f; do
    rel="${f#"$ROOT"/}"
    header="$(head -n 8 "$f")"
    if grep -qi '^# Status: *untested' <<<"$header"; then
      skip=$((skip+1)); skipped+=("$rel (untested)"); continue
    fi
    if [[ "$GPU_EXAMPLES" == "0" ]] && grep -qi '^# Requires:.*gpu' <<<"$header"; then
      skip=$((skip+1)); skipped+=("$rel (gpu)"); continue
    fi
    # Examples with a sibling build script (e.g. FFI) declare "# Run:" with it.
    if grep -qi '^# Run:.*\.sh' <<<"$header"; then
      cmd="$(grep -i '^# Run:' <<<"$header" | head -1 | sed 's/^# Run: *//')"
      echo "== $rel  ($cmd)"
      (cd "$ROOT" && timeout "$TIMEOUT" bash -c "$cmd")
    else
      echo "== $rel"
      (cd "$(dirname "$f")" && timeout "$TIMEOUT" $MOJO run "$f")
    fi
    if [[ $? -eq 0 ]]; then pass=$((pass+1)); else fail=$((fail+1)); failed+=("$rel"); fi
  done < <(find "$dir" -maxdepth 1 -name '*.mojo' -print0 | sort -z)
done

echo
echo "passed: $pass  failed: $fail  skipped: $skip"
for f in "${failed[@]}"; do echo "  FAIL $f"; done
for f in "${skipped[@]}"; do echo "  SKIP $f"; done
[[ $fail -eq 0 ]]
