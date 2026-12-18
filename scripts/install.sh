#!/usr/bin/env bash
# Install BlueMojoSkill skills into an agent's skills directory.
#
# Usage:
#   scripts/install.sh [--target DIR] [--copy] [--custom-only] [--uninstall]
#
#   --target DIR    skills directory (default: ~/.claude/skills)
#                   Claude Code: ~/.claude/skills     OpenCode: ~/.config/opencode/skills
#                   Codex/Gemini/Copilot/Cursor/OpenCode: ~/.agents/skills
#   --copy          copy instead of symlinking (symlinks follow `git pull`)
#   --custom-only   skip the vendored official Modular skills
#   --uninstall     remove skills this script installed (only symlinks into this
#                   repo, or copies containing a .bluemojoskill marker)
#
# Existing skills with the same name that this script did not install are
# left alone and reported.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="$HOME/.claude/skills"
MODE=link
CUSTOM_ONLY=0
UNINSTALL=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target) TARGET="$2"; shift 2 ;;
    --copy) MODE=copy; shift ;;
    --custom-only) CUSTOM_ONLY=1; shift ;;
    --uninstall) UNINSTALL=1; shift ;;
    -h|--help) sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
done

srcs=("$ROOT"/skills/*/)
if [[ $CUSTOM_ONLY -eq 0 ]]; then
  srcs+=("$ROOT"/upstream/modular-skills/*/)
fi

ours() {  # is $1 something this script installed?
  local p="$1"
  if [[ -L "$p" ]]; then
    [[ "$(readlink -f "$p")" == "$ROOT"/* ]]
  else
    [[ -f "$p/.bluemojoskill" ]]
  fi
}

mkdir -p "$TARGET"
installed=0; removed=0; skipped=()
for src in "${srcs[@]}"; do
  src="${src%/}"
  [[ -f "$src/SKILL.md" ]] || continue
  name="$(basename "$src")"
  dest="$TARGET/$name"
  if [[ $UNINSTALL -eq 1 ]]; then
    if [[ -e "$dest" || -L "$dest" ]] && ours "$dest"; then
      rm -rf "$dest"; removed=$((removed+1))
    fi
    continue
  fi
  if [[ -e "$dest" || -L "$dest" ]]; then
    if ours "$dest"; then rm -rf "$dest"; else skipped+=("$name"); continue; fi
  fi
  if [[ $MODE == link ]]; then
    ln -s "$src" "$dest"
  else
    cp -r "$src" "$dest"; touch "$dest/.bluemojoskill"
  fi
  installed=$((installed+1))
done

if [[ $UNINSTALL -eq 1 ]]; then
  echo "removed $removed skills from $TARGET"
else
  echo "installed $installed skills into $TARGET ($MODE)"
fi
for s in "${skipped[@]}"; do
  echo "  skipped $s: $TARGET/$s exists and was not installed by BlueMojoSkill" >&2
done
