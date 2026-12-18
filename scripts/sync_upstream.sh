#!/usr/bin/env bash
# Refresh upstream/modular-skills/ from github.com/modular/skills.
#
# Usage:
#   scripts/sync_upstream.sh            # latest main
#   scripts/sync_upstream.sh <commit>   # a specific commit
#
# The vendored copy is never edited by hand: this script replaces it wholesale
# and rewrites UPSTREAM_COMMIT. Review `git diff upstream/` afterwards, then run
# scripts/validate_skills.py and re-check the custom skills that build on the
# changed upstream skills (see REGISTRY.md, "Depends on").
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/upstream/modular-skills"
REF="${1:-main}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

git clone --quiet https://github.com/modular/skills "$TMP/skills"
git -C "$TMP/skills" checkout --quiet "$REF"

old="$(sed -n 's/^commit: //p' "$DEST/UPSTREAM_COMMIT" 2>/dev/null || true)"
new="$(git -C "$TMP/skills" rev-parse HEAD)"

rsync -a --delete --exclude .git "$TMP/skills/" "$DEST/"
git -C "$TMP/skills" log -1 --format='commit: %H%ndate: %cI%nsource: https://github.com/modular/skills' \
  > "$DEST/UPSTREAM_COMMIT"

echo "upstream/modular-skills: ${old:-<none>} -> $new"
if [[ -n "$old" && "$old" != "$new" ]]; then
  echo "Upstream changes since last sync:"
  git -C "$TMP/skills" log --oneline "$old..$new" -- 2>/dev/null || \
    echo "  (old commit not in history; compare manually)"
fi
python3 "$ROOT/scripts/validate_skills.py" || true
