# Upstream synchronization

`upstream/modular-skills/` is a verbatim copy of
[modular/skills](https://github.com/modular/skills). It is never edited in
place, so a sync is a wholesale replace and the diff shows exactly what Modular
changed.

## Sync

```bash
pixi run sync-upstream            # or: scripts/sync_upstream.sh [<commit>]
git diff --stat upstream/
```

The script clones upstream, replaces the directory, rewrites
`UPSTREAM_COMMIT`, prints the upstream log since the previous pin, and runs the
validator.

## After syncing

1. Read the changed upstream `SKILL.md` files in full (upstream `REVIEW.md` §1:
   review the whole skill, not only the diff).
2. Check each BlueMojoSkill skill that depends on a changed upstream skill
   (`REGISTRY.md`, column *Depends on*). Remove anything upstream now covers;
   ours must not duplicate it.
3. If upstream syntax changed, bump the toolchain pin in `pixi.toml` and
   `docs/compatibility.md`, then run `pixi run test-examples`.
4. Update `docs/upstream-analysis.md` (new skills, fixed issues).
5. If an upstream skill was added or removed, update
   `.claude-plugin/marketplace.json` and `REGISTRY.md`.

## Fixing upstream bugs

Report or send a pull request to modular/skills, then sync. Don't patch the
vendored copy: the next sync would revert it silently. Known issues are listed
in [upstream-analysis.md](upstream-analysis.md#upstream-issues-found).
