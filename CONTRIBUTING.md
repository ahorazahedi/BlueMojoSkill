# Contributing to BlueMojoSkill

Thanks for helping. BlueMojoSkill is only useful if every line in it is true
for the Mojo release it names, so the bar is **verified, sourced, concise**.

## Ground rules

1. Read [`docs/authoring-guide.md`](docs/authoring-guide.md). It defines the
   skill layout, status labels (`native`, `internal`, `external`,
   `experimental`, `unsupported`), and the example header.
2. **Never invent** an API, a flag, a hardware capability, or a benchmark
   number. If you can't verify it, leave it out or mark it
   `> **Unverified:** <reason>`.
3. **One owner per topic.** Check [`REGISTRY.md`](REGISTRY.md) before adding
   content; link to the owning skill instead of copying.
4. **Don't edit `upstream/`.** It is a verbatim copy of
   [modular/skills](https://github.com/modular/skills). Fix upstream bugs
   upstream, then sync ([docs/upstream-sync.md](docs/upstream-sync.md)).
5. Code only where it pays: guidance first, a few verified examples.

## Workflow

```bash
pixi install                        # nightly Mojo + MAX (see docs/compatibility.md)
pixi run validate                   # spec + repo rules for every skill
pixi run test-examples              # compile & run all examples (needs a GPU for GPU ones)
pixi run test-cpu                   # CPU-only machines
```

A pull request must:

- pass `pixi run validate` with no errors;
- run every example it adds or changes, on the hardware its header names, and
  update `Verified-on`;
- add a `## Sources` entry for every new claim in `references/`;
- update `REGISTRY.md` and `.claude-plugin/marketplace.json` when adding a
  skill;
- bump `metadata.version` in the skill's frontmatter.

## Reporting a wrong or stale claim

Open an issue with the skill and file, the claim, the Mojo version
(`mojo --version`), and the compiler output or doc link that contradicts it.
Mojo changes quickly; stale claims are the most valuable reports.

## Toolchain bumps

When moving to a newer Mojo nightly or stable release: update `pixi.toml`,
run `pixi run test-examples`, fix or mark failures, then update
`docs/compatibility.md` and each skill's `metadata.mojo-version`.

## License

By contributing you agree your contributions are licensed under the
Apache License 2.0 ([LICENSE](LICENSE)).
