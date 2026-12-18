#!/usr/bin/env python3
"""Validate every skill in this repository against the Agent Skills spec
(https://agentskills.io/specification) plus BlueMojoSkill's own rules.

Usage:
    python3 scripts/validate_skills.py            # all skills
    python3 scripts/validate_skills.py skills/x   # one or more skill dirs

Checks (errors fail the run, warnings don't):
  E name: 1-64 chars, [a-z0-9-], no leading/trailing/double hyphen, == dir name
  E description: 1-1024 chars
  E compatibility: <= 500 chars if present
  E metadata: mapping of str -> str if present
  E relative links in SKILL.md / references resolve to existing files
  W SKILL.md body > 500 lines (spec recommendation)
  W custom skill (skills/) missing references/ (examples/ is optional)
  W custom examples/*.mojo missing the BlueMojoSkill header
  W references/*.md without a "## Sources" section (custom skills only)

No third-party dependencies: the YAML frontmatter subset used by skills is
parsed by hand (scalars, folded/literal blocks, one-level mappings).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
LINK_RE = re.compile(r"\]\(([^)#\s]+)(?:#[^)]*)?\)")


def parse_frontmatter(text: str) -> tuple[dict, str]:
    if not text.startswith("---"):
        raise ValueError("missing YAML frontmatter")
    end = text.find("\n---", 3)
    if end < 0:
        raise ValueError("unterminated YAML frontmatter")
    raw, body = text[3:end].strip("\n"), text[end + 4 :]
    data: dict = {}
    lines = raw.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip() or line.lstrip().startswith("#"):
            i += 1
            continue
        m = re.match(r"^([A-Za-z0-9_-]+):\s*(.*)$", line)
        if not m:
            raise ValueError(f"cannot parse frontmatter line: {line!r}")
        key, val = m.group(1), m.group(2).strip()
        i += 1
        if val in (">", "|", ">-", "|-", ">+", "|+"):
            block = []
            while i < len(lines) and (lines[i].startswith(" ") or not lines[i].strip()):
                block.append(lines[i].strip())
                i += 1
            sep = " " if val.startswith(">") else "\n"
            data[key] = sep.join(b for b in block if b).strip()
        elif val == "":
            sub: dict = {}
            while i < len(lines) and lines[i].startswith(" "):
                sm = re.match(r"^\s+([A-Za-z0-9_.-]+):\s*(.*)$", lines[i])
                if sm:
                    sub[sm.group(1)] = sm.group(2).strip().strip('"').strip("'")
                i += 1
            data[key] = sub
        else:
            # A plain (unquoted) YAML scalar ends at " #" (comment) and can't
            # contain ": ". Real YAML parsers would silently truncate it.
            if val[:1] not in "'\"" and (" #" in val or ": " in val):
                raise ValueError(
                    f"{key}: plain YAML scalar contains ' #' or ': ' and would be "
                    "truncated by YAML parsers; use a folded block (>-) or quotes"
                )
            data[key] = val.strip('"').strip("'")
    return data, body


def check_skill(skill: Path, custom: bool) -> tuple[list[str], list[str]]:
    errs: list[str] = []
    warns: list[str] = []
    md = skill / "SKILL.md"
    if not md.is_file():
        return [f"{skill}: no SKILL.md"], warns
    text = md.read_text(encoding="utf-8")
    try:
        fm, body = parse_frontmatter(text)
    except ValueError as e:
        return [f"{md}: {e}"], warns

    name = fm.get("name", "")
    if not (1 <= len(name) <= 64 and NAME_RE.match(name)):
        errs.append(f"{md}: invalid name {name!r}")
    if name != skill.name:
        errs.append(f"{md}: name {name!r} != directory {skill.name!r}")
    desc = fm.get("description", "")
    if not isinstance(desc, str) or not 1 <= len(desc) <= 1024:
        errs.append(f"{md}: description must be 1-1024 chars (got {len(desc)})")
    comp = fm.get("compatibility")
    if comp is not None and (not isinstance(comp, str) or not 1 <= len(comp) <= 500):
        errs.append(f"{md}: compatibility must be 1-500 chars")
    meta = fm.get("metadata")
    if meta is not None and not isinstance(meta, dict):
        errs.append(f"{md}: metadata must be a mapping")

    n_lines = body.count("\n")
    if n_lines > 500:
        warns.append(f"{md}: body is {n_lines} lines (spec recommends < 500)")

    md_files = [md] + sorted((skill / "references").glob("*.md"))
    for f in md_files:
        content = f.read_text(encoding="utf-8")
        # Ignore links inside fenced code blocks.
        content_nocode = re.sub(r"```.*?```", "", content, flags=re.S)
        content_nocode = re.sub(r"`[^`\n]*`", "", content_nocode)
        for target in LINK_RE.findall(content_nocode):
            if re.match(r"^[a-z]+:", target) or target.startswith("/"):
                continue
            if not (f.parent / target).resolve().exists():
                errs.append(f"{f}: broken relative link -> {target}")
        if custom and f.parent.name == "references" and "## Sources" not in content:
            warns.append(f"{f}: no '## Sources' section")

    if custom:
        for sub in ("references",):
            if not (skill / sub).is_dir():
                warns.append(f"{skill}: missing {sub}/")
        for ex in sorted((skill / "examples").glob("**/*.mojo")):
            head = ex.read_text(encoding="utf-8").splitlines()[:6]
            if not any("BlueMojoSkill example" in h for h in head):
                warns.append(f"{ex}: missing BlueMojoSkill example header")
    return errs, warns


def main(argv: list[str]) -> int:
    if argv:
        targets = [Path(a).resolve() for a in argv]
    else:
        targets = sorted(p.parent for p in (ROOT / "skills").glob("*/SKILL.md"))
        targets += sorted(p.parent for p in (ROOT / "upstream").glob("*/*/SKILL.md"))
    all_errs: list[str] = []
    all_warns: list[str] = []
    for t in targets:
        custom = (ROOT / "skills") in t.parents
        e, w = check_skill(t, custom)
        if custom:
            all_errs += e
        else:
            # Upstream is vendored verbatim; report, don't fail. Fix upstream.
            all_warns += [f"[upstream] {x}" for x in e]
        all_warns += w
    for w in all_warns:
        print(f"WARN  {w}")
    for e in all_errs:
        print(f"ERROR {e}")
    print(f"{len(targets)} skills checked: {len(all_errs)} errors, {len(all_warns)} warnings")
    return 1 if all_errs else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
