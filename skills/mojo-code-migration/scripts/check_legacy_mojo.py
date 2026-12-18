#!/usr/bin/env python3
"""Report legacy Mojo constructs that current Mojo (1.4 nightly) rejects or warns on.

Usage:
  check_legacy_mojo.py [--json] [--no-build-files] [--no-checks] PATH [PATH ...]

Scans *.mojo / *.🔥 files (and, unless --no-build-files, shell/CI/pixi files
for removed CLI usage such as `mojo test`). Read-only: it never rewrites code.

Each finding is printed as
  file:line: SEVERITY rule-id: what -> fix (release)
SEVERITY is
  ERROR  the pinned nightly rejects it (verified by compiling a probe),
  WARN   it compiles with a deprecation warning today, will break later,
  CHECK  a heuristic hit that needs a human look (may be a false positive).

Exit status: 1 if any ERROR was found, else 0. Pattern matching is
line-based and skips `#` comments, so treat the output as a worklist and let
`mojo build` have the final word.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

STD_MODULES = (
    "algorithm|base64|benchmark|bit|builtin|collections|compile|complex|"
    "documentation|ffi|gpu|hashlib|io|itertools|logger|math|memory|os|"
    "pathlib|pwd|python|random|reflection|runtime|stat|subprocess|sys|"
    "tempfile|testing|time|utils"
)


@dataclass(frozen=True)
class Rule:
    rid: str
    severity: str
    pattern: re.Pattern[str]
    what: str
    fix: str
    release: str


def r(rid, sev, pat, what, fix, release):
    return Rule(rid, sev, re.compile(pat), what, fix, release)


# Releases: see references/breaking-changes.md for evidence of each entry.
MOJO_RULES = [
    r("fn", "ERROR", r"^\s*fn\s+\w", "`fn` keyword",
      "`def` (add `raises` where the body can raise)", "error since 1.0.0b2"),
    r("alias", "ERROR", r"^\s*alias\s+\w", "`alias` declaration",
      "`comptime X = ...`", "removed 1.1.0"),
    r("parameter-if-for", "ERROR", r"@parameter\s*$|@parameter\s+(if|for)\b",
      "`@parameter if/for` (or decorator line before if/for/closure)",
      "`comptime if` / `comptime for`; closures: capture list `{...}`",
      "removed 1.1.0 / closures 1.3.0"),
    r("let", "ERROR", r"^\s*let\s+\w+\s*[:=]", "`let` declaration", "`var`",
      "error since v24.2"),
    r("inout", "ERROR", r"\binout\b", "`inout` convention",
      "`mut` (and `out self` in `__init__`)", "error since v25.2"),
    r("borrowed", "ERROR", r"\bborrowed\s+(self\b|\w+\s*:)", "`borrowed` convention",
      "drop it (`imm` is the default)", "error since v25.2"),
    r("owned", "ERROR", r"\bowned\s+\w+\s*:|\(\s*owned\s+self\b",
      "`owned` convention", "`var` argument (or `deinit self` in destructors)",
      "removed v26.2"),
    r("read-conv", "ERROR", r"[(,]\s*read\s+\w+\s*[:,)]|\{\s*read\b",
      "`read` convention/capture", "`imm` (default; rarely written)",
      "error since 1.1.0"),
    r("copyinit", "ERROR", r"\b__copyinit__\b",
      "`__copyinit__`", "`def __init__(out self, *, copy: Self)`",
      "renamed v26.2; legacy name dropped 1.0.0b1"),
    r("moveinit", "ERROR", r"\b__moveinit__\b",
      "`__moveinit__`", "`def __init__(out self, *, deinit move: Self)`",
      "renamed v26.2; legacy name dropped 1.0.0b1"),
    r("deinit-take", "WARN", r"deinit\s+take\s*:",
      "move constructor arg named `take`", "name it `move`", "1.0.0b2"),
    r("del", "WARN", r"\bdef\s+__del__\s*\(", "`__del__` destructor",
      "`def __deinit__(deinit self)`", "deprecated 1.0.0"),
    r("value-decorator", "ERROR", r"^\s*@value\b", "`@value`",
      "`@fieldwise_init` + explicit `(Copyable, Movable)` conformance",
      "removed v25.6"),
    r("register-passable", "ERROR", r"@register_passable\b",
      "`@register_passable[(\"trivial\")]`",
      "conform to `RegisterPassable` / `TrivialRegisterPassable`",
      "error since 1.0.0b1"),
    r("stringable", "ERROR", r"\bStringable\b|\bRepresentable\b",
      "`Stringable`/`Representable` trait",
      "`Writable` with `write_to` / `write_repr_to`", "deprecated v26.2; gone now"),
    r("dunder-str", "CHECK", r"\bdef\s+__str__\s*\(",
      "`__str__` method", "implement `Writable.write_to` instead", "v26.2"),
    r("bare-std-import", "ERROR",
      rf"^\s*(from|import)\s+({STD_MODULES})(\.|\s|$)",
      "stdlib import without `std.` prefix",
      "`from std.<module> import ...` (GPU host/sync/memory: `max.gpu...`)",
      "error since 1.0.0b2"),
    r("std-gpu", "ERROR", r"^\s*(from|import)\s+std\.gpu\b",
      "`std.gpu` import", "`max.gpu` (e.g. `from max.gpu import thread_idx`)",
      "moved 1.0.0"),
    r("unsafe-pointer", "ERROR",
      r"\b(Mut|Imm)?UnsafePointer\b|\bOptionalUnsafePointer\b",
      "`UnsafePointer` family", "`Pointer` / `MutPointer` / `ImmPointer`; "
      "nullable: `Optional[Pointer[T, o]]`", "removed 1.1.0-1.3.0"),
    r("optional-pointer", "WARN", r"\bOptionalPointer\b",
      "`OptionalPointer` alias", "`Optional[Pointer[T, origin]]`",
      "deprecated 1.3.0"),
    r("pointee-methods", "ERROR",
      r"\.(init_pointee_move|init_pointee_copy|destroy_pointee|take_pointee|"
      r"strided_load|strided_store)\s*\(",
      "legacy pointee/strided method",
      "`unsafe_write(v)` / `unsafe_write(copy=v)` / `unsafe_*` variants",
      "removed 1.1.0-1.3.0"),
    r("ptr-load-store-free", "CHECK", r"\.(load|store|free|bitcast)\s*[\[(]",
      "`.load/.store/.free/.bitcast` (removed on Pointer; fine on other types)",
      "`unsafe_load` / `unsafe_store` / `dealloc(allocation^)` / "
      "`unsafe_bitcast`", "removed 1.3.0"),
    r("alloc-count", "CHECK", r"\balloc\[\w+\]\s*\((?!\s*\{)",
      "`alloc[T](n)` count overload", "`alloc(Layout[T](length=n))` (or a `List`)",
      "removed 1.3.0"),
    r("constrained", "ERROR", r"\bconstrained\s*\[",
      "`constrained[cond, msg]()`", "`comptime assert cond, msg`",
      "removed 1.0.0b2"),
    r("comptime-assert-old", "ERROR", r"\b__comptime_assert\b",
      "`__comptime_assert`", "`comptime assert`", "removed 1.1.0"),
    r("old-collections", "ERROR",
      r"\b(DynamicVector|InlinedFixedVector|InlineList|InlineArray|StringRef)\b",
      "removed collection/string type",
      "`List` / `Array[T, N]` / `StringSpan`", "removed v24.2-1.1.0"),
    r("string-slice", "WARN", r"\bStringSlice\b", "`StringSlice`",
      "`StringSpan`", "deprecated 1.3.0"),
    r("tensor", "CHECK", r"\bTensor\[", "`Tensor[...]` (stdlib tensor removed)",
      "`List`/`Span`/`TileTensor` (layout package)", "removed v24.5"),
    r("closure-effects", "ERROR", r"\)\s*(escaping|capturing)\b|\b(escaping|capturing)\s*(->|\]|,|raises\b)|"
      r"@__copy_capture|"
      r"@__parameter\b", "legacy closure effect/decorator",
      "unified closures with capture list `{var x}` / `{mut x}` / `{imm}`",
      "removed 1.0.0b1 (escaping) / 1.3.0 (capturing)"),
    r("py-builtins", "ERROR", r"(?<![\w.])(?<!def )(str|int|float|bool)\s*\(",
      "Python-style `str()/int()/float()/bool()`",
      "`String(x)` / `Int(x)` / `Float64(x)` / `Bool(x)`", "v25.1"),
    r("origin-names", "ERROR",
      r"\b(ImmutableOrigin|MutableOrigin|ImmutableAnyOrigin|MutableAnyOrigin|"
      r"ImmutOrigin|(Mut|Imm)?ExternalOrigin|StaticConstantOrigin)\b",
      "old origin name", "`ImmOrigin` / `MutOrigin` / `ImmUnsafeUntrackedOrigin`"
      " / `ImmStaticOrigin`", "renamed v25.7-1.3.0"),
    r("immut-any-origin", "WARN", r"\bImmutAnyOrigin\b", "`ImmutAnyOrigin`",
      "`_` origin on arguments (see mojo-syntax); never an AnyOrigin",
      "deprecated 1.3.0"),
    r("trait-names", "ERROR",
      r"\b(CollectionElement|ImplicitlyDestructible|ExplicitlyCopyable|"
      r"StringableCollectionElement)\b", "removed trait name",
      "`Copyable & Movable` / `Deinitable` / `Copyable`", "removed v25.4-1.1.0"),
    r("dlhandle", "ERROR", r"(?<!Owned)(?<!_)\bDLHandle\b", "`DLHandle`",
      "`OwnedDLHandle`; `get_function[ReturnType](name)`", "private since v25.7"),
    r("export-abi-kw", "WARN", r"@export\s*\([^)]*ABI\s*=",
      "`@export(ABI=\"C\")`", "`@export` + `abi(.c)` effect on the def",
      "deprecated 1.0.0b2"),
    r("optional-case", "ERROR", r"case\s+\.(Some|None)\b|\bOptional\[[^\]]*\]\.(Some|None)\b",
      "`.Some`/`.None` Optional cases", "`.some` / `.none`", "1.3.0"),
    r("caps-constants", "WARN",
      r"\b(Int|UInt|Int8|Int16|Int32|Int64|UInt8|UInt16|UInt32|UInt64|"
      r"Float16|Float32|Float64|BFloat16)\.(MAX|MIN|MAX_FINITE|MIN_FINITE)\b|"
      r"\bAddressSpace\.[A-Z_]{3,}\b",
      "ALL-CAPS constant", "lower-case (`Int.max`, `AddressSpace.shared`)",
      "deprecated 1.3.0; hard error in `match`/keyword params"),
    r("trivial-flags", "ERROR",
      r"\b__(del|copyinit|moveinit)__is_trivial\b",
      "old trivial-flag name (silently IGNORED, not rejected)",
      "`__unsafe_is_trivially_deinitable` etc.", "1.3.0"),
    r("raw-mem-fns", "CHECK",
      r"(?<![\w.])(memcpy|memset|memset_zero|memcmp|memmove)\s*[\[(]",
      "raw memory function without `unsafe_` prefix",
      "`unsafe_memcpy` / `unsafe_memset` ... (check the current name)",
      "removed 1.1.0 / memmove 1.3.0"),
    r("async", "WARN", r"^\s*async\s+def\b|\bawait\s+\w", "`async`/`await`",
      "`__async def` / `__await` (async is unstable; avoid)", "1.2.0"),
    r("negative-index", "CHECK", r"\w\[\s*-\d+\s*\]",
      "negative index (rejected for List/String at compile time)",
      "`x[len(x) - 1]`", "1.0.0b1"),
]

BUILD_RULES = [
    r("mojo-test-cli", "ERROR", r"\bmojo\s+test\b", "`mojo test` CLI",
      "`mojo run` a file whose main() runs `TestSuite.discover_tests[...]`",
      "removed v25.7"),
    r("mojo-package", "WARN", r"\bmojo\s+package\b|\.mojopkg\b",
      "`mojo package` / `.mojopkg`", "`mojo precompile` / `.mojoc`",
      "renamed 1.0.0b2; .mojopkg removed 1.1.0"),
    r("magic", "CHECK", r"^\s*magic\s+\w|\bmagic\s+(run|shell|add|init)\b",
      "`magic` CLI", "`pixi`", "magic retired (date not in release notes)"),
]

MOJO_SUFFIXES = {".mojo", ".🔥"}
BUILD_NAMES = {"pixi.toml", "Makefile", "justfile", "BUILD.bazel"}
BUILD_SUFFIXES = {".sh", ".bash", ".yml", ".yaml", ".toml", ".mk"}


def strip_comment(line: str) -> str:
    """Blank out string-literal contents and drop a trailing `# ...` comment."""
    out = []
    quote = None
    i = 0
    while i < len(line):
        ch = line[i]
        if quote:
            if ch == "\\":
                out.append("  ")
                i += 2
                continue
            if ch == quote:
                quote = None
                out.append(ch)
            else:
                out.append(" ")
        elif ch in "\"'":
            quote = ch
            out.append(ch)
        elif ch == "#":
            break
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def iter_files(paths, build_files):
    for p in paths:
        p = Path(p)
        files = [p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file())
        for f in files:
            rel = f.relative_to(p) if p.is_dir() else Path(f.name)
            if any(part.startswith(".") for part in rel.parts):
                continue  # .git, .pixi, ... inside the scanned tree
            if f.suffix in MOJO_SUFFIXES:
                yield f, MOJO_RULES
            elif build_files and (f.suffix in BUILD_SUFFIXES or f.name in BUILD_NAMES):
                yield f, BUILD_RULES


def scan(path: Path, rules):
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        print(f"{path}: cannot read: {e}", file=sys.stderr)
        return
    in_doc = False
    for n, raw in enumerate(text.splitlines(), 1):
        # Skip docstring bodies (lines between triple quotes) in Mojo files.
        if rules is MOJO_RULES and raw.count('"""') % 2 == 1:
            in_doc = not in_doc
            continue
        if in_doc:
            continue
        line = strip_comment(raw)
        if not line.strip():
            continue
        for rule in rules:
            if rule.pattern.search(line):
                yield n, rule, raw.strip()


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("paths", nargs="+", help="files or directories to scan")
    ap.add_argument("--json", action="store_true", help="emit JSON lines")
    ap.add_argument("--no-build-files", action="store_true",
                    help="only scan .mojo files")
    ap.add_argument("--no-checks", action="store_true",
                    help="hide CHECK (heuristic) findings; show ERROR and WARN")
    args = ap.parse_args()

    counts = {"ERROR": 0, "WARN": 0, "CHECK": 0}
    for f, rules in iter_files(args.paths, not args.no_build_files):
        for n, rule, src in scan(f, rules):
            if args.no_checks and rule.severity == "CHECK":
                continue
            counts[rule.severity] += 1
            if args.json:
                print(json.dumps({
                    "file": str(f), "line": n, "severity": rule.severity,
                    "rule": rule.rid, "what": rule.what, "fix": rule.fix,
                    "release": rule.release, "source": src,
                }))
            else:
                print(f"{f}:{n}: {rule.severity} {rule.rid}: {rule.what} -> "
                      f"{rule.fix} ({rule.release})\n    {src}")
    if not args.json:
        print(f"\nsummary: {counts['ERROR']} error, {counts['WARN']} warn, "
              f"{counts['CHECK']} check", file=sys.stderr)
    return 1 if counts["ERROR"] else 0


if __name__ == "__main__":
    sys.exit(main())
