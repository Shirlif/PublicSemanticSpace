#!/usr/bin/env python
"""Check that Makefile result entries write a provenance manifest.

Every ``python -m ...`` entry in the Makefile that writes under
``eval/results/`` must call ``write_manifest``, ``auto_manifest`` or import
``pss.eval.manifest`` so a reported number can be traced to a commit, seed and
config.  Non-experiment entries (data downloads, packaging utilities) are
listed in ``EXEMPTIONS`` with a reason instead of being silently ignored.

Output is one line per entry::

    PASS    pss.eval.system_scorecard
    EXEMPT  pss.prototypes.scripts.package_ops  # packaging utility, not an experiment
    MISSING pss.eval.scripts.run_runtime

Any ``MISSING`` makes the script exit 1.  The check is static: it parses the
Makefile and reads the module sources, it never imports or runs a runner.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

# Modules whose Makefile entry writes under eval/results/ but which are not
# experiments.  Each reason is required; an empty reason is a programming
# error.  Do not add result-producing runners here to silence a failure.
EXEMPTIONS: dict[str, str] = {
    "pss.rd2.public.scripts.download_smoke": (
        "public dataset download / availability smoke; writes no experiment metric"
    ),
    "pss.prototypes.scripts.package_ops": (
        "prototype package add/rollback/verify utility; not an experiment"
    ),
    "pss.eval.suite.runner": (
        "frozen path (G0 lists pss/eval/suite/): a manifest cannot be added "
        "inside the suite runner; callers must write it"
    ),
}

_PYTHON_M = re.compile(r"\bpython(?:3(?:\.\d+)?)?\s+-m\s+([A-Za-z_][\w.]*)")
_MANIFEST = re.compile(
    r"\bwrite_manifest\b"
    r"|\bauto_manifest\s*\("
    r"|pss\.eval\.manifest"
    r"|from\s+pss\.eval\s+import\s+manifest"
)

PASS = "PASS"
EXEMPT = "EXEMPT"
MISSING = "MISSING"


@dataclass
class Result:
    module: str
    status: str
    detail: str = ""


def _logical_lines(text: str):
    """Yield Makefile logical lines (backslash continuations joined)."""
    buffer = ""
    for raw in text.splitlines():
        stripped = raw.rstrip()
        if stripped.endswith("\\"):
            buffer += stripped[:-1] + " "
            continue
        buffer += stripped
        if buffer.strip():
            yield buffer
        buffer = ""
    if buffer.strip():
        yield buffer


def find_entries(makefile_text: str) -> dict[str, str]:
    """Map module -> concatenated command text for every ``python -m`` entry."""
    entries: dict[str, str] = {}
    for line in _logical_lines(makefile_text):
        for match in _PYTHON_M.finditer(line):
            module = match.group(1)
            command = line[match.start():].strip()
            if module in entries:
                entries[module] = entries[module] + " ; " + command
            else:
                entries[module] = command
    return entries


def module_source(root: Path, module: str) -> Path | None:
    relative = Path(*module.split("."))
    for candidate in (root / relative.with_suffix(".py"), root / relative / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def writes_results(root: Path, module: str, command: str) -> tuple[bool, Path | None]:
    """Whether this entry produces files under ``eval/results/``."""
    source = module_source(root, module)
    if "eval/results" in command:
        return True, source
    if source is not None:
        try:
            if "eval/results" in source.read_text(encoding="utf-8", errors="replace"):
                return True, source
        except OSError:
            pass
    return False, source


def _has_manifest(source: Path | None) -> bool:
    if source is None:
        return False
    try:
        return bool(_MANIFEST.search(source.read_text(encoding="utf-8", errors="replace")))
    except OSError:
        return False


def check(
    makefile: str | Path,
    root: str | Path,
    exemptions: dict[str, str] | None = None,
) -> list[Result]:
    """Classify every result-writing Makefile entry.

    ``root`` is the project root used to resolve ``pss.foo.bar`` to a source
    file.  Raises ``ValueError`` for an exemption without a reason.
    """
    exemptions = EXEMPTIONS if exemptions is None else exemptions
    for module, reason in exemptions.items():
        if not str(reason).strip():
            raise ValueError(f"exemption for {module!r} has no reason")

    makefile = Path(makefile)
    root = Path(root)
    entries = find_entries(makefile.read_text(encoding="utf-8"))

    results: list[Result] = []
    for module in sorted(entries):
        command = entries[module]
        produces, source = writes_results(root, module, command)
        if not produces:
            continue
        if module in exemptions:
            results.append(Result(module, EXEMPT, exemptions[module]))
        elif _has_manifest(source):
            results.append(Result(module, PASS, ""))
        elif source is None:
            results.append(Result(module, MISSING, "module source not found"))
        else:
            try:
                detail = str(source.relative_to(root))
            except ValueError:
                detail = str(source)
            results.append(Result(module, MISSING, detail))
    return results


def render(results: list[Result]) -> str:
    lines = []
    for result in results:
        detail = f"  # {result.detail}" if result.detail else ""
        lines.append(f"{result.status:<7} {result.module}{detail}")
    counts = {
        PASS: sum(r.status == PASS for r in results),
        EXEMPT: sum(r.status == EXEMPT for r in results),
        MISSING: sum(r.status == MISSING for r in results),
    }
    lines.append(
        f"PASS: {counts[PASS]}  EXEMPT: {counts[EXEMPT]}  MISSING: {counts[MISSING]}"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--makefile", type=Path, default=Path("Makefile"))
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="project root for module resolution (default: makefile's directory)",
    )
    args = parser.parse_args(argv)

    root = args.root if args.root is not None else args.makefile.resolve().parent
    if not args.makefile.is_file():
        print(f"MISSING {args.makefile} (Makefile not found)")
        return 1
    results = check(args.makefile, root)
    print(render(results))
    return 1 if any(r.status == MISSING for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
