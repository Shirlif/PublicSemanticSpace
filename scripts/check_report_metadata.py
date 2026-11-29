"""Scan experiment reports for the metadata a defensible claim needs.

For every Markdown report the checker records whether it declares

- ``seeds`` (a seed count or seed list),
- a sample size (``n=...`` or ``样本量``),
- a paired test or an uncertainty interval (``CI``, ``bootstrap``, ``配对``,
  ``paired``, McNemar, Wilcoxon, ...).

The scan is deliberately pragmatic: it is a regex presence check, not a
semantic audit.  A report can mention ``seeds`` without saying how many were
used and still pass this check; the rules in
``docs/plans/PSS-证据强度规范.md`` are the authority.  The script is read-only.

Usage::

    python scripts/check_report_metadata.py
    python scripts/check_report_metadata.py --glob "docs/experiments/*.md" --strict
"""

from __future__ import annotations

import argparse
import glob
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pss._console import ensure_utf8

DEFAULT_GLOB = "docs/experiments/*.md"

SEEDS_RE = re.compile(r"(?i)\bseeds?\b|\bseed\s*[=:：]\s*\d+|种子")
N_RE = re.compile(r"(?i)\bn\s*=\s*\d[\d,]*|样本量|样本数")
CI_RE = re.compile(
    r"(?i)\bCIs?\b|confidence interval|bootstrap|置信区间|配对|paired|"
    r"wilcoxon|mcnemar|sign test|permutation test|t-test"
)

FIELDS = (("seeds", SEEDS_RE), ("n", N_RE), ("paired/CI", CI_RE))


def _resolve_glob(pattern: str) -> str:
    candidate = Path(pattern)
    if candidate.is_absolute():
        return str(candidate)
    return str(REPO_ROOT / pattern)


def scan_text(text: str) -> dict[str, bool]:
    return {name: bool(regex.search(text)) for name, regex in FIELDS}


def scan_reports(pattern: str) -> list[dict]:
    paths = sorted(Path(p) for p in glob.glob(_resolve_glob(pattern), recursive=True))
    rows = []
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            rows.append({"path": path, "missing": [f"unreadable: {exc}"]})
            continue
        present = scan_text(text)
        missing = [name for name, ok in present.items() if not ok]
        rows.append({"path": path, "present": present, "missing": missing})
    # Most incomplete reports first; ties are stable by path.
    rows.sort(key=lambda row: (-len(row["missing"]), str(row["path"]).lower()))
    return rows


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def _print_table(rows: list[dict]) -> None:
    headers = ["report", "seeds", "n", "paired/CI", "missing"]
    table = []
    for row in rows:
        present = row.get("present", {})
        table.append(
            [
                _display_path(row["path"]),
                "ok" if present.get("seeds") else "MISSING",
                "ok" if present.get("n") else "MISSING",
                "ok" if present.get("paired/CI") else "MISSING",
                str(len(row["missing"])),
            ]
        )
    widths = [len(h) for h in headers]
    for cells in table:
        for i, cell in enumerate(cells):
            widths[i] = max(widths[i], len(cell))
    print("  ".join(h.ljust(widths[i]) for i, h in enumerate(headers)))
    print("  ".join("-" * widths[i] for i in range(len(headers))))
    for cells in table:
        print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(cells)))


def main(argv: list[str] | None = None) -> int:
    ensure_utf8()
    parser = argparse.ArgumentParser(
        description="Check experiment reports for seeds, n and paired/CI metadata."
    )
    parser.add_argument("--glob", default=DEFAULT_GLOB)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit 1 when any report is missing a metadata field",
    )
    args = parser.parse_args(argv)

    rows = scan_reports(args.glob)
    if not rows:
        print(f"error: no reports matched {args.glob!r}", file=sys.stderr)
        return 2

    _print_table(rows)

    counts = {name: sum(1 for row in rows if name in row.get("missing", [])) for name, _ in FIELDS}
    incomplete = [row for row in rows if row.get("missing")]
    print()
    print(
        f"{len(rows)} reports; missing seeds={counts['seeds']}, "
        f"n={counts['n']}, paired/CI={counts['paired/CI']}"
    )
    if incomplete:
        worst = max(len(row["missing"]) for row in incomplete)
        print(
            f"{len(incomplete)} report(s) incomplete; {worst} missing field(s) at worst "
            f"({', '.join(sorted({m for row in incomplete for m in row['missing']}))})"
        )
    else:
        print("all reports declare seeds, n and paired/CI")
    return 1 if args.strict and incomplete else 0


if __name__ == "__main__":
    raise SystemExit(main())
