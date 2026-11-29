"""Verify that high-risk paper claims still match their evidence files.

The registry lives in ``notes/claims.json``.  Each claim names a ``source``
file and an ``extract`` expression:

``regex:<pattern>``
    Search the source as text.  The first match is the hit; if the pattern
    contains a capture group, group 1 is the extracted value, otherwise the
    whole match is used.

``json:<dotted.path>``
    Walk a JSON document.  Dict keys and list indices are separated by dots,
    e.g. ``json:summary.flat.INT.mean``.

A claim passes when the extract finds a value that matches the registered
``value`` (exact text match, or numeric equality within 0.002 so that rounded
three-decimal claims match full-precision scorecards).

Example
-------
python -m pss.eval.scripts.check_claims
python -m pss.eval.scripts.check_claims --json
python -m pss.eval.scripts.check_claims --registry notes/claims.json

Exit code is 0 when every active claim passes, 1 when any is missing.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_REGISTRY = REPO_ROOT / "notes" / "claims.json"

PASS = "PASS"
MISSING = "MISSING"
ERROR = "ERROR"
SKIP = "SKIP"


@dataclass
class ClaimResult:
    id: str
    status: str
    expected: str
    extracted: str
    source: str
    detail: str = ""


def load_registry(path: Path | str) -> dict[str, Any]:
    """Load and minimally validate a claim registry."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != 1:
        raise ValueError(f"{path}: unsupported schema {data.get('schema')!r}")
    claims = data.get("claims")
    if not isinstance(claims, list) or not claims:
        raise ValueError(f"{path}: 'claims' must be a non-empty list")
    return data


def _resolve_json(document: Any, dotted_path: str) -> Any:
    current = document
    for part in dotted_path.split("."):
        if isinstance(current, list):
            current = current[int(part)]
        elif isinstance(current, dict):
            current = current[part]
        else:
            raise KeyError(f"cannot descend into {type(current).__name__} at {part!r}")
    return current


def _as_text(value: Any) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return f"{value:.12g}"
    return str(value)


def values_match(expected: str, actual: str) -> bool:
    """Exact text match, or numeric equality within three-decimal rounding."""
    expected = expected.strip()
    actual = actual.strip()
    if expected == actual:
        return True
    try:
        return abs(float(expected) - float(actual)) <= 0.002
    except ValueError:
        return False


def extract_value(source: Path, extract: str) -> tuple[bool, str, str]:
    """Return ``(found, extracted_text, detail)`` for one source file."""
    if extract.startswith("regex:"):
        pattern_text = extract[len("regex:") :]
        try:
            pattern = re.compile(pattern_text)
        except re.error as exc:
            return False, "", f"bad regex: {exc}"
        if not source.exists():
            raise FileNotFoundError(source)
        text = source.read_text(encoding="utf-8", errors="replace")
        match = pattern.search(text)
        if match is None:
            return False, "", "regex did not match"
        extracted = match.group(1) if match.groups() and match.group(1) is not None else match.group(0)
        return True, extracted, ""

    if extract.startswith("json:"):
        dotted_path = extract[len("json:") :]
        if not source.exists():
            raise FileNotFoundError(source)
        document = json.loads(source.read_text(encoding="utf-8"))
        try:
            value = _resolve_json(document, dotted_path)
        except (KeyError, IndexError, ValueError) as exc:
            return False, "", f"json path failed: {exc}"
        return True, _as_text(value), ""

    raise ValueError(f"unknown extract prefix: {extract.split(':', 1)[0]!r}")


def check_registry(registry_path: Path | str = DEFAULT_REGISTRY) -> list[ClaimResult]:
    """Check every claim in the registry and return per-claim results."""
    registry_path = Path(registry_path)
    data = load_registry(registry_path)
    results: list[ClaimResult] = []

    for claim in data["claims"]:
        claim_id = str(claim.get("id", "?"))
        source_text = str(claim.get("source", ""))
        expected = str(claim.get("value", ""))
        extract = str(claim.get("extract", ""))
        status = str(claim.get("status", "active"))

        if status != "active":
            results.append(
                ClaimResult(claim_id, SKIP, expected, "", source_text, f"status={status}")
            )
            continue

        source = Path(source_text)
        if not source.is_absolute():
            source = REPO_ROOT / source

        try:
            found, extracted, detail = extract_value(source, extract)
        except FileNotFoundError:
            results.append(
                ClaimResult(claim_id, ERROR, expected, "", source_text, "source not found")
            )
            continue
        except Exception as exc:  # noqa: BLE001 - report, do not crash the checker
            results.append(
                ClaimResult(claim_id, ERROR, expected, "", source_text, f"{type(exc).__name__}: {exc}")
            )
            continue

        if found and (not expected or values_match(expected, extracted)):
            results.append(ClaimResult(claim_id, PASS, expected, extracted, source_text))
        elif found:
            results.append(
                ClaimResult(
                    claim_id,
                    MISSING,
                    expected,
                    extracted,
                    source_text,
                    f"found {extracted!r}, expected {expected!r}",
                )
            )
        else:
            results.append(ClaimResult(claim_id, MISSING, expected, "", source_text, detail))

    return results


def summarise(results: Iterable[ClaimResult]) -> dict[str, int]:
    summary = {"total": 0, "passed": 0, "missing": 0, "errors": 0, "skipped": 0}
    for result in results:
        summary["total"] += 1
        if result.status == PASS:
            summary["passed"] += 1
        elif result.status == MISSING:
            summary["missing"] += 1
        elif result.status == ERROR:
            summary["errors"] += 1
        else:
            summary["skipped"] += 1
    return summary


def _print_table(results: list[ClaimResult]) -> None:
    headers = ("ID", "STATUS", "EXPECTED", "EXTRACTED", "SOURCE")
    rows = [
        (r.id, r.status, r.expected, r.extracted, r.source)
        for r in results
    ]
    widths = [len(h) for h in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def fmt(row: tuple[str, ...]) -> str:
        return "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip()

    print(fmt(headers))
    print(fmt(tuple("-" * width for width in widths)))
    for row in rows:
        print(fmt(row))

    failures = [r for r in results if r.status in (MISSING, ERROR)]
    for result in failures:
        print(f"\n{result.status} {result.id}: {result.detail}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--registry",
        type=Path,
        default=DEFAULT_REGISTRY,
        help=f"claim registry (default: {DEFAULT_REGISTRY})",
    )
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args(argv)

    try:
        results = check_registry(args.registry)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"cannot read registry {args.registry}: {exc}", file=sys.stderr)
        return 1

    summary = summarise(results)
    failed = summary["missing"] + summary["errors"]

    if args.json:
        payload = {
            "schema": 1,
            "registry": str(args.registry),
            "summary": summary,
            "ok": failed == 0,
            "claims": [asdict(result) for result in results],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        _print_table(results)
        print(
            f"\n{summary['passed']}/{summary['total']} passed, "
            f"{summary['missing']} missing, {summary['errors']} errors, "
            f"{summary['skipped']} skipped"
        )

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
