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

Every claim must also declare ``strength``: ``capability``, ``mechanism-only``
or ``pilot``.  ``capability`` is rejected unless the source declares at least
three seeds and a paired test/CI, the claim maps to a task via ``task``, and
that task is both channel-independent and has headroom ``>= 0.05``.  The
derivation lives in :func:`derive_strength`; it is not hand-maintained.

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
DEFAULT_PROVENANCE = REPO_ROOT / "configs" / "channel_provenance.json"
DEFAULT_RESULTS = REPO_ROOT / "eval" / "results" / "task_routing" / "summary.json"
DEFAULT_HEADROOM = REPO_ROOT / "reports" / "headroom.md"

PASS = "PASS"
MISSING = "MISSING"
ERROR = "ERROR"
SKIP = "SKIP"

STRENGTH_VALUES = ("capability", "mechanism-only", "pilot")
HEADROOM_MIN = 0.05
BEST_SINGLE_MAX = 0.95
NOT_INDEPENDENT = "NOT_INDEPENDENT"


@dataclass
class ClaimResult:
    id: str
    status: str
    expected: str
    extracted: str
    source: str
    detail: str = ""
    strength: str = ""
    derived_strength: str = ""


# ---------------------------------------------------------------------------
# Strength policy (L9)
#
# A claim may be labelled ``capability`` only when all four conditions hold:
#   1. its source report declares at least three seeds;
#   2. the source declares a paired test or a confidence interval;
#   3. the claim maps to a task in ``configs/channel_provenance.json`` whose
#      declared channels are all independent of the ground truth;
#   4. that task has headroom ``1 - best_single >= 0.05`` (and is not above the
#      0.95 saturation guard used by ``scripts/report_headroom.py``).
#
# ``pilot`` is reserved for explicitly single-seed evidence or event-level
# samples below 50.  Everything else is ``mechanism-only``.
# ---------------------------------------------------------------------------

_SEED_RANGE_RE = re.compile(r"seeds?\s*[:=]?\s*(\d+)\s*[–\-]\s*(\d+)", re.IGNORECASE)
_SEED_NUMBER_RE = re.compile(r"seeds?\s*[:=]\s*(\d+)", re.IGNORECASE)
_SEED_SUFFIX_RE = re.compile(r"(\d+)\s*(?:个)?\s*seeds?\b", re.IGNORECASE)
_SEED_LIST_RE = re.compile(
    r"seeds?\s*[:=]?\s*((?:\d+\s*[,，、]\s*)+\d+)", re.IGNORECASE
)
_SEED_SINGLE_RE = re.compile(r"\bseed\s+(\d+)\b", re.IGNORECASE)
_EVENT_SAMPLE_RES = (
    re.compile(r"events?\s*[:=]\s*(\d+)", re.IGNORECASE),
    re.compile(r"(\d+)\s*(?:个)?\s*(?:events?|事件)"),
)
_CI_RE = re.compile(
    r"\bCI\b|\bbootstrap\b|\bpaired\b|配对\s*(?:检验|测试|bootstrap|比较)|置信区间",
    re.IGNORECASE,
)
_NEGATED_CI_RE = re.compile(
    r"不是[^。\n]*(?:CI|置信)|not\s+(?:a\s+)?(?:CI|confidence)|没有\s*(?:CI|置信)",
    re.IGNORECASE,
)


def resolve_source(source_text: str | Path) -> Path:
    """Resolve a registry source path, which may be repo-relative."""
    source = Path(source_text)
    return source if source.is_absolute() else REPO_ROOT / source


def declared_seeds(text: str) -> int | None:
    """Best-effort count of the seeds declared in a report.

    Handles ``seeds: 5``, ``3 seeds``, ``seeds 0-5``, ``seeds 0,1,2`` and
    ``seed 0``.  The first declaration in the document wins: later mentions are
    often about a single follow-up run or a "raise this to 3-5 seeds"
    recommendation, not the main experiment.
    """
    candidates: list[tuple[int, int]] = []
    for match in _SEED_RANGE_RE.finditer(text):
        low, high = int(match.group(1)), int(match.group(2))
        if high >= low:
            candidates.append((match.start(), high - low + 1))
    for pattern in (_SEED_NUMBER_RE, _SEED_SUFFIX_RE, _SEED_SINGLE_RE):
        candidates.extend((match.start(), int(match.group(1))) for match in pattern.finditer(text))
    for match in _SEED_LIST_RE.finditer(text):
        candidates.append((match.start(), len(re.findall(r"\d+", match.group(1)))))
    for _, count in sorted(candidates):
        if count > 0:
            return count
    return None


def has_paired_test_or_ci(text: str) -> bool:
    """Whether a report declares a paired test or a confidence interval."""
    for line in text.splitlines():
        if not _CI_RE.search(line):
            continue
        if _NEGATED_CI_RE.search(line):
            continue
        return True
    return False


def declared_event_sample(text: str) -> int | None:
    """Smallest event-level sample size declared in a report, if any."""
    samples: list[int] = []
    for pattern in _EVENT_SAMPLE_RES:
        samples.extend(int(match.group(1)) for match in pattern.finditer(text))
    positive = [sample for sample in samples if sample > 0]
    return min(positive) if positive else None


@dataclass
class SourceEvidence:
    path: str
    available: bool = False
    seeds: int | None = None
    paired_or_ci: bool = False
    event_sample: int | None = None


def inspect_source(source_text: str | Path) -> SourceEvidence:
    """Read the metadata needed by the strength policy from one source file."""
    path = resolve_source(source_text)
    evidence = SourceEvidence(path=str(path))
    if not path.exists():
        return evidence
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return evidence
    evidence.available = True
    evidence.seeds = declared_seeds(text)
    evidence.paired_or_ci = has_paired_test_or_ci(text)
    evidence.event_sample = declared_event_sample(text)
    return evidence


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def derived_from_hits(derived_from: str, gt_quantity_terms: list[str]) -> list[str]:
    """Return declared GT quantities named by ``derived_from`` (text check)."""
    haystack = _normalise(derived_from)
    hits = []
    for term in gt_quantity_terms:
        needle = _normalise(term)
        if needle and needle in haystack:
            hits.append(term)
    return hits


def channel_independence(decl: dict, gt_quantity_terms: list[str]) -> tuple[str, str]:
    """Return ``(status, reason)`` for one declared channel."""
    if not isinstance(decl, dict):
        return NOT_INDEPENDENT, "channel declaration is not an object"
    kind = str(decl.get("kind", "")).strip()
    if kind in ("gt", "oracle"):
        return NOT_INDEPENDENT, f"declared kind={kind}"
    if decl.get("same_source_as_gt") is True:
        return NOT_INDEPENDENT, "declared same_source_as_gt=true"
    derived_from = decl.get("derived_from")
    if derived_from:
        hits = derived_from_hits(str(derived_from), gt_quantity_terms)
        if hits:
            return NOT_INDEPENDENT, "derived_from names GT quantity: " + ", ".join(hits)
    return "INDEPENDENT", ""


def load_channel_provenance(path: str | Path = DEFAULT_PROVENANCE) -> dict[str, Any]:
    """Load ``configs/channel_provenance.json`` (empty on missing/unreadable)."""
    resolved = resolve_source(path)
    try:
        data = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def parse_headroom_markdown(text: str) -> dict[str, Any]:
    """Parse ``reports/headroom.md`` into the shape of the routing summary.

    This is the documented fallback when ``summary.json`` is unavailable.  The
    report has one row per task; only the first two cells (task, best single)
    are needed to recover headroom.
    """
    tasks: dict[str, dict[str, float]] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if len(cells) < 2:
            continue
        task = cells[0]
        if not task or task.lower() == "task":
            continue
        try:
            best = float(cells[1])
        except ValueError:
            continue
        if 0.0 <= best <= 1.0:
            tasks[task] = {"best_single_f1": best}
    return {"r1": {"tasks": tasks}} if tasks else {}


def load_task_results(path: str | Path = DEFAULT_RESULTS) -> dict[str, Any]:
    """Load the task-routing summary, falling back to ``reports/headroom.md``.

    The fallback only applies to the default summary location; an explicitly
    supplied results file that is missing stays missing.
    """
    resolved = resolve_source(path)
    try:
        data = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        data = {}
    if isinstance(data, dict) and data:
        return data
    if resolved.resolve() == DEFAULT_RESULTS.resolve() and DEFAULT_HEADROOM.exists():
        try:
            return parse_headroom_markdown(
                DEFAULT_HEADROOM.read_text(encoding="utf-8", errors="replace")
            )
        except OSError:
            return {}
    return {}


def _dig(obj: Any, *keys: Any) -> Any:
    current = obj
    for key in keys:
        if isinstance(current, dict) and key in current:
            current = current[key]
        elif isinstance(current, list) and isinstance(key, int):
            if not 0 <= key < len(current):
                return None
            current = current[key]
        else:
            return None
    return current


def _first_float(values: Iterable[Any]) -> float | None:
    for value in values:
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            return float(value)
    return None


def best_single_f1(results: dict[str, Any], task: str) -> float | None:
    """Read the calibrated best-single F1 from the first stage that has it."""
    return _first_float(
        [
            _dig(results, "r1", "tasks", task, "best_single_f1"),
            _dig(results, "r3", "tasks", task, "best_single_f1"),
            _dig(results, "r0", "tasks", task, "best_single_test_f1"),
            _dig(results, "r4b", "tasks", task, "default", "best_single_in_task"),
        ]
    )


def task_independence(
    provenance: dict[str, Any], task: str
) -> tuple[bool, str]:
    """Whether every declared channel for ``task`` is independent of its GT."""
    spec = provenance.get(task)
    if not isinstance(spec, dict):
        return False, f"task {task!r} is not declared in channel_provenance.json"
    terms = list(spec.get("gt_quantity_terms", []))
    channels = spec.get("channels", {})
    if not isinstance(channels, dict) or not channels:
        return False, f"task {task!r} declares no channels"
    bad = []
    for name, decl in channels.items():
        status, reason = channel_independence(decl, terms)
        if status == NOT_INDEPENDENT:
            bad.append(f"{name} ({reason})")
    if bad:
        return False, "; ".join(bad)
    return True, "all declared channels are independent"


def task_headroom(
    provenance: dict[str, Any], results: dict[str, Any], task: str
) -> float | None:
    """Return ``1 - best_single`` for ``task``, or ``None`` if unavailable."""
    if task not in provenance:
        return None
    best = best_single_f1(results, task)
    return None if best is None else 1.0 - best


def capability_reasons(
    claim: dict[str, Any],
    provenance: dict[str, Any],
    results: dict[str, Any],
) -> list[str]:
    """Return every unmet condition for a ``capability`` label (empty = met)."""
    reasons: list[str] = []
    evidence = inspect_source(str(claim.get("source", "")))
    if not evidence.available:
        reasons.append("source not found")
    else:
        if evidence.seeds is None:
            reasons.append("source declares no seed count")
        elif evidence.seeds < 3:
            reasons.append(f"source declares {evidence.seeds} seed(s), need >= 3")
        if not evidence.paired_or_ci:
            reasons.append("source declares no paired test or CI")

    task = str(claim.get("task", "")).strip()
    if not task:
        reasons.append("claim has no task mapping to channel_provenance.json")
        return reasons
    if task not in provenance:
        reasons.append(f"task {task!r} is not declared in channel_provenance.json")
        return reasons

    independent, independence_reason = task_independence(provenance, task)
    if not independent:
        reasons.append(f"task {task!r} is not channel-independent: {independence_reason}")

    headroom = task_headroom(provenance, results, task)
    if headroom is None:
        reasons.append(f"task {task!r} has no headroom result")
    else:
        if headroom < HEADROOM_MIN:
            reasons.append(f"task {task!r} headroom={headroom:.4f} < {HEADROOM_MIN}")
        best = best_single_f1(results, task)
        if best is not None and best >= BEST_SINGLE_MAX:
            reasons.append(
                f"task {task!r} best_single={best:.4f} >= {BEST_SINGLE_MAX} (saturated)"
            )
    return reasons


def derive_strength(
    claim: dict[str, Any],
    provenance: dict[str, Any] | None = None,
    results: dict[str, Any] | None = None,
) -> str:
    """Derive the maximum supportable strength for one claim."""
    provenance = load_channel_provenance() if provenance is None else provenance
    results = load_task_results() if results is None else results

    if not capability_reasons(claim, provenance, results):
        return "capability"

    evidence = inspect_source(str(claim.get("source", "")))
    if evidence.seeds is not None and evidence.seeds <= 1:
        return "pilot"
    if evidence.event_sample is not None and evidence.event_sample < 50:
        return "pilot"
    return "mechanism-only"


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
        extracted = (
            match.group(1)
            if match.groups() and match.group(1) is not None
            else match.group(0)
        )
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


def check_registry(
    registry_path: Path | str = DEFAULT_REGISTRY,
    *,
    provenance_path: Path | str = DEFAULT_PROVENANCE,
    results_path: Path | str = DEFAULT_RESULTS,
) -> list[ClaimResult]:
    """Check every claim in the registry and return per-claim results.

    Every claim must carry a valid ``strength``.  A claim declared
    ``capability`` is an error unless the strength policy in
    :func:`derive_strength` can reproduce that label.
    """
    registry_path = Path(registry_path)
    data = load_registry(registry_path)
    provenance = load_channel_provenance(provenance_path)
    results_document = load_task_results(results_path)
    results: list[ClaimResult] = []

    for claim in data["claims"]:
        claim_id = str(claim.get("id", "?"))
        source_text = str(claim.get("source", ""))
        expected = str(claim.get("value", ""))
        extract = str(claim.get("extract", ""))
        status = str(claim.get("status", "active"))
        declared_strength = str(claim.get("strength", "")).strip()
        derived_strength = derive_strength(claim, provenance, results_document)

        if declared_strength not in STRENGTH_VALUES:
            results.append(
                ClaimResult(
                    claim_id,
                    ERROR,
                    expected,
                    "",
                    source_text,
                    "missing or invalid strength: expected one of "
                    + ", ".join(STRENGTH_VALUES),
                    declared_strength,
                    derived_strength,
                )
            )
            continue

        if declared_strength == "capability" and derived_strength != "capability":
            reasons = capability_reasons(claim, provenance, results_document)
            results.append(
                ClaimResult(
                    claim_id,
                    ERROR,
                    expected,
                    "",
                    source_text,
                    "capability is not supported: " + "; ".join(reasons),
                    declared_strength,
                    derived_strength,
                )
            )
            continue

        if status != "active":
            results.append(
                ClaimResult(
                    claim_id,
                    SKIP,
                    expected,
                    "",
                    source_text,
                    f"status={status}",
                    declared_strength,
                    derived_strength,
                )
            )
            continue

        source = resolve_source(source_text)

        try:
            found, extracted, detail = extract_value(source, extract)
        except FileNotFoundError:
            results.append(
                ClaimResult(
                    claim_id,
                    ERROR,
                    expected,
                    "",
                    source_text,
                    "source not found",
                    declared_strength,
                    derived_strength,
                )
            )
            continue
        except Exception as exc:  # noqa: BLE001 - report, do not crash the checker
            results.append(
                ClaimResult(
                    claim_id,
                    ERROR,
                    expected,
                    "",
                    source_text,
                    f"{type(exc).__name__}: {exc}",
                    declared_strength,
                    derived_strength,
                )
            )
            continue

        if found and (not expected or values_match(expected, extracted)):
            results.append(
                ClaimResult(
                    claim_id,
                    PASS,
                    expected,
                    extracted,
                    source_text,
                    "",
                    declared_strength,
                    derived_strength,
                )
            )
        elif found:
            results.append(
                ClaimResult(
                    claim_id,
                    MISSING,
                    expected,
                    extracted,
                    source_text,
                    f"found {extracted!r}, expected {expected!r}",
                    declared_strength,
                    derived_strength,
                )
            )
        else:
            results.append(
                ClaimResult(
                    claim_id,
                    MISSING,
                    expected,
                    "",
                    source_text,
                    detail,
                    declared_strength,
                    derived_strength,
                )
            )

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


def strength_counts(results: Iterable[ClaimResult]) -> dict[str, int]:
    """Count claims by declared strength (including invalid/empty labels)."""
    counts = {value: 0 for value in STRENGTH_VALUES}
    for result in results:
        label = result.strength or "missing"
        counts[label] = counts.get(label, 0) + 1
    return counts


def _print_table(results: list[ClaimResult]) -> None:
    headers = ("ID", "STATUS", "STRENGTH", "EXPECTED", "EXTRACTED", "SOURCE")
    rows = [
        (r.id, r.status, r.strength or "-", r.expected, r.extracted, r.source)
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
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=DEFAULT_REGISTRY,
        help=f"claim registry (default: {DEFAULT_REGISTRY})",
    )
    parser.add_argument(
        "--provenance",
        type=Path,
        default=DEFAULT_PROVENANCE,
        help=f"channel provenance (default: {DEFAULT_PROVENANCE})",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=DEFAULT_RESULTS,
        help=f"task-routing result summary (default: {DEFAULT_RESULTS})",
    )
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args(argv)

    try:
        results = check_registry(
            args.registry, provenance_path=args.provenance, results_path=args.results
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"cannot read registry {args.registry}: {exc}", file=sys.stderr)
        return 1

    summary = summarise(results)
    strengths = strength_counts(results)
    failed = summary["missing"] + summary["errors"]

    if args.json:
        payload = {
            "schema": 1,
            "registry": str(args.registry),
            "summary": summary,
            "strengths": strengths,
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
        print(
            "strength: "
            + ", ".join(f"{name}={count}" for name, count in strengths.items())
        )

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
