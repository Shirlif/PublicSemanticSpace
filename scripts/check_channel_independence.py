"""Check declared channel provenance and benchmark headroom.

The provenance file (``configs/channel_provenance.json``) is a **declaration**:
each task names its ground-truth source, the physical-quantity terms that
identify that source, and for every channel a ``kind`` (``independent_sensor``,
``derived``, ``oracle`` or ``gt``) plus, when derived, the ``derived_from``
physical quantity.

The checker validates that declaration and joins it with the benchmark
results:

1. A channel is ``NOT_INDEPENDENT`` when it is declared ``gt``/``oracle``, when
   it is explicitly marked ``same_source_as_gt``, or when its ``derived_from``
   text names one of the task's declared ``gt_quantity_terms``.
2. A task is ``SATURATED`` when ``1 - best_single_f1 < 0.05``.
3. A task fails (exit 1) only when it has a ``NOT_INDEPENDENT`` channel **and**
   is declared ``used_for_capability_conclusion``.  Saturated tasks and
   non-capability tasks are printed as ``mechanism-only``; they do not fail.

What this script does *not* do: it does not inspect the rows, fit anything, or
discover same-source channels automatically.  The same-source judgement is the
declared ``kind``/``derived_from``/``gt_quantity_terms`` triple; the script only
checks that the declaration is internally consistent and that the result is not
saturated.  A wrong declaration passes this checker, so provenance facts still
need a human review against the simulator/sensor code.

Usage::

    python scripts/check_channel_independence.py
    python scripts/check_channel_independence.py \
        --provenance configs/channel_provenance.json \
        --results eval/results/task_routing/summary.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pss._console import ensure_utf8

DEFAULT_PROVENANCE = REPO_ROOT / "configs" / "channel_provenance.json"
DEFAULT_RESULTS = REPO_ROOT / "eval" / "results" / "task_routing" / "summary.json"

KINDS = ("independent_sensor", "derived", "oracle", "gt")
NOT_INDEPENDENT = "NOT_INDEPENDENT"
INDEPENDENT = "INDEPENDENT"
SATURATION_HEADROOM = 0.05


def _resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else REPO_ROOT / candidate


def load_provenance(path: str | Path = DEFAULT_PROVENANCE) -> dict:
    """Load and validate the declared provenance file."""
    path = _resolve(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        raise ValueError(f"{path}: provenance must be a non-empty object")

    for task, spec in data.items():
        if not isinstance(spec, dict):
            raise ValueError(f"{path}: task {task!r} must be an object")
        if not spec.get("gt_source"):
            raise ValueError(f"{path}: task {task!r} is missing 'gt_source'")
        terms = spec.get("gt_quantity_terms", [])
        if not isinstance(terms, list) or not all(isinstance(t, str) for t in terms):
            raise ValueError(
                f"{path}: task {task!r} 'gt_quantity_terms' must be a list of strings"
            )
        channels = spec.get("channels")
        if not isinstance(channels, dict) or not channels:
            raise ValueError(f"{path}: task {task!r} has no channels")
        flag = spec.get("used_for_capability_conclusion", False)
        if not isinstance(flag, bool):
            raise ValueError(
                f"{path}: task {task!r} 'used_for_capability_conclusion' must be a boolean"
            )
        for channel, decl in channels.items():
            if not isinstance(decl, dict):
                raise ValueError(f"{path}: {task}.{channel} must be an object")
            if decl.get("kind") not in KINDS:
                raise ValueError(
                    f"{path}: {task}.{channel}.kind must be one of {KINDS}, "
                    f"got {decl.get('kind')!r}"
                )
            if decl.get("kind") == "derived" and not decl.get("derived_from"):
                raise ValueError(
                    f"{path}: {task}.{channel} is 'derived' but has no 'derived_from'"
                )
    return data


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def derived_from_hits(derived_from: str, gt_quantity_terms: list[str]) -> list[str]:
    """Return the declared GT quantities named by ``derived_from``.

    This is a text-consistency check against the declaration, not automatic
    same-source discovery.
    """
    haystack = _normalise(derived_from)
    hits = []
    for term in gt_quantity_terms:
        needle = _normalise(term)
        if needle and needle in haystack:
            hits.append(term)
    return hits


def channel_independence(decl: dict, gt_quantity_terms: list[str]) -> tuple[str, str]:
    """Return ``(status, reason)`` for one declared channel."""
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
    return INDEPENDENT, ""


def _dig(obj, *keys):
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


def _first_float(values):
    for value in values:
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            return float(value)
    return None


def best_single_f1(results: dict, task: str) -> float | None:
    """Read the calibrated best-single F1 from the first stage that has it."""
    return _first_float(
        [
            _dig(results, "r1", "tasks", task, "best_single_f1"),
            _dig(results, "r3", "tasks", task, "best_single_f1"),
            _dig(results, "r0", "tasks", task, "best_single_test_f1"),
            _dig(results, "r4b", "tasks", task, "default", "best_single_in_task"),
        ]
    )


def analyse(provenance: dict, results: dict | None) -> list[dict]:
    """Build one report row per declared task."""
    rows = []
    for task, spec in provenance.items():
        terms = list(spec.get("gt_quantity_terms", []))
        channels = []
        for name, decl in spec["channels"].items():
            status, reason = channel_independence(decl, terms)
            channels.append(
                {
                    "channel": name,
                    "kind": decl.get("kind"),
                    "derived_from": decl.get("derived_from", ""),
                    "status": status,
                    "reason": reason,
                }
            )
        bad = [c["channel"] for c in channels if c["status"] == NOT_INDEPENDENT]
        best = best_single_f1(results, task) if results is not None else None
        headroom = None if best is None else 1.0 - best
        saturated = bool(headroom is not None and headroom < SATURATION_HEADROOM)
        used = bool(spec.get("used_for_capability_conclusion", False))

        if best is None:
            verdict = "NO_RESULTS"
        elif bad and used:
            verdict = "FAIL: NOT_INDEPENDENT used for capability"
        elif bad:
            verdict = "NOT_INDEPENDENT (mechanism-only)"
        elif saturated:
            verdict = "SATURATED (mechanism-only)"
        else:
            verdict = "CAPABILITY-CANDIDATE"

        rows.append(
            {
                "task": task,
                "gt_source": spec.get("gt_source", ""),
                "channels": channels,
                "not_independent": bad,
                "best_single_f1": best,
                "headroom": headroom,
                "saturated": saturated,
                "used_for_capability_conclusion": used,
                "verdict": verdict,
            }
        )
    return rows


def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return "-"
    return f"{value:.{digits}f}"


def _print_table(headers: list[str], rows: list[list[str]]) -> None:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    line = "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    print(line)
    print("  ".join("-" * widths[i] for i in range(len(headers))))
    for row in rows:
        print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)))


def main(argv: list[str] | None = None) -> int:
    ensure_utf8()
    parser = argparse.ArgumentParser(
        description="Check declared channel provenance and task headroom."
    )
    parser.add_argument("--provenance", default=str(DEFAULT_PROVENANCE))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    args = parser.parse_args(argv)

    provenance = load_provenance(args.provenance)
    results_path = _resolve(args.results)
    results = None
    if results_path.exists():
        results = json.loads(results_path.read_text(encoding="utf-8"))
    else:
        print(f"warning: results file not found: {results_path}; headroom not checked")

    rows = analyse(provenance, results)

    print("Channel provenance (declared facts)")
    channel_rows = []
    for row in rows:
        for channel in row["channels"]:
            channel_rows.append(
                [
                    row["task"],
                    channel["channel"],
                    str(channel["kind"]),
                    channel["status"],
                    channel["derived_from"] or "-",
                ]
            )
    _print_table(
        ["task", "channel", "kind", "independence", "derived_from"], channel_rows
    )

    print()
    print("Task headroom and capability scope")
    task_rows = []
    for row in rows:
        task_rows.append(
            [
                row["task"],
                _fmt(row["best_single_f1"]),
                _fmt(row["headroom"]),
                "yes" if row["saturated"] else "no",
                ",".join(row["not_independent"]) or "-",
                "yes" if row["used_for_capability_conclusion"] else "no",
                row["verdict"],
            ]
        )
    _print_table(
        [
            "task",
            "best_single",
            "headroom",
            "saturated",
            "not_independent",
            "capability",
            "verdict",
        ],
        task_rows,
    )

    failures = [row for row in rows if row["verdict"].startswith("FAIL")]
    mechanism = [
        row["task"]
        for row in rows
        if row["verdict"].startswith(("NOT_INDEPENDENT", "SATURATED"))
    ]
    print()
    if mechanism:
        print(
            "mechanism-only: "
            + ", ".join(mechanism)
            + " (saturated or same-source channels; do not cite as capability evidence)"
        )
    if failures:
        print(
            "FAIL: NOT_INDEPENDENT channel(s) declared for a capability conclusion in: "
            + ", ".join(row["task"] for row in failures)
        )
    print(
        "note: this check validates declarations + saturation only; it does not "
        "auto-discover same-source channels."
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
