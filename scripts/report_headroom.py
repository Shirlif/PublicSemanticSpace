"""Render a headroom report from the task-routing result files.

For every task the report joins the calibrated best-single F1 with the fused
arms that are comparable on the same test split (fixed uniform fusion, fixed
logistic fusion, the authority gate and the calibrated vote).  It then reports

- ``headroom = 1 - best_single`` (how much room a fusion can still win), and
- ``max_delta_vs_best = max(fused arms) - best_single``.

A task is labelled ``capability-evidence`` only when it is not saturated
(``headroom >= 0.05`` and ``best_single < 0.95``); otherwise it is
``mechanism-only``.  This file is a numeric report: it does not consult channel
provenance and does not modify any result file.

Usage::

    python scripts/report_headroom.py --out reports/headroom.md
    python scripts/report_headroom.py --results eval/results/task_routing/summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pss._console import ensure_utf8

DEFAULT_RESULTS = REPO_ROOT / "eval" / "results" / "task_routing" / "summary.json"
DEFAULT_OUT = REPO_ROOT / "reports" / "headroom.md"
HEADROOM_MIN = 0.05
BEST_SINGLE_MAX = 0.95


def _resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else REPO_ROOT / candidate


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


def extract_task(results: dict, task: str) -> dict:
    """Extract the comparable arms for one task; missing arms are ``None``."""
    best = _first_float(
        [
            _dig(results, "r1", "tasks", task, "best_single_f1"),
            _dig(results, "r3", "tasks", task, "best_single_f1"),
            _dig(results, "r0", "tasks", task, "best_single_test_f1"),
            _dig(results, "r4b", "tasks", task, "default", "best_single_in_task"),
        ]
    )
    fixed_uniform = _first_float(
        [
            _dig(results, "r1", "tasks", task, "fixed_fusion", "test", "f1"),
            _dig(results, "r3", "tasks", task, "arms", "fixed_fusion", "f1"),
        ]
    )
    fixed_logistic = _first_float(
        [
            _dig(results, "r1", "tasks", task, "fixed_fusion_logistic", "test", "f1"),
            _dig(results, "r3", "tasks", task, "arms", "fixed_fusion_logistic", "f1"),
        ]
    )
    gate = _first_float(
        [
            _dig(results, "r3", "tasks", task, "arms", "task_gate", "f1"),
            _dig(results, "r4b", "tasks", task, "default", "gate_in_task"),
        ]
    )
    vote = _first_float(
        [
            _dig(results, "r4b", "tasks", task, "default", "in_task"),
            _dig(results, "r4b", "tasks", task, "in_task", "vote_uniform", "f1"),
        ]
    )

    fused = [v for v in (fixed_uniform, fixed_logistic, gate, vote) if v is not None]
    max_delta = None if best is None or not fused else max(fused) - best
    headroom = None if best is None else 1.0 - best

    if best is None:
        conclusion = "no-results"
    elif headroom >= HEADROOM_MIN and best < BEST_SINGLE_MAX:
        conclusion = "capability-evidence"
    else:
        conclusion = "mechanism-only"

    return {
        "task": task,
        "best_single": best,
        "fixed_uniform": fixed_uniform,
        "fixed_logistic": fixed_logistic,
        "gate": gate,
        "vote": vote,
        "headroom": headroom,
        "max_delta_vs_best": max_delta,
        "conclusion": conclusion,
    }


def build_rows(results: dict) -> list[dict]:
    tasks = list(_dig(results, "r1", "tasks") or {})
    if not tasks:
        # Fall back to any stage that names tasks, then to the four known tasks.
        for stage in ("r3", "r0", "r4b"):
            tasks = list(_dig(results, stage, "tasks") or {})
            if tasks:
                break
    if not tasks:
        tasks = ["contact", "distance", "material", "occlusion"]
    return [extract_task(results, task) for task in tasks]


def _fmt(value, digits: int = 4, signed: bool = False) -> str:
    if value is None:
        return "-"
    if signed:
        return f"{value:+.{digits}f}"
    return f"{value:.{digits}f}"


def _display(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def render_markdown(rows: list[dict], results_path: Path) -> str:
    lines = [
        "# Task-routing headroom",
        "",
        f"- results: `{_display(results_path)}`",
        "- headroom = 1 - best single; max delta = best fused arm - best single",
        "- the conclusion column is numeric only; channel independence is checked separately by `scripts/check_channel_independence.py`",
        "",
        "| task | best single | fixed uniform | fixed logistic | gate | vote | headroom | max delta vs best | conclusion |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| {task} | {best} | {fu} | {fl} | {gate} | {vote} | {hr} | {delta} | {conclusion} |".format(
                task=row["task"],
                best=_fmt(row["best_single"]),
                fu=_fmt(row["fixed_uniform"]),
                fl=_fmt(row["fixed_logistic"]),
                gate=_fmt(row["gate"]),
                vote=_fmt(row["vote"]),
                hr=_fmt(row["headroom"]),
                delta=_fmt(row["max_delta_vs_best"], signed=True),
                conclusion=row["conclusion"],
            )
        )

    capability = [r["task"] for r in rows if r["conclusion"] == "capability-evidence"]
    mechanism = [r["task"] for r in rows if r["conclusion"] == "mechanism-only"]
    missing = [r["task"] for r in rows if r["conclusion"] == "no-results"]

    parts = []
    if capability:
        parts.append("capability-evidence (numeric): " + ", ".join(capability))
    if mechanism:
        parts.append("mechanism-only: " + ", ".join(mechanism))
    if missing:
        parts.append("no results: " + ", ".join(missing))
    lines.append("")
    lines.append(
        "Summary: "
        + ("; ".join(parts) if parts else "no tasks found")
        + " (criterion: headroom >= 0.05 and best single < 0.95)."
    )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ensure_utf8()
    parser = argparse.ArgumentParser(description="Render a task-routing headroom report.")
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)

    results_path = _resolve(args.results)
    if not results_path.exists():
        print(f"error: results file not found: {results_path}", file=sys.stderr)
        return 2
    results = json.loads(results_path.read_text(encoding="utf-8"))
    rows = build_rows(results)
    markdown = render_markdown(rows, results_path)

    out_path = _resolve(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown, encoding="utf-8")

    print(markdown, end="")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
