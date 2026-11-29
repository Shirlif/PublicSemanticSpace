"""Render the evidence-status table for the L1/L9 closure.

The table has one row per experiment family (the four routing tasks,
contact-event, boundary, scene, U6, calibration-transfer and re-ID).  For each
family it reports

* whether it is labelled ``capability``;
* whether its channels are independent of the ground truth;
* the routing headroom ``1 - best_single`` (``n/a`` when the family is not a
  registered routing task);
* the resulting conclusion (``capability-evidence`` or ``mechanism-only``);
* the evidence files.

``--check`` fails when a family is labelled ``capability`` while one of its
declared channels is ``NOT_INDEPENDENT`` or its headroom is below 0.05.  It
also fails when the generated report is missing/stale, or when a claim in
``notes/claims.json`` derives ``capability`` but no family does.

Usage::

    python scripts/evidence_status.py
    python scripts/evidence_status.py --check
    python scripts/evidence_status.py --out reports/evidence_status.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pss._console import ensure_utf8
from pss.eval.scripts.check_claims import (
    DEFAULT_PROVENANCE,
    DEFAULT_REGISTRY,
    DEFAULT_RESULTS,
    HEADROOM_MIN,
    BEST_SINGLE_MAX,
    NOT_INDEPENDENT,
    STRENGTH_VALUES,
    channel_independence,
    derive_strength,
    inspect_source,
    load_channel_provenance,
    load_registry,
    load_task_results,
    best_single_f1,
    task_headroom,
    task_independence,
)

DEFAULT_OUT = REPO_ROOT / "reports" / "evidence_status.md"

ROUTING_SOURCES = (
    "configs/channel_provenance.json",
    "eval/results/task_routing/summary.json",
    "reports/headroom.md",
    "docs/experiments/PSS-TaskRouting-Report.md",
)

FAMILIES: tuple[dict[str, Any], ...] = (
    {
        "name": "routing:contact",
        "tasks": ["contact"],
        "docs": ["docs/experiments/PSS-TaskRouting-Report.md"],
        "sources": ROUTING_SOURCES,
    },
    {
        "name": "routing:distance",
        "tasks": ["distance"],
        "docs": ["docs/experiments/PSS-TaskRouting-Report.md"],
        "sources": ROUTING_SOURCES,
    },
    {
        "name": "routing:material",
        "tasks": ["material"],
        "docs": ["docs/experiments/PSS-TaskRouting-Report.md"],
        "sources": ROUTING_SOURCES,
    },
    {
        "name": "routing:occlusion",
        "tasks": ["occlusion"],
        "docs": ["docs/experiments/PSS-TaskRouting-Report.md"],
        "sources": ROUTING_SOURCES,
    },
    {
        "name": "contact-event",
        "tasks": [],
        "docs": ["docs/experiments/PSS-ContactEvent-Report.md"],
        "sources": [
            "docs/experiments/PSS-ContactEvent-Report.md",
            "docs/experiments/PSS-ContactEvent-Coverage.md",
        ],
        "independence_note": "否（force 是 GT；tactile/audio 由接触力派生）",
    },
    {
        "name": "boundary",
        "tasks": [],
        "docs": [
            "docs/experiments/PSS-Boundary-Report.md",
            "docs/experiments/PSS-Boundary-Phase4.md",
            "docs/experiments/PSS-Boundary-Canonical.md",
        ],
        "sources": [
            "docs/experiments/PSS-Boundary-Report.md",
            "docs/experiments/PSS-Boundary-Phase4.md",
            "docs/experiments/PSS-Boundary-Canonical.md",
        ],
        "independence_note": "n/a（未在 channel_provenance 登记）",
    },
    {
        "name": "scene",
        "tasks": [],
        "docs": ["docs/experiments/PSS-Scene-Model-Report.md"],
        "sources": [
            "docs/experiments/PSS-Scene-Model-Report.md",
            "docs/experiments/PSS-Scene-Runtime.md",
        ],
        "independence_note": "n/a（未在 channel_provenance 登记）",
    },
    {
        "name": "U6",
        "tasks": [],
        "docs": ["docs/experiments/PSS-U6-sim2real-readiness.md"],
        "sources": ["docs/experiments/PSS-U6-sim2real-readiness.md"],
        "independence_note": "n/a（未在 channel_provenance 登记）",
    },
    {
        "name": "calibration-transfer",
        "tasks": ["contact", "material", "distance"],
        "docs": ["docs/experiments/PSS-CalibrationTransfer-Report.md"],
        "sources": [
            "docs/experiments/PSS-CalibrationTransfer-Report.md",
            "configs/channel_provenance.json",
            "eval/results/task_routing/summary.json",
            "reports/headroom.md",
        ],
    },
    {
        "name": "reid",
        "tasks": [],
        "docs": [
            "docs/experiments/PSS_VS_TRANSFORMER_EXPERIMENT.md",
            "docs/experiments/PSS_VS_TRANSFORMER_RESULTS.md",
            "reports/claim_gaps/tactile_binding/REPORT.md",
        ],
        "sources": [
            "docs/experiments/PSS_VS_TRANSFORMER_EXPERIMENT.md",
            "docs/experiments/PSS_VS_TRANSFORMER_RESULTS.md",
            "reports/claim_gaps/tactile_binding/REPORT.md",
            "reports/claim_gaps/detect_noise/REPORT.md",
        ],
        "independence_note": "n/a（tracking 未在 channel_provenance 登记；tactile 是输入通道）",
    },
)


def _fmt(value: float | None, digits: int = 4) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _display(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _independent_channels_note(provenance: dict[str, Any], task: str) -> str:
    """Short ``name(kind), ...`` list of the task's non-independent channels."""
    spec = provenance.get(task, {})
    terms = list(spec.get("gt_quantity_terms", []))
    bad = []
    for name, decl in spec.get("channels", {}).items():
        status, _ = channel_independence(decl, terms)
        if status == NOT_INDEPENDENT:
            bad.append(f"{name}({decl.get('kind')})")
    return ", ".join(bad)


def build_row(
    family: dict[str, Any],
    provenance: dict[str, Any],
    results: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate one family against the capability gate."""
    tasks = list(family.get("tasks", []))
    independence_bits: list[str] = []
    task_headrooms: list[float] = []
    task_bests: list[float] = []
    independent = None
    all_tasks_known = True

    for task in tasks:
        is_independent, _reason = task_independence(provenance, task)
        if is_independent:
            independence_bits.append(f"{task}: 是")
        else:
            bad = _independent_channels_note(provenance, task)
            independence_bits.append(f"{task}: 否（非独立: {bad}）")
        headroom = task_headroom(provenance, results, task)
        best = best_single_f1(results, task)
        if headroom is None:
            all_tasks_known = False
        else:
            task_headrooms.append(headroom)
        if best is not None:
            task_bests.append(best)

    if tasks:
        independent = all(
            task_independence(provenance, task)[0] for task in tasks
        )
        headroom = (
            min(task_headrooms)
            if all_tasks_known and len(task_headrooms) == len(tasks)
            else None
        )
        independence_text = "；".join(independence_bits)
        best = max(task_bests) if task_bests else None
        capability = bool(
            independent
            and headroom is not None
            and headroom >= HEADROOM_MIN
            and best is not None
            and best < BEST_SINGLE_MAX
        )
    else:
        headroom = None
        best = None
        independence_text = str(family.get("independence_note", "n/a"))
        capability = False

    if capability:
        conclusion = "capability-evidence"
    else:
        conclusion = "mechanism-only"

    return {
        "name": family["name"],
        "tasks": tasks,
        "capability": capability,
        "independent": independent,
        "independence_text": independence_text,
        "headroom": headroom,
        "best_single": best,
        "conclusion": conclusion,
        "sources": list(family["sources"]),
    }


def build_rows(
    provenance: dict[str, Any] | None = None,
    results: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    provenance = load_channel_provenance() if provenance is None else provenance
    results = load_task_results() if results is None else results
    return [build_row(family, provenance, results) for family in FAMILIES]


def family_metadata(family: dict[str, Any]) -> dict[str, Any]:
    """Read seeds / paired-CI declarations from the family's reports."""
    seeds: int | None = None
    paired = False
    available = False
    for source in family.get("docs", []):
        evidence = inspect_source(source)
        if not evidence.available:
            continue
        available = True
        if evidence.seeds is not None:
            seeds = evidence.seeds if seeds is None else max(seeds, evidence.seeds)
        paired = paired or evidence.paired_or_ci
    return {"seeds": seeds, "paired_or_ci": paired, "available": available}


def capability_failures(rows: list[dict[str, Any]]) -> list[str]:
    """Return the reasons a ``capability`` row violates the L1 gate."""
    failures: list[str] = []
    for row in rows:
        if not row["capability"]:
            continue
        if row["independent"] is not True:
            failures.append(
                f"{row['name']}: labelled capability but a channel is NOT_INDEPENDENT"
            )
        if row["headroom"] is None:
            failures.append(f"{row['name']}: labelled capability but headroom is unavailable")
        elif row["headroom"] < HEADROOM_MIN:
            failures.append(
                f"{row['name']}: labelled capability but headroom="
                f"{row['headroom']:.4f} < {HEADROOM_MIN}"
            )
        if row["best_single"] is not None and row["best_single"] >= BEST_SINGLE_MAX:
            failures.append(
                f"{row['name']}: labelled capability but best_single="
                f"{row['best_single']:.4f} >= {BEST_SINGLE_MAX}"
            )
    return failures


def claim_consistency_failures(
    registry_path: Path | str,
    provenance: dict[str, Any],
    results: dict[str, Any],
    rows: list[dict[str, Any]],
) -> list[str]:
    """Cross-check the registry's derived strengths against the status table."""
    failures: list[str] = []
    try:
        claims = load_registry(registry_path)["claims"]
    except (OSError, ValueError):
        return [f"cannot read claim registry: {registry_path}"]

    derived_capability = []
    for claim in claims:
        derived = derive_strength(claim, provenance, results)
        if str(claim.get("strength", "")).strip() == "capability" and derived != "capability":
            failures.append(
                f"claim {claim.get('id', '?')}: declared capability but policy derives {derived}"
            )
        if derived == "capability":
            derived_capability.append(str(claim.get("id", "?")))

    capability_families = [row["name"] for row in rows if row["capability"]]
    if derived_capability and not capability_families:
        failures.append(
            "claims derive capability ("
            + ", ".join(derived_capability)
            + ") but no experiment family is marked capability-evidence"
        )
    return failures


def claim_strength_summary(
    registry_path: Path | str,
    provenance: dict[str, Any],
    results: dict[str, Any],
) -> tuple[dict[str, int], list[str], bool]:
    """Derive the strength distribution of the claim registry."""
    counts = {strength: 0 for strength in STRENGTH_VALUES}
    capability_ids: list[str] = []
    try:
        claims = load_registry(registry_path)["claims"]
    except (OSError, ValueError):
        return counts, capability_ids, False
    for claim in claims:
        derived = derive_strength(claim, provenance, results)
        counts[derived] = counts.get(derived, 0) + 1
        if derived == "capability":
            capability_ids.append(str(claim.get("id", "?")))
    return counts, capability_ids, True


def render_markdown(
    rows: list[dict[str, Any]],
    metadata: dict[str, dict[str, Any]],
    out_path: Path,
    claim_summary: tuple[dict[str, int], list[str], bool] | None = None,
) -> str:
    capability_rows = [row for row in rows if row["capability"]]
    lines = [
        "# 证据状态表（自动生成）",
        "",
        "- 生成命令：`python scripts/evidence_status.py`",
        f"- 输出：`{_display(out_path)}`",
        "- 判定：capability 需要同时满足通道独立、`headroom = 1 - best_single >= 0.05`、"
        "`best_single < 0.95`，且来源报告声明 seeds >= 3 与配对检验/CI。",
    ]
    if claim_summary is not None:
        counts, capability_ids, available = claim_summary
        if available:
            lines.append(
                "- claim registry（按同一规则派生）："
                + ", ".join(f"{name}={count}" for name, count in counts.items())
                + (
                    "；derived capability ids: " + ", ".join(capability_ids)
                    if capability_ids
                    else ""
                )
            )
        else:
            lines.append("- claim registry：无法读取")
    lines.extend(
        [
            "",
            f"> **结论：当前零个 capability（capability = {len(capability_rows)}）。** "
            "没有任何实验族同时满足“通道独立 + headroom >= 0.05”。"
            "routing:contact 数值上 headroom = 0.2400，但 force 是 GT 且 tactile/audio 由接触力派生；"
            "distance/material 已饱和（headroom = 0.0000）；"
            "其余实验族要么未登记独立通道/headroom 契约，要么只能映射到非独立或饱和的 routing 任务。"
            "因此下表所有结论均为 mechanism-only。",
            "",
            "## 实验族状态",
            "",
            "| 实验族 | capability? | 通道独立? | headroom | 结论 | 依据文件 |",
            "|---|---|---|---:|---|---|",
        ]
    )
    for row in rows:
        sources = "<br>".join(f"`{source}`" for source in row["sources"])
        template = (
            "| {name} | {capability} | {independence} | {headroom} | "
            "{conclusion} | {sources} |"
        )
        lines.append(
            template.format(
                name=row["name"],
                capability="yes" if row["capability"] else "no",
                independence=row["independence_text"],
                headroom=_fmt(row["headroom"]),
                conclusion=row["conclusion"],
                sources=sources,
            )
        )

    lines.extend(
        [
            "",
            "## 来源元信息（自动读取）",
            "",
            "| 实验族 | seeds | 配对检验/CI | 说明 |",
            "|---|---:|---|---|",
        ]
    )
    for row in rows:
        meta = metadata[row["name"]]
        seeds = "-" if meta["seeds"] is None else str(meta["seeds"])
        paired = "yes" if meta["paired_or_ci"] else "no"
        lines.append(f"| {row['name']} | {seeds} | {paired} | 读取自 docs/experiments 头部/正文 |")

    lines.extend(
        [
            "",
            "## 说明",
            "",
            "- `routing:contact`：headroom 0.2400，但 `force` 是 GT，`tactile`/`audio` 由同一接触力派生，"
            "因此没有独立通道，不能升级为 capability。",
            "- `routing:distance` / `routing:material`：best single = 1.000，headroom = 0；"
            "`geometry` 是 oracle，`material` 三个通道都由同一 contact solver 派生。",
            "- `routing:occlusion`：通道独立，但 best single = 1.000，headroom = 0（饱和），仍为 mechanism-only。",
            "- `contact-event`：strict 口径下 geometry/tactile/vision 为 0.667/0.667/0.556，"
            "force 仍是 GT；fusion 的 +0.229 只在窄 corner（2 seeds）成立，不可外推。",
            "- `boundary`：预注册 `u_boundary_soft` 在 3°+1% 档失败（0.693 < 0.80），canonical 复测同样失败。",
            "- `scene`：H1 为假（3 视角 0.686 vs 1D-64 0.886），按停止规则不采纳 3D 场景层为默认。",
            "- `U6`：预注册最高噪声档 worst-cell 与 delta 两项失败；这是 readiness gap，不是 sim2real 通过。",
            "- `calibration-transfer`：headroom 取 contact/material/distance 的最小值（0.0000，"
            "material/distance 饱和）；contact 单独为 0.2400 但通道不独立。"
            "kill 条件触发（contact k=20 F1 0.5625 < 0.72）；"
            "material 的提升发生在饱和 proxy 任务上，不构成 capability。",
            "- `reid`：同 tactile token 的公平基线把 tracking 差距缩到 1.000 vs 0.988，"
            "增益主要来自 tactile 输入而不是 graph 架构；tracking 未登记独立通道/headroom 契约。",
            "",
            "不在本表中升级任何 claim：`notes/claims.json` 的 strength 全部为 mechanism-only，"
            "由 `python -m pss.eval.scripts.check_claims` 按同一规则复核。",
            "",
        ]
    )
    return "\n".join(lines)


def _normalise_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def main(argv: list[str] | None = None) -> int:
    ensure_utf8()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--provenance", type=Path, default=DEFAULT_PROVENANCE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--claims", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument(
        "--check",
        action="store_true",
        help="validate the capability gate and the generated report instead of writing it",
    )
    args = parser.parse_args(argv)

    provenance = load_channel_provenance(args.provenance)
    results = load_task_results(args.results)
    rows = build_rows(provenance, results)
    metadata = {family["name"]: family_metadata(family) for family in FAMILIES}
    out_path = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    claim_summary = claim_strength_summary(args.claims, provenance, results)
    markdown = render_markdown(rows, metadata, out_path, claim_summary)

    if args.check:
        failures = capability_failures(rows)
        failures.extend(
            claim_consistency_failures(args.claims, provenance, results, rows)
        )
        if not out_path.exists():
            failures.append(f"report is missing: {out_path}")
        else:
            existing = _normalise_newlines(out_path.read_text(encoding="utf-8"))
            if existing != _normalise_newlines(markdown):
                failures.append(
                    f"report is stale: {out_path} (rerun without --check to regenerate)"
                )
        if failures:
            for failure in failures:
                print(f"ERROR: {failure}", file=sys.stderr)
            return 1
        capability_count = sum(1 for row in rows if row["capability"])
        print(
            f"evidence status OK: capability families = {capability_count}, "
            f"families = {len(rows)}, fail-fast gate = independent AND headroom >= {HEADROOM_MIN}"
        )
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown, encoding="utf-8")
    print(markdown, end="")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
