"""System scorecard: the five architecture health checks from §9.

``docs/architecture/PSS-架构评测指标.md`` §9 defines five architecture-level
checks for PSS:

1. entity persistence  — IDF1 / ID retention / duplicate rate
2. memory editability  — edited / old / forgetting / rollback exactness
3. relation composition — relation F1 / consistency violation / relation OOD
4. plan executability  — OOD task success / recovery / safety violation
5. trust and audit     — selective accuracy@coverage / conflict F1 / audit

This module only *reads* existing artefacts (``scorecards/``,
``reports/claim_gaps/``, ``eval/results/``).  Every non-null value records the
file it came from.  A metric that is absent is written as ``value: null`` with
``status = "TBD(blocked: ...)"``; no placeholder numbers are invented.

Usage::

    python -m pss.eval.system_scorecard --out eval/results/system_scorecard
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pss.eval.manifest import write_manifest

SCHEMA = "pss_system_scorecard_v1"
DEFINITION = "docs/architecture/PSS-架构评测指标.md §9"
DIMENSIONS = ("entity", "memory", "relation", "planning", "trust")
ENTRY_KEYS = ("name", "value", "unit", "source", "status")

REPO_ROOT = Path(__file__).resolve().parents[2]

_MISSING = object()


class _Artifacts:
    """Load JSON artefacts once and remember which files were actually read."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.inputs: list[Path] = []
        self._cache: dict[str, Any] = {}

    def load(self, rel: str) -> Any:
        if rel in self._cache:
            return self._cache[rel]
        path = self.root / rel
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            self.inputs.append(path.resolve())
        else:
            data = None
        self._cache[rel] = data
        return data


def _dig(doc: Any, *keys: str | int) -> Any:
    current = doc
    for key in keys:
        if isinstance(current, dict):
            if key not in current:
                return _MISSING
            current = current[key]
        elif isinstance(current, list):
            try:
                index = int(key)
            except (TypeError, ValueError):
                return _MISSING
            if index < 0 or index >= len(current):
                return _MISSING
            current = current[index]
        else:
            return _MISSING
    return current


def _entry(name: str, value: Any, unit: str, source: str, status: str = "ok") -> dict:
    return {
        "name": name,
        "value": value,
        "unit": unit,
        "source": source,
        "status": status,
    }


def _tbd(name: str, unit: str, source: str, reason: str) -> dict:
    return _entry(name, None, unit, source, f"TBD(blocked: {reason})")


def _metric(
    art: _Artifacts,
    rel: str,
    keys: tuple[str, ...],
    name: str,
    unit: str,
) -> dict:
    doc = art.load(rel)
    if doc is None:
        return _tbd(name, unit, rel, f"{rel} not found")
    value = _dig(doc, *keys)
    if value is _MISSING or value is None:
        return _tbd(name, unit, rel, f"{'.'.join(keys)} missing or null in {rel}")
    if isinstance(value, bool):
        value = float(value)
    return _entry(name, value, unit, rel)


# ── dimension 1: entity persistence ──────────────────────────────────────────


def _entity(art: _Artifacts) -> list[dict]:
    rel = "scorecards/S2_real.json"
    return [
        _metric(art, rel, ("metrics", "idf1", "mean"), "idf1", "fraction"),
        _metric(
            art, rel, ("metrics", "id_retention", "mean"), "id_retention", "fraction"
        ),
        _metric(
            art, rel, ("metrics", "duplicate_rate", "mean"), "duplicate_rate", "fraction"
        ),
    ]


# ── dimension 2: memory editability ─────────────────────────────────────────


def _memory(art: _Artifacts) -> list[dict]:
    rel = "scorecards/S6.json"
    return [
        _metric(art, rel, ("edited_accuracy",), "edited_accuracy", "fraction"),
        # S6 calls this "old_forgetting": the share of old facts still correct.
        _metric(art, rel, ("old_forgetting",), "old_accuracy", "fraction"),
        _metric(art, rel, ("forgetting_rate",), "forgetting_rate", "fraction"),
        _metric(art, rel, ("rollback_exactness",), "rollback_exactness", "fraction"),
    ]


# ── dimension 3: relation composition ───────────────────────────────────────


def _relation(art: _Artifacts) -> list[dict]:
    rel = "scorecards/s3_relations_ood_relations.json"
    metrics = [_metric(art, rel, ("macro_f1",), "relation_f1", "fraction")]

    consistency = _metric(
        art,
        rel,
        ("episodes", 0, "pred_consistency_rate"),
        "consistency_violation_rate",
        "fraction",
    )
    if consistency["value"] is None:
        doc = art.load(rel)
        violations = _dig(doc, "pred_consistency_violations")
        triples = _dig(doc, "episodes", 0, "gt_relation_triples")
        if violations is not None and triples:
            consistency = _entry(
                "consistency_violation_rate",
                float(violations) / float(triples),
                "fraction",
                rel,
            )
    metrics.append(consistency)

    # Relation OOD: P5b composition OOD at full region coverage (size 5/5).
    metrics.append(
        _metric(
            art,
            "eval/results/relation_coverage/coverage.json",
            ("summary", "5", "ood_success", "mean"),
            "relation_ood_success",
            "fraction",
        )
    )
    return metrics


# ── dimension 4: plan executability ─────────────────────────────────────────


def _planning(art: _Artifacts) -> list[dict]:
    ood_rel = "eval/results/pss_vs_transformer/p5b_closed_loop.json"
    doc = art.load(ood_rel)
    if doc is None:
        ood = _tbd("ood_task_success", "fraction", ood_rel, f"{ood_rel} not found")
    else:
        raw = _dig(doc, "pss", "ood_success")
        value = None
        if isinstance(raw, (list, tuple)) and raw:
            value = raw[0]
        elif isinstance(raw, dict):
            value = raw.get("mean")
        if value is None:
            ood = _tbd(
                "ood_task_success",
                "fraction",
                ood_rel,
                f"pss.ood_success missing in {ood_rel}",
            )
        else:
            ood = _entry("ood_task_success", value, "fraction", ood_rel)

    # Recovery: S5 exists but is explicitly a scripted suction baseline.
    recovery_rel = "scorecards/S5.json"
    s5 = art.load(recovery_rel)
    if s5 is None:
        recovery = _tbd(
            "recovery_rate", "fraction", recovery_rel, f"{recovery_rel} not found"
        )
    else:
        note = s5.get("note") or "scripted baseline"
        recovery = _tbd(
            "recovery_rate",
            "fraction",
            recovery_rel,
            (
                "only scorecards/S5.json reports recovery, but scripted_baseline="
                f"{s5.get('scripted_baseline')} and note={note!r}; "
                "no PSS recovery run exists under scorecards/, "
                "reports/claim_gaps/ or eval/results/"
            ),
        )

    # Safety: no safety_violation field exists; p5b's "invalid" is not safety.
    safety = _tbd(
        "safety_violation_rate",
        "fraction",
        ood_rel,
        (
            "no safety_violation field in scorecards/, reports/claim_gaps/ or "
            "eval/results/; p5b records an invalid-action rate, which is not a "
            "safety metric"
        ),
    )
    return [ood, recovery, safety]


# ── dimension 5: trust and audit ────────────────────────────────────────────


def _trust(art: _Artifacts) -> list[dict]:
    boundary_rel = "eval/results/boundary_bench/boundary_bench.json"
    doc = art.load(boundary_rel)
    if doc is None:
        selective = _tbd(
            "selective_accuracy", "fraction", boundary_rel, f"{boundary_rel} not found"
        )
        coverage = _tbd(
            "selective_coverage", "fraction", boundary_rel, f"{boundary_rel} not found"
        )
    else:
        rows = [
            row
            for row in doc.get("calibration", [])
            if isinstance(row, dict) and row.get("abstain_selective_acc") is not None
        ]
        if not rows:
            selective = _tbd(
                "selective_accuracy",
                "fraction",
                boundary_rel,
                f"calibration[].abstain_selective_acc missing in {boundary_rel}",
            )
            coverage = _tbd(
                "selective_coverage",
                "fraction",
                boundary_rel,
                f"calibration[].abstain_selective_coverage missing in {boundary_rel}",
            )
        else:
            selective = _entry(
                "selective_accuracy",
                sum(float(r["abstain_selective_acc"]) for r in rows) / len(rows),
                "fraction",
                boundary_rel,
            )
            cov_values = [
                float(r["abstain_selective_coverage"])
                for r in rows
                if r.get("abstain_selective_coverage") is not None
            ]
            coverage = (
                _entry(
                    "selective_coverage",
                    sum(cov_values) / len(cov_values),
                    "fraction",
                    boundary_rel,
                )
                if cov_values
                else _tbd(
                    "selective_coverage",
                    "fraction",
                    boundary_rel,
                    f"calibration[].abstain_selective_coverage missing in {boundary_rel}",
                )
            )

    # Conflict F1: S7 records it as null and explains why.
    conflict_rel = "scorecards/S7.json"
    s7 = art.load(conflict_rel)
    if s7 is None:
        conflict = _tbd(
            "conflict_f1", "fraction", conflict_rel, f"{conflict_rel} not found"
        )
    elif s7.get("conflict_f1") is not None:
        conflict = _entry("conflict_f1", s7["conflict_f1"], "fraction", conflict_rel)
    else:
        note = s7.get("note") or "requires PSS uncertainty traces"
        conflict = _tbd(
            "conflict_f1",
            "fraction",
            conflict_rel,
            f"scorecards/S7.json sets conflict_f1=null; note={note!r}",
        )

    audit = _metric(
        art,
        "eval/results/upper_bound/u5_fixed/audit_completeness.json",
        ("primary", "audit_completeness"),
        "audit_completeness",
        "fraction",
    )
    return [selective, coverage, conflict, audit]


_BUILDERS = {
    "entity": _entity,
    "memory": _memory,
    "relation": _relation,
    "planning": _planning,
    "trust": _trust,
}


def build_scorecard(root: str | Path | None = None) -> tuple[dict, list[Path]]:
    """Return ``(payload, inputs)`` without writing anything."""
    art = _Artifacts(Path(root) if root is not None else REPO_ROOT)
    dimensions = {name: _BUILDERS[name](art) for name in DIMENSIONS}
    tbd = [
        {"dimension": dim, "name": m["name"], "status": m["status"]}
        for dim in DIMENSIONS
        for m in dimensions[dim]
        if m["value"] is None
    ]
    counts = {
        dim: {
            "filled": sum(m["value"] is not None for m in metrics),
            "tbd": sum(m["value"] is None for m in metrics),
        }
        for dim, metrics in dimensions.items()
    }
    sources = []
    for dim in DIMENSIONS:
        for metric in dimensions[dim]:
            if metric["source"] not in sources:
                sources.append(metric["source"])
    payload = {
        "schema": SCHEMA,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "definition": DEFINITION,
        "dimensions": dimensions,
        "tbd": tbd,
        "counts": counts,
        "sources": sources,
    }
    return payload, list(art.inputs)


# ── rendering ───────────────────────────────────────────────────────────────

_TBD_REMEDIES = {
    "recovery_rate": (
        "PSS 在故障注入下的恢复率。现有 S5 只是 scripted suction 基线，"
        "不能当作默认运行时恢复率。",
        "python scripts/score_s4_s5.py --out scorecards  # 复现现有脚本基线；"
        "PSS recovery 需要新增运行时故障注入评测后再写入 scorecards/",
    ),
    "safety_violation_rate": (
        "带 safety_violation 标注的规划执行评测。p5b 的 invalid-action 率"
        "不是安全违规。",
        "python -m pss.eval.scripts.run_version_b_composition "
        "--out eval/results/version_b  # 产出 invalid-action；"
        "safety 还需在 trace 中增加违规标注",
    ),
    "conflict_f1": (
        "PSS uncertainty trace 上的冲突 F1。S7/calibration 目前把该字段固定为 None。",
        "python -m pss.eval.scripts.run_runtime  # 生成 conflict_flagged trace；"
        "随后需补 F1 聚合（pss/metrics/calibration.py 仍返回 None）",
    ),
}

_CAVEATS = (
    "entity：`scorecards/S2_real.json` 是单个 dev episode（frozen-real detector），"
    "只能当 smoke 估计，不能外推。",
    "memory：`scorecards/S6.json` 是 dev S6 session 且用 oracle detections，"
    "`edited_samples` 很小。",
    "relation：F1/consistency 来自 `s3_relations_ood` 单 episode；relation OOD 是 "
    "P5b 组合 OOD 在满区域覆盖（5/5）下的成功率。",
    "planning：OOD success 是 P5b closed-loop 的 PSS arm（5 seeds），"
    "不是默认 runtime 通过故障注入 harness 的结果。",
    "trust：selective accuracy/coverage 来自 CLEVR boundary benchmark（3 seeds）；"
    "audit completeness 来自 `upper_bound/u5_fixed`。",
)


def _fmt(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return f"{float(value):.6g}"
    return str(value)


def render_markdown(payload: dict) -> str:
    lines = [
        "# PSS 默认系统记分卡",
        "",
        f"- generated (UTC): `{payload['generated_utc']}`",
        f"- definition: `{payload['definition']}`",
        f"- schema: `{payload['schema']}`",
        "",
        "每个非空值都记录来源文件；缺失指标为 `null` 并在文末列出阻塞原因与复现命令。",
        "",
    ]
    for dim in DIMENSIONS:
        metrics = payload["dimensions"][dim]
        counts = payload["counts"][dim]
        lines.extend(
            [
                f"## {dim}（filled={counts['filled']}, TBD={counts['tbd']}）",
                "",
                "| name | value | unit | status | source |",
                "|---|---|---|---|---|",
            ]
        )
        for m in metrics:
            lines.append(
                f"| `{m['name']}` | {_fmt(m['value'])} | {m['unit']} | "
                f"{m['status']} | `{m['source']}` |"
            )
        lines.append("")

    lines.extend(["## 口径与注意事项", ""])
    lines.extend(f"- {c}" for c in _CAVEATS)
    lines.append("")

    lines.extend(["## TBD：缺什么、要跑什么命令", ""])
    if not payload["tbd"]:
        lines.append("无。")
    else:
        for item in payload["tbd"]:
            metric = next(
                m
                for m in payload["dimensions"][item["dimension"]]
                if m["name"] == item["name"]
            )
            missing, command = _TBD_REMEDIES.get(
                item["name"],
                ("该指标尚未产出。", "需要先实现对应评测并写入已扫描的产物目录。"),
            )
            lines.extend(
                [
                    f"### {item['dimension']}.{item['name']}",
                    "",
                    f"- status: `{metric['status']}`",
                    f"- 缺什么：{missing}",
                    f"- 要跑什么：`{command}`",
                    "",
                ]
            )
    return "\n".join(lines).rstrip() + "\n"


def write_scorecard(out_dir: str | Path, root: str | Path | None = None) -> Path:
    """Write ``scorecard.json``, ``scorecard.md`` and ``manifest.json``."""
    repo = Path(root) if root is not None else REPO_ROOT
    payload, inputs = build_scorecard(repo)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "scorecard.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out / "scorecard.md").write_text(render_markdown(payload), encoding="utf-8")
    write_manifest(
        out,
        config={"definition": DEFINITION, "dimensions": list(DIMENSIONS)},
        inputs=inputs,
        extra={"schema": SCHEMA, "counts": payload["counts"]},
        cwd=repo,
    )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", default="eval/results/system_scorecard", help="output directory"
    )
    args = parser.parse_args(argv)
    out = write_scorecard(args.out)
    payload, _ = build_scorecard()
    print(f"wrote {out / 'scorecard.json'}")
    for dim in DIMENSIONS:
        c = payload["counts"][dim]
        print(f"  {dim}: filled={c['filled']} tbd={c['tbd']}")
    print(f"  TBD total: {len(payload['tbd'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DIMENSIONS",
    "ENTRY_KEYS",
    "build_scorecard",
    "render_markdown",
    "write_scorecard",
]
