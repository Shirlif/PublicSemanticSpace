"""System scorecard: the five architecture health checks from §9.

``docs/architecture/PSS-架构评测指标.md`` §9 defines five architecture-level
checks for PSS:

1. entity persistence  — IDF1 / ID retention / duplicate rate
2. memory editability  — edited / old / forgetting / rollback exactness
3. relation composition — relation F1 / consistency violation / relation OOD
4. plan executability  — OOD task success / recovery / safety violation
5. trust and audit     — selective accuracy@coverage / conflict F1 / audit

Two input modes are supported:

* **probe mode** (``--probe <dir>``): read ``probe.json`` written by
  ``pss.eval.system_probe``.  All five dimensions were measured on the same
  controlled episode set, so no cross-protocol stitching is involved.
* **legacy mode** (no ``--probe``): only *read* existing artefacts
  (``scorecards/``, ``reports/claim_gaps/``, ``eval/results/``).  This mode is
  retained for reproducibility of older reports; it is not the default claim
  path.

Every non-null value records the file it came from.  A metric that is absent is
written as ``value: null`` with ``status = "TBD(blocked: ...)"``; no placeholder
numbers are invented.

Usage::

    python -m pss.eval.system_scorecard --probe eval/results/system_probe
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
ENTRY_KEYS = ("name", "value", "unit", "source", "status", "discriminating")
PROBE_NAME = "probe.json"

# Probe keys that fill the scorecard.  Order matches the legacy entry order.
# (probe metric key, scorecard metric name, unit)
_PROBE_METRICS: dict[str, tuple[tuple[str, str, str], ...]] = {
    "entity": (
        ("idf1", "idf1", "fraction"),
        ("id_retention", "id_retention", "fraction"),
        ("duplicate_rate", "duplicate_rate", "fraction"),
    ),
    "memory": (
        ("edited_accuracy_gap", "edited_accuracy_gap", "fraction"),
        ("old_accuracy_gap", "old_accuracy_gap", "fraction"),
        ("forgetting_gap", "forgetting_gap", "fraction"),
        ("rollback_gap", "rollback_gap", "fraction"),
        ("old_fact_query_gap", "old_fact_query_gap", "fraction"),
        ("fact_retention_gap", "fact_retention_gap", "fraction"),
    ),
    "relation": (
        ("relation_f1", "relation_f1", "fraction"),
        (
            "consistency_violation_rate",
            "consistency_violation_rate",
            "fraction",
        ),
        ("relation_ood_success", "relation_ood_success", "fraction"),
    ),
    "planning": (
        ("ood_solvable_success", "ood_solvable_success", "fraction"),
        ("recovery_given_detour", "recovery_given_detour", "fraction"),
        ("unsolvable_detected", "unsolvable_detected", "fraction"),
        ("safety_violation_rate", "safety_violation_rate", "fraction"),
    ),
    "trust": (
        ("selective_accuracy", "selective_accuracy", "fraction"),
        ("selective_coverage", "selective_coverage", "fraction"),
        ("conflict_f1", "conflict_f1", "fraction"),
        ("audit_completeness", "audit_completeness", "fraction"),
    ),
}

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


def _entry(
    name: str,
    value: Any,
    unit: str,
    source: str,
    status: str = "ok",
    discriminating: bool | None = None,
) -> dict:
    return {
        "name": name,
        "value": value,
        "unit": unit,
        "source": source,
        "status": status,
        "discriminating": discriminating,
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


# ── probe mode ─────────────────────────────────────────────────────────────


def _probe_file(probe: str | Path) -> Path:
    path = Path(probe)
    return path / PROBE_NAME if path.is_dir() else path


def dimensions_without_discriminating(payload: dict) -> list[str]:
    """Dimensions whose reported metrics contain no ``discriminating`` entry.

    Only probe-mode payloads carry boolean ``discriminating`` flags.  Legacy
    mode has no such information (the flags are ``None``), so the gate is not
    applied there.  A dimension with no metrics at all counts as failing.
    """
    failing: list[str] = []
    for dim in DIMENSIONS:
        metrics = payload["dimensions"].get(dim) or []
        if not any(metric.get("discriminating") is True for metric in metrics):
            failing.append(dim)
    return failing


def _probe_metric(
    doc: dict,
    dim: str,
    key: str,
    name: str,
    unit: str,
    probe_label: str,
) -> dict:
    entry = (doc.get("dimensions") or {}).get(dim, {}).get(key)
    if not isinstance(entry, dict) or entry.get("mean") is None:
        reason = (
            f"probe metric dimensions.{dim}.{key} missing or null in "
            f"{probe_label}"
        )
        return _tbd(name, unit, probe_label, reason)
    point = entry.get("source") or {}
    code = point.get("code") if isinstance(point, dict) else None
    source = f"{probe_label}#dimensions/{dim}/{key}"
    if code:
        source = f"{source} ({code})"
    discriminating = bool(entry.get("discriminating", True))
    status = "ok" if discriminating else "non-discriminating"
    return _entry(
        name,
        float(entry["mean"]),
        unit,
        source,
        status,
        discriminating=discriminating,
    )


def build_scorecard_from_probe(
    probe: str | Path,
) -> tuple[dict, list[Path]]:
    """Build the scorecard exclusively from a probe result.

    Raises ``FileNotFoundError`` when the probe result is absent: a missing
    probe should fail loudly rather than silently fall back to old artefacts.
    """
    path = _probe_file(probe)
    if not path.is_file():
        raise FileNotFoundError(f"probe result not found: {path.resolve()}")
    doc = json.loads(path.read_text(encoding="utf-8"))
    probe_label = str(path.as_posix())
    dimensions = {
        dim: [
            _probe_metric(doc, dim, key, name, unit, probe_label)
            for key, name, unit in _PROBE_METRICS[dim]
        ]
        for dim in DIMENSIONS
    }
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
    sources: list[str] = []
    for dim in DIMENSIONS:
        for metric in dimensions[dim]:
            if metric["source"] not in sources:
                sources.append(metric["source"])
    protocol = doc.get("protocol") or {}
    probe_dimensions = doc.get("dimensions") or {}
    planning_probe = probe_dimensions.get("planning") or {}

    def _probe_mean(key: str) -> float | None:
        entry = planning_probe.get(key)
        if not isinstance(entry, dict):
            return None
        value = entry.get("mean")
        return None if value is None else float(value)

    def _probe_count(key: str) -> tuple[int | None, int | None]:
        entry = planning_probe.get(key)
        if not isinstance(entry, dict):
            return None, None
        value = entry.get("value")
        total = entry.get("n_total")
        return (
            None if value is None else int(value),
            None if total is None else int(total),
        )

    ood_solvable_n, ood_total_n = _probe_count("ood_solvable_n")
    ood_unsolvable_n, _ = _probe_count("ood_unsolvable_n")
    recovery_detour_n, _ = _probe_count("recovery_detour_n")
    planning_notes = {
        "ood_raw_success": _probe_mean("ood_task_success"),
        "ood_solvable_success": _probe_mean("ood_solvable_success"),
        "ood_solvable_n": ood_solvable_n,
        "ood_unsolvable_n": ood_unsolvable_n,
        "ood_total_n": ood_total_n,
        "unsolvable_detected": _probe_mean("unsolvable_detected"),
        "recovery_raw": _probe_mean("recovery_rate"),
        "recovery_given_detour": _probe_mean("recovery_given_detour"),
        "recovery_detour_n": recovery_detour_n,
    }

    scorecard_names = {
        dim: {name for _key, name, _unit in _PROBE_METRICS[dim]}
        for dim in DIMENSIONS
    }
    non_discriminating = [
        item
        for item in (doc.get("non_discriminating") or [])
        if item.get("name") in scorecard_names.get(item.get("dimension"), set())
    ]
    if not non_discriminating:
        # Older probe files may not carry the key; derive it from the entries.
        non_discriminating = [
            {
                "dimension": dim,
                "name": metric["name"],
                "reason": "probe marked the metric non-discriminating",
            }
            for dim in DIMENSIONS
            for metric in dimensions[dim]
            if metric["status"] == "non-discriminating"
        ]
    payload = {
        "schema": SCHEMA,
        "mode": "probe",
        "arm": doc.get("arm", "realistic"),
        "probe": probe_label,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "definition": DEFINITION,
        "protocol": protocol,
        "claim_scope": protocol.get("claim_scope"),
        "arms": doc.get("arms") or {},
        "planning_notes": planning_notes,
        "dimensions": dimensions,
        "non_discriminating": non_discriminating,
        "tbd": tbd,
        "counts": counts,
        "sources": sources,
        "caveats": _PROBE_CAVEATS,
    }
    return payload, [path.resolve()]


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

_PROBE_CAVEATS = (
    "五维指标默认取 realistic 臂（非 oracle tracker），全部来自同一次探针运行"
    "（同一批 synthetic episode 与 seeds），不存在跨协议拼接。",
    "entity：6 物体 / 60 帧 / 20–34 帧遮挡 2 个并移动；外观随 seed 改变，"
    "被遮挡的两个物体是 look-alike，重现依赖 re-id。identity oracle 臂给出上界，"
    "旧的 tier='oracle' tracker 单独报告且不保证是上界。",
    "relation：GT 由探针本地精确几何从原始 GT 位置计算；预测取 "
    "`runtime.state.relations`。OOD 是训练区域之外的摆放集合。",
    "memory：维度值是 `full - no_memory` 的配对差（`pss.runtime.variants` 的 "
    "`no_memory` 会丢弃未观测 track）；facts 写在遮挡前的 runtime 实体上，"
    "遮挡后在新实体上查询，因此能看出实体记忆是否保留。不读取 "
    "`scorecards/S6.json`。",
    "planning：`ood_solvable_success` 只在有解布局上算成功率（action horizon="
    "5，布局可解性由连通性判定、与 A* 无关），无解布局由 "
    "`unsolvable_detected` 单列；`recovery_given_detour` 只在存在绕行时计算。"
    "raw success/recovery 保留在 probe.json。safety_violation_rate 在 A* 合法"
    "动作下恒为 0，标为 non-discriminating。",
    "trust：conflict F1 使用注入时独立记录的 GT，服务会漏检 in_front_of/behind "
    "冲突；selective accuracy/coverage 来自同一决策集。",
    "标为 `non-discriminating` 的指标在 seeds/tracker 臂/负对照之间没有变化，"
    "不能当作有效测量。",
    "claim scope：mechanism measurement on a controlled probe; not a SOTA claim。",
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
    ]
    if payload.get("mode") == "probe":
        lines.append(f"- mode: `probe`（source: `{payload.get('probe')}`）")
        lines.append(f"- arm: `{payload.get('arm', 'realistic')}`")
        if payload.get("claim_scope"):
            lines.append(f"- claim scope: **{payload['claim_scope']}**")
        protocol = payload.get("protocol") or {}
        if protocol.get("seeds"):
            lines.append(
                f"- seeds: {protocol['seeds']}；episodes/seed: "
                f"{protocol.get('n_episodes')}；frames: {protocol.get('frames')}"
            )
    lines.extend(
        [
            "",
            "每个非空值都记录来源文件；缺失指标为 `null` 并在文末列出阻塞原因与复现命令。",
            "",
        ]
    )
    for dim in DIMENSIONS:
        metrics = payload["dimensions"][dim]
        counts = payload["counts"][dim]
        lines.extend(
            [
                f"## {dim}（filled={counts['filled']}, TBD={counts['tbd']}）",
                "",
                "| name | value | unit | status | discriminating | source |",
                "|---|---|---|---|---|---|",
            ]
        )
        for m in metrics:
            flag = (
                "—"
                if m.get("discriminating") is None
                else ("yes" if m["discriminating"] else "**no**")
            )
            lines.append(
                f"| `{m['name']}` | {_fmt(m['value'])} | {m['unit']} | "
                f"{m['status']} | {flag} | `{m['source']}` |"
            )
        lines.append("")

    if payload.get("mode") == "probe" and payload.get("planning_notes"):
        notes = payload["planning_notes"]
        lines.extend(["## planning 口径", ""])
        lines.append(
            "- `ood_solvable_success`：只在存在解的布局上计算；"
            f"raw success incl. unsolvable layouts = "
            f"{_fmt(notes.get('ood_raw_success'))} "
            f"(n_solvable={notes.get('ood_solvable_n')}/"
            f"{notes.get('ood_total_n')})；无解布局单列于 "
            f"`unsolvable_detected`="
            f"{_fmt(notes.get('unsolvable_detected'))} "
            f"(n_unsolvable={notes.get('ood_unsolvable_n')})。"
        )
        lines.append(
            "- `recovery_given_detour`：只在存在绕行的注入场景上计算；"
            f"raw recovery incl. no-detour = {_fmt(notes.get('recovery_raw'))} "
            f"(n_detour={notes.get('recovery_detour_n')})。"
        )
        lines.append("")

    if payload.get("mode") == "probe":
        lines.extend(["## 不具区分度的指标", ""])
        non_discriminating = payload.get("non_discriminating") or []
        if not non_discriminating:
            lines.append("无。")
        else:
            for item in non_discriminating:
                lines.append(
                    f"- `{item['dimension']}.{item['name']}`：{item['reason']}"
                )
        lines.append("")

    lines.extend(["## 口径与注意事项", ""])
    lines.extend(f"- {c}" for c in payload.get("caveats", _CAVEATS))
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
            if payload.get("mode") == "probe":
                missing = "探针未产出该指标；检查 probe.json 对应条目及对应 _run_* 实现。"
                command = (
                    "python -m pss.eval.system_probe --seeds 0 1 2 "
                    "--out eval/results/system_probe"
                )
            else:
                missing, command = _TBD_REMEDIES.get(
                    item["name"],
                    (
                        "该指标尚未产出。",
                        "需要先实现对应评测并写入已扫描的产物目录。",
                    ),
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


def write_scorecard(
    out_dir: str | Path,
    root: str | Path | None = None,
    probe: str | Path | None = None,
) -> Path:
    """Write ``scorecard.json``, ``scorecard.md`` and ``manifest.json``.

    When ``probe`` is given the scorecard is built from that probe result and
    never falls back to ``scorecards/``.
    """
    if probe is not None:
        payload, inputs = build_scorecard_from_probe(probe)
        repo = REPO_ROOT
    else:
        repo = Path(root) if root is not None else REPO_ROOT
        payload, inputs = build_scorecard(repo)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "scorecard.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out / "scorecard.md").write_text(render_markdown(payload), encoding="utf-8")
    config: dict[str, Any] = {"definition": DEFINITION, "dimensions": list(DIMENSIONS)}
    if probe is not None:
        config["mode"] = "probe"
        config["probe"] = str(probe)
    write_manifest(
        out,
        config=config,
        inputs=inputs,
        extra={
            "schema": SCHEMA,
            "mode": payload.get("mode", "legacy"),
            "counts": payload["counts"],
        },
        cwd=repo,
    )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", default="eval/results/system_scorecard", help="output directory"
    )
    parser.add_argument(
        "--probe",
        default=None,
        help="build from a pss.eval.system_probe result (dir or probe.json)",
    )
    parser.add_argument(
        "--allow-non-discriminating",
        action="store_true",
        help=(
            "exit 0 even when a dimension has no discriminating metric; "
            "without this flag that condition fails the run"
        ),
    )
    args = parser.parse_args(argv)
    out = write_scorecard(args.out, probe=args.probe)
    payload = (
        build_scorecard_from_probe(args.probe)[0]
        if args.probe
        else build_scorecard()[0]
    )
    print(f"wrote {out / 'scorecard.json'}")
    if payload.get("mode") == "probe":
        print(f"  source: {payload['probe']}")
    for dim in DIMENSIONS:
        c = payload["counts"][dim]
        print(f"  {dim}: filled={c['filled']} tbd={c['tbd']}")
    print(f"  TBD total: {len(payload['tbd'])}")

    if payload.get("mode") == "probe":
        failing = dimensions_without_discriminating(payload)
        for dim in failing:
            print(f"  non-discriminating dimension: {dim}")
        if failing:
            if args.allow_non_discriminating:
                print(
                    "  allowed by --allow-non-discriminating: "
                    + ", ".join(failing)
                )
            else:
                print(
                    "ERROR: every architecture dimension must have at least "
                    "one discriminating metric; failing dimensions: "
                    + ", ".join(failing)
                    + " (pass --allow-non-discriminating to override)"
                )
                return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DIMENSIONS",
    "ENTRY_KEYS",
    "build_scorecard",
    "build_scorecard_from_probe",
    "dimensions_without_discriminating",
    "render_markdown",
    "write_scorecard",
]
