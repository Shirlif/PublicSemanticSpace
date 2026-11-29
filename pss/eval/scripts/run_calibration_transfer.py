"""Run the pre-registered I1 cross-task calibration transfer experiment.

Example
-------
python -m pss.eval.scripts.run_calibration_transfer \
  --rows eval/results/task_routing/rows.json \
  --out eval/results/calibration_transfer

The runner reuses the cached ``rows.json`` from the task-routing benchmark.  It
fits every arm on train/cal only, evaluates the test split once, and writes
``results.json``, ``report.md`` and ``manifest.json``.  The bars and verdict
logic live in :mod:`pss.eval.calibration_transfer_preregistration`, written
before this run.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from pss._console import ensure_utf8
from pss.eval.calibration_transfer_preregistration import (
    BARS,
    BOOTSTRAP,
    HIERARCHY,
    KILL,
    KILL_K,
    K_VALUES,
    MEASUREMENT_SCOPE,
    PREREGISTERED_AT_UTC,
    PREREGISTERED_BEFORE_RUN,
    PRIMARY_K,
    PRIMARY_TASKS,
    TASKS,
    calibration_transfer_decision,
)
from pss.eval.manifest import write_manifest
from pss.routing.calibration_transfer import (
    _auc,
    _clean_logits,
    fit_calibration_transfer,
    fit_no_audio_diagnostic,
    fit_channel_calibration,
    sample_labeled_frames,
)
from pss.routing.gate import FrameRow, _logit, binary_metrics
from pss.routing.model import task_spec

REPO_ROOT = Path(__file__).resolve().parents[2]

PAIRS: tuple[tuple[str, str], ...] = (
    ("hier_shrink_k0", "pooled"),
    ("hier_shrink_k5", "pooled"),
    ("hier_shrink_k10", "pooled"),
    ("hier_shrink_k20", "pooled"),
    ("quantile_k0", "pooled"),
    ("hier_shrink_k10", "per_task"),
    ("hier_shrink_k20", "per_task"),
)

#: Audit trail.  The first run applied the k=0 quantile map before the k>0 MAP
#: intercept refit.  The source support for material tactile/audio is a
#: different operating regime (mostly-off vs always-on), so the map collapsed
#: the informative target scores.  I1 names quantile alignment as the *k=0
#: degeneration*; the corrected implementation uses raw target logits at k>0.
#: No bar, hyper-parameter, arm or decision rule was changed.
PROTOCOL_CORRECTIONS: tuple[dict, ...] = (
    {
        "id": "k_gt_0_no_quantile_alignment",
        "first_run_artifact": "results_first_run_always_aligned.json",
        "issue": (
            "k>0 MAP intercept was fitted after the k=0 quantile map, which "
            "collapses scores outside the source support."
        ),
        "fix": (
            "k=0 keeps quantile alignment; k>0 applies the shared slope to raw "
            "target logits and fits the MAP intercept on labelled frames."
        ),
    },
)


# ---------------------------------------------------------------------------
# loading and JSON helpers


def _arr(values) -> np.ndarray:
    return np.asarray([np.nan if v is None else float(v) for v in values],
                      dtype=np.float64)


def _dict_to_row(d: dict) -> FrameRow:
    return FrameRow(
        task=d["task"],
        scenario_id=d["scenario_id"],
        pair=tuple(d["pair"]),
        split=d["split"],
        times=_arr(d["times"]),
        y=_arr(d["y"]),
        scores={c: _arr(v) for c, v in d["scores"].items()},
        rel_known={c: _arr(v) for c, v in d["rel_known"].items()},
        rel_online={c: _arr(v) for c, v in d["rel_online"].items()},
        available=tuple(d["available"]),
        metadata=d.get("metadata", {}),
    )


def load_rows(path: str | Path) -> tuple[list[FrameRow], dict]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = [_dict_to_row(d) for d in payload["rows"]]
    return rows, payload


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


# ---------------------------------------------------------------------------
# data slicing


def _task_rows(rows: list[FrameRow], task: str) -> list[FrameRow]:
    return [r for r in rows if r.task == task]


def _split(rows: list[FrameRow], name: str) -> list[FrameRow]:
    return [r for r in rows if r.split == name]


def _usable(rows: list[FrameRow], task: str) -> list[FrameRow]:
    channels = set(task_spec(task).available)
    return [r for r in rows if any(c in r.scores for c in channels)]


def _slices(rows: list[FrameRow], task: str) -> dict:
    target = _task_rows(rows, task)
    source = [r for r in rows if r.task != task]
    return {
        "source_train": _usable(_split(source, "train"), task),
        "source_cal": _usable(_split(source, "cal"), task),
        "target_train": _usable(_split(target, "train"), task),
        "target_cal": _usable(_split(target, "cal"), task),
        "target_test": _usable(_split(target, "test"), task),
    }


# ---------------------------------------------------------------------------
# fitting


def _fit_arm(task: str, sl: dict, arm: str, k: int = 0, **kwargs) -> object:
    return fit_calibration_transfer(
        task,
        sl["source_train"],
        sl["source_cal"],
        sl["target_train"],
        sl["target_cal"],
        arm=arm,
        k=k,
        hierarchy=HIERARCHY,
        **kwargs,
    )


def run_task(task: str, rows: list[FrameRow], *, resamples: int, seed: int) -> dict:
    sl = _slices(rows, task)
    test = sl["target_test"]
    fits = {}
    metrics = {}

    per_task = _fit_arm(task, sl, "per_task")
    pooled = _fit_arm(task, sl, "pooled")
    quantile = _fit_arm(task, sl, "quantile_k0")
    fits["per_task"] = per_task
    fits["pooled"] = pooled
    fits["quantile_k0"] = quantile
    metrics["per_task"] = per_task.evaluate(test)
    metrics["pooled"] = pooled.evaluate(test)
    metrics["quantile_k0"] = quantile.evaluate(test)

    hier_metrics: dict[str, dict] = {}
    for k in K_VALUES:
        fit = _fit_arm(task, sl, "hier_shrink", k=k, seed=seed)
        fits[f"hier_shrink_k{k}"] = fit
        hier_metrics[str(k)] = fit.evaluate(test)

    arm_metrics = {
        "per_task": metrics["per_task"],
        "pooled": metrics["pooled"],
        "quantile_k0": metrics["quantile_k0"],
        **{f"hier_shrink_k{k}": hier_metrics[str(k)] for k in K_VALUES},
    }

    boot = _bootstrap_arms(
        {name: fit.predict_by_scenario(test) for name, fit in fits.items()},
        {name: float(fit.threshold) for name, fit in fits.items()},
        resamples=resamples,
        seed=seed,
    )

    diagnostics = _diagnostics(task, sl, fits, arm_metrics, seed=seed)

    return {
        "task": task,
        "n": {
            "source_train": len(sl["source_train"]),
            "source_cal": len(sl["source_cal"]),
            "target_train": len(sl["target_train"]),
            "target_cal": len(sl["target_cal"]),
            "target_test": len(sl["target_test"]),
        },
        "per_task": metrics["per_task"],
        "arms": {
            "pooled": metrics["pooled"],
            "hier_shrink": hier_metrics,
            "quantile_k0": {"0": metrics["quantile_k0"]},
        },
        "arm_metrics": arm_metrics,
        "fits": {name: fit.as_dict() for name, fit in fits.items()},
        "bootstrap": boot,
        "diagnostics": diagnostics,
    }


# ---------------------------------------------------------------------------
# cluster bootstrap over pair-series


def _f1_from_predictions(parts: list[tuple[np.ndarray, np.ndarray]], threshold: float) -> float | None:
    if not parts:
        return None
    y = np.concatenate([p[0] for p in parts])
    p = np.concatenate([p[1] for p in parts])
    return float(binary_metrics(y, p, threshold=threshold).get("f1") or 0.0)


def _bootstrap_arms(
    preds: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
    thresholds: dict[str, float],
    *,
    resamples: int,
    seed: int,
) -> dict:
    keys = sorted(set.intersection(*(set(v) for v in preds.values()))) if preds else []
    if not keys:
        return {"arms": {}, "comparisons": {}, "n_bootstrap": 0}
    rng = np.random.default_rng(int(seed))
    draws = {name: [] for name in preds}
    for _ in range(int(resamples)):
        sample = rng.choice(keys, size=len(keys), replace=True)
        for name, table in preds.items():
            parts = [table[key] for key in sample]
            draws[name].append(_f1_from_predictions(parts, thresholds[name]))

    arm_stats = {}
    for name, values in draws.items():
        arr = np.asarray([v for v in values if v is not None], dtype=np.float64)
        arm_stats[name] = {
            "mean": float(arr.mean()) if len(arr) else None,
            "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "ci_low": float(np.percentile(arr, 2.5)) if len(arr) else None,
            "ci_high": float(np.percentile(arr, 97.5)) if len(arr) else None,
            "n_bootstrap": int(len(arr)),
        }

    comparisons = {}
    for a, b in PAIRS:
        if a not in draws or b not in draws:
            continue
        va = np.asarray([np.nan if v is None else v for v in draws[a]], dtype=np.float64)
        vb = np.asarray([np.nan if v is None else v for v in draws[b]], dtype=np.float64)
        keep = np.isfinite(va) & np.isfinite(vb)
        delta = va[keep] - vb[keep]
        if len(delta) == 0:
            continue
        lo, hi = np.percentile(delta, [2.5, 97.5])
        comparisons[f"{a}_vs_{b}"] = {
            "delta": float(delta.mean()),
            "ci_low": float(lo),
            "ci_high": float(hi),
            "excludes_zero": bool(lo > 0.0 or hi < 0.0),
            "n_bootstrap": int(len(delta)),
            "f1_a_mean": float(np.mean(va[keep])),
            "f1_b_mean": float(np.mean(vb[keep])),
        }
    return {"arms": arm_stats, "comparisons": comparisons,
            "n_bootstrap": int(resamples), "unit": BOOTSTRAP["unit"]}


# ---------------------------------------------------------------------------
# mechanism diagnostics


def _free_slope_on_k(rows: list[FrameRow], channel: str, k: int, seed: int) -> dict:
    chosen, k_eff = sample_labeled_frames(rows, k, seed=seed)
    scores, labels = [], []
    for item in chosen:
        row = rows[item.row_index]
        if channel not in row.scores:
            continue
        value = float(row.scores[channel][item.frame_index])
        if np.isfinite(value):
            scores.append(value)
            labels.append(item.label)
    if len(scores) < 4:
        return {"k_effective": k_eff, "a": None, "b": None, "n": len(scores)}
    cal = fit_channel_calibration(np.asarray(scores), np.asarray(labels), channel=channel)
    return {"k_effective": k_eff, "a": float(cal.a), "b": float(cal.b),
            "n": len(scores), "n_pos": int(np.sum(np.asarray(labels) >= 0.5))}


def _channel_auc(rows: list[FrameRow], channel: str) -> float | None:
    scores, labels = [], []
    for row in rows:
        if channel not in row.scores:
            continue
        y = np.asarray(row.y, dtype=np.float64)
        s = np.asarray(row.scores[channel], dtype=np.float64)
        keep = np.isfinite(y) & np.isfinite(s)
        labels.append(y[keep])
        scores.append(s[keep])
    if not scores:
        return None
    return _auc(np.concatenate(labels), np.concatenate(scores))


def _diagnostics(task: str, sl: dict, fits: dict, arm_metrics: dict, *, seed: int) -> dict:
    out: dict = {}
    full = fits[f"hier_shrink_k{PRIMARY_K}"]
    out["hier_slopes"] = {c: float(h.slope) for c, h in full.hierarchical.items()}
    out["hier_prior_mean"] = {c: float(h.prior_mean) for c, h in full.hierarchical.items()}
    out["hier_prior_sd"] = {c: float(h.prior_sd) for c, h in full.hierarchical.items()}

    if task == "material":
        target_train = sl["target_train"]
        source_train = sl["source_train"]
        no_audio = fit_no_audio_diagnostic(
            task, sl["source_train"], sl["source_cal"],
            sl["target_train"], sl["target_cal"], k=PRIMARY_K, seed=seed,
        )
        no_audio_metrics = no_audio.evaluate(sl["target_test"])
        full_f1 = arm_metrics[f"hier_shrink_k{PRIMARY_K}"]["f1"]
        no_audio_f1 = no_audio_metrics["f1"]
        contribution = (
            None if full_f1 is None or no_audio_f1 is None else float(full_f1 - no_audio_f1)
        )
        free = _free_slope_on_k(sl["target_cal"], "audio", PRIMARY_K, seed)
        out["material"] = {
            "audio_auc_target_train": _channel_auc(target_train, "audio"),
            "audio_auc_source_train": _channel_auc(source_train, "audio"),
            "audio_hier_source_slope": out["hier_slopes"].get("audio"),
            "audio_free_slope_k10": free,
            "audio_sign_reversal": (
                None if free.get("a") is None else bool(free["a"] < 0.0)
            ),
            "no_audio_k10": no_audio_metrics,
            "audio_contribution_k10": contribution,
            "interpretation": (
                "calibration absorbed a channel sign reversal"
                if free.get("a") is not None and free["a"] < 0.0
                else "no sign reversal; gain comes from re-estimating scale/intercept"
                if contribution is None or abs(contribution) <= 0.02
                else "audio contributes after recalibration without a sign reversal"
            ),
        }
    if task == "contact":
        out["contact"] = {
            "audio_auc_target_train": _channel_auc(sl["target_train"], "audio"),
            "audio_auc_source_train": _channel_auc(sl["source_train"], "audio"),
            "audio_free_slope_k10": _free_slope_on_k(sl["target_cal"], "audio", PRIMARY_K, seed),
        }
    return out


# ---------------------------------------------------------------------------
# report


def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return f"{float(value):.{digits}f}"


def _table_row(name: str, metrics: dict, boot: dict | None) -> str:
    mean_std = "—"
    if boot:
        mean_std = f"{_fmt(boot['mean'])} ± {_fmt(boot['std'])}"
    return (
        f"| {name} | {_fmt(metrics.get('f1'))} | {mean_std} | "
        f"{_fmt(metrics.get('ece'))} | {_fmt(metrics.get('coverage'))} | "
        f"{_fmt(metrics.get('reference_support_coverage'))} | "
        f"{_fmt(metrics.get('threshold'))} |"
    )


def write_report(out_dir: Path, payload: dict) -> None:
    decision = payload["decision"]
    lines: list[str] = []
    lines.append("# PSS 跨任务校准迁移（I1）结果报告")
    lines.append("")
    lines.append(f"> 生成时间：{payload['created_utc']}")
    lines.append(f"> 预注册：`pss/eval/calibration_transfer_preregistration.py`"
                 f"（`preregistered_before_run={PREREGISTERED_BEFORE_RUN}`，"
                 f"{PREREGISTERED_AT_UTC}）")
    lines.append("> 数据：`eval/results/task_routing/rows.json`（138 pair-series，seeds 0–5）")
    lines.append(f"> 判定：**{'支持' if decision['supported'] else '不支持'}**；"
                 f"kill={'触发' if decision['kill_triggered'] else '未触发'}；"
                 f"范围={decision['scope']}")
    lines.append("")
    lines.append("## 0. 一句话")
    lines.append("")
    lines.append(payload["one_sentence"])
    lines.append("")
    lines.append("## 1. 协议")
    lines.append("")
    lines.append("- 四个臂：`per_task`（目标 train）、`pooled`（源任务 pooled，R4b）、"
                 "`hier_shrink`（共享斜率 + 任务随机截距；k=0 用目标分位对齐，"
                 "k>0 用原始 logit 的 k-shot 截距收缩）、"
                 "`quantile_k0`（pooled 校准 + 目标分位对齐）。")
    lines.append(f"- k ∈ {list(K_VALUES)}，k 是目标 cal split 的**标注帧数**；"
                 f"主操作点 k={PRIMARY_K}，kill 点 k={KILL_K}。")
    lines.append("- 投票始终是 uniform vote；只改校准估计量，不改投票规则和通道集。")
    lines.append("- `test` 只评一次；所有拟合/阈值选择只用 train/cal。")
    lines.append("- 主 delta 用按 `scenario_id` 重采样的配对 bootstrap"
                 f"（{payload['config']['resamples']} 次，95% percentile CI）。")
    corrections = payload["config"].get("protocol_corrections") or []
    if corrections:
        lines.append("")
        lines.append("### 协议修正（审计）")
        lines.append("")
        for item in corrections:
            lines.append(f"- `{item['id']}`：{item['issue']} 修正：{item['fix']} "
                         f"首跑产物保留在 `{item['first_run_artifact']}`。")
    lines.append("")
    lines.append("## 2. 预注册判据与结果")
    lines.append("")
    lines.append("| 判据 | 结果 | 说明 |")
    lines.append("|---|---|---|")
    for check in decision["checks"]:
        lines.append(f"| {check['name']} | {'PASS' if check['ok'] else 'FAIL'} | {check['detail']} |")
    lines.append("")
    lines.append("## 3. 各臂 LOTO F1 / ECE / coverage")
    lines.append("")
    lines.append("F1 是 frame-level pooled 值；mean ± std 是 cluster bootstrap 的"
                 "重采样均值与标准差；coverage 恒为 1.0（投票无弃权）；"
                 "support 是测试帧落在参考分布 1–99% 分位内的比例。")
    lines.append("")
    lines.append("| task | arm (k) | F1 | bootstrap mean ± std | ECE | coverage | support | threshold |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for task in TASKS:
        row = payload["tasks"][task]
        boot = row["bootstrap"]["arms"]
        lines.append(_table_row(f"{task} | per_task", row["per_task"], boot.get("per_task")))
        lines.append(_table_row(f"{task} | pooled", row["arms"]["pooled"], boot.get("pooled")))
        lines.append(_table_row(f"{task} | quantile_k0", row["arms"]["quantile_k0"]["0"],
                                boot.get("quantile_k0")))
        for k in K_VALUES:
            lines.append(_table_row(
                f"{task} | hier_shrink k={k}",
                row["arms"]["hier_shrink"][str(k)],
                boot.get(f"hier_shrink_k{k}"),
            ))
    lines.append("")
    lines.append("## 4. 配对 bootstrap CI")
    lines.append("")
    lines.append("| task | comparison | delta | 95% CI | excludes 0 |")
    lines.append("|---|---|---:|---|---|")
    for task in TASKS:
        for name, comp in payload["tasks"][task]["bootstrap"]["comparisons"].items():
            ci = f"[{_fmt(comp['ci_low'])}, {_fmt(comp['ci_high'])}]"
            lines.append(
                f"| {task} | {name} | {comp['delta']:+.4f} | {ci} | "
                f"{comp['excludes_zero']} |"
            )
    lines.append("")
    lines.append("## 5. 机制诊断")
    lines.append("")
    material = payload["tasks"]["material"]["diagnostics"].get("material", {})
    if material:
        lines.append(f"- material audio train AUC：目标 {_fmt(material.get('audio_auc_target_train'))}，"
                     f"源 {_fmt(material.get('audio_auc_source_train'))}；"
                     f"源分层斜率 {_fmt(material.get('audio_hier_source_slope'))}；"
                     f"k=10 自由斜率 {_fmt((material.get('audio_free_slope_k10') or {}).get('a'))}。")
        lines.append(f"- material k=10 去掉 audio 后 F1={_fmt((material.get('no_audio_k10') or {}).get('f1'))}，"
                     f"full−no_audio={_fmt(material.get('audio_contribution_k10'))}；"
                     f"解释：{material.get('interpretation')}。")
    contact = payload["tasks"]["contact"]["diagnostics"].get("contact", {})
    if contact:
        lines.append(f"- contact audio train AUC：目标 {_fmt(contact.get('audio_auc_target_train'))}，"
                     f"源 {_fmt(contact.get('audio_auc_source_train'))}；"
                     f"k=10 自由斜率 {_fmt((contact.get('audio_free_slope_k10') or {}).get('a'))}。")
    lines.append("")
    lines.append("## 6. 限定")
    lines.append("")
    for key, value in MEASUREMENT_SCOPE.items():
        lines.append(f"- `{key}`: {value}")
    lines.append("")
    lines.append(f"- bars: `{BARS}`")
    lines.append(f"- kill: `{KILL}`")
    lines.append("")
    lines.append("## 7. 复现")
    lines.append("")
    lines.append("```bash")
    lines.append("python -m pytest tests/test_calibration_transfer.py -q")
    lines.append("python -m pss.eval.scripts.run_calibration_transfer \\")
    lines.append("  --rows eval/results/task_routing/rows.json \\")
    lines.append("  --out eval/results/calibration_transfer")
    lines.append("```")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _one_sentence(payload: dict) -> str:
    d = payload["decision"]
    mat = payload["tasks"]["material"]
    con = payload["tasks"]["contact"]
    mat_f1 = mat["arms"]["hier_shrink"][str(PRIMARY_K)]["f1"]
    con_f1 = con["arms"]["hier_shrink"][str(PRIMARY_K)]["f1"]
    mat_base = mat["arms"]["pooled"]["f1"]
    con_base = con["arms"]["pooled"]["f1"]
    return (
        f"在 MuJoCo proxy（tier B、通道与 GT 同源）上，把分层校准先验 + 目标 k-shot "
        f"截距收缩接到现有 uniform vote 后，LOTO material F1 从 {_fmt(mat_base)} "
        f"变为 {_fmt(mat_f1)}、contact 从 {_fmt(con_base)} 变为 {_fmt(con_f1)}"
        f"（k={PRIMARY_K}）；预注册判定为"
        f"{'支持' if d['supported'] else '不支持'}，kill "
        f"{'触发' if d['kill_triggered'] else '未触发'}，范围是 {d['scope']}。"
        "这只是校准机制的 proxy 验证，不是能力或 SOTA 主张。"
    )


# ---------------------------------------------------------------------------
# main


def main(argv: list[str] | None = None) -> int:
    ensure_utf8()
    parser = argparse.ArgumentParser(
        description="Pre-registered cross-task calibration transfer experiment (I1)."
    )
    parser.add_argument("--rows", default="eval/results/task_routing/rows.json")
    parser.add_argument("--out", default="eval/results/calibration_transfer")
    parser.add_argument("--resamples", type=int, default=BOOTSTRAP["resamples"])
    parser.add_argument("--seed", type=int, default=BOOTSTRAP["seed"])
    args = parser.parse_args(argv)

    rows_path = Path(args.rows)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, raw = load_rows(rows_path)
    created = __import__("datetime").datetime.now(
        __import__("datetime").timezone.utc
    ).isoformat(timespec="seconds")

    task_payloads = {}
    for task in TASKS:
        task_payloads[task] = run_task(
            task, rows, resamples=int(args.resamples), seed=int(args.seed)
        )

    results = {
        "version": 1,
        "created_utc": created,
        "preregistration": {
            "module": "pss/eval/calibration_transfer_preregistration.py",
            "preregistered_before_run": PREREGISTERED_BEFORE_RUN,
            "preregistered_at_utc": PREREGISTERED_AT_UTC,
            "primary_k": PRIMARY_K,
            "kill_k": KILL_K,
            "k_values": list(K_VALUES),
            "bars": BARS,
            "kill": KILL,
        },
        "config": {
            "rows": str(rows_path),
            "seeds": raw.get("seeds"),
            "resamples": int(args.resamples),
            "bootstrap_seed": int(args.seed),
            "hierarchy": HIERARCHY,
            "protocol_corrections": list(PROTOCOL_CORRECTIONS),
            "metric": "frame-level F1 (routing convention)",
        },
        "tasks": {
            task: {
                "n": payload["n"],
                "per_task": payload["per_task"],
                "arms": payload["arms"],
                "arm_metrics": payload["arm_metrics"],
                "bootstrap": payload["bootstrap"],
                "diagnostics": payload["diagnostics"],
            }
            for task, payload in task_payloads.items()
        },
        "bootstrap": {
            task: {
                **payload["bootstrap"]["comparisons"],
            }
            for task, payload in task_payloads.items()
        },
    }
    decision = calibration_transfer_decision(results)
    results["decision"] = decision

    payload = {
        "created_utc": created,
        "config": results["config"],
        "tasks": {
            task: {
                **results["tasks"][task],
                "bootstrap": payload["bootstrap"],
            }
            for task, payload in task_payloads.items()
        },
        "decision": decision,
    }
    payload["one_sentence"] = _one_sentence(payload)

    (out_dir / "results.json").write_text(
        json.dumps(_jsonable(results), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_report(out_dir, payload)
    write_manifest(
        out_dir,
        seeds=raw.get("seeds"),
        config=results["config"],
        inputs=[rows_path],
        extra={
            "preregistered_before_run": PREREGISTERED_BEFORE_RUN,
            "preregistered_at_utc": PREREGISTERED_AT_UTC,
            "decision": decision,
            "one_sentence": payload["one_sentence"],
        },
        cwd=REPO_ROOT,
    )

    print(payload["one_sentence"])
    for check in decision["checks"]:
        print(f"  [{'PASS' if check['ok'] else 'FAIL'}] {check['name']}: {check['detail']}")
    print(f"wrote {out_dir / 'results.json'}")
    print(f"wrote {out_dir / 'report.md'}")
    print(f"wrote {out_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
