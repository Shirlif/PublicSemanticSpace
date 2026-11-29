"""Relation correctness eval: predicted triples vs GT relation arrays.

The bundle stores relations in two different shapes:

* ``pred_relations.parquet`` — ``(step, subj, pred, obj)`` with **track ids**
  (e.g. ``obj_0001``);
* ``gt.parquet`` — one row per instance per physics step, with a ``relations``
  array of strings like ``"left_of(obj_02)"``; the subject is the row's
  ``instance_id``.

This script aligns the two by simulation time, maps track ids to GT ids with
``entity_trace.parquet``, and reports micro/macro precision/recall/F1 plus a
per-predicate breakdown.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_REL = re.compile(r"^([A-Za-z_]+)\((.+)\)$")


def _parse_gt_relations(value: Any) -> list[tuple[str, str]]:
    if value is None:
        return []
    if isinstance(value, str):
        items = [value]
    else:
        items = list(value)
    out = []
    for item in items:
        text = str(item).strip()
        match = _REL.match(text)
        if match:
            out.append((match.group(1), match.group(2)))
    return out


def _gt_relation_sets(gt: pd.DataFrame) -> dict[int, set[tuple[str, str, str]]]:
    sets: dict[int, set[tuple[str, str, str]]] = {}
    for step, group in gt.groupby("physics_step", sort=True):
        triples = set()
        for _, row in group.iterrows():
            subject = str(row["instance_id"])
            for pred, obj in _parse_gt_relations(row.get("relations")):
                triples.add((subject, pred, obj))
        sets[int(step)] = triples
    return sets


def _time_to_gt_step(obs_frames: pd.DataFrame, gt: pd.DataFrame) -> dict[int, int]:
    gt_t = (
        gt[["physics_step", "t_s"]]
        .drop_duplicates("physics_step")
        .sort_values("t_s")
        .reset_index(drop=True)
    )
    times = gt_t["t_s"].to_numpy(dtype=float)
    steps = gt_t["physics_step"].to_numpy(dtype=int)
    out: dict[int, int] = {}
    for _, row in obs_frames[["step", "t_s"]].iterrows():
        idx = int(np.argmin(np.abs(times - float(row["t_s"]))))
        out[int(row["step"])] = int(steps[idx])
    return out


def _track_to_gt(entity_trace: pd.DataFrame) -> dict[tuple[int, str], str]:
    out: dict[tuple[int, str], str] = {}
    for _, row in entity_trace.iterrows():
        out[(int(row["step"]), str(row["pred_id"]))] = str(row["gt_id"])
    return out


def _pred_relation_sets(
    pred: pd.DataFrame,
    step_to_gt: dict[int, int],
    track_map: dict[tuple[int, str], str],
) -> dict[int, set[tuple[str, str, str]]]:
    sets: dict[int, set[tuple[str, str, str]]] = {}
    for _, row in pred.iterrows():
        step = int(row["step"])
        gt_step = step_to_gt.get(step)
        if gt_step is None:
            continue
        subj = track_map.get((step, str(row["subj"])), str(row["subj"]))
        obj = track_map.get((step, str(row["obj"])), str(row["obj"]))
        sets.setdefault(gt_step, set()).add((subj, str(row["pred"]), obj))
    return sets


def _score(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def _predicate_breakdown(
    gt_sets: dict[int, set[tuple[str, str, str]]],
    pred_sets: dict[int, set[tuple[str, str, str]]],
    *,
    steps: list[int],
    min_support: int,
) -> dict[str, dict[str, float]]:
    per: dict[str, dict[str, int]] = {}
    for step in steps:
        gt = gt_sets.get(step, set())
        pred = pred_sets.get(step, set())
        for _, pred_name, _ in gt:
            per.setdefault(pred_name, {"tp": 0, "fp": 0, "fn": 0})
        for _, pred_name, _ in pred:
            per.setdefault(pred_name, {"tp": 0, "fp": 0, "fn": 0})
        for triple in gt:
            if triple in pred:
                per[triple[1]]["tp"] += 1
            else:
                per[triple[1]]["fn"] += 1
        for triple in pred:
            if triple not in gt:
                per[triple[1]]["fp"] += 1
    out = {}
    for pred_name, counts in sorted(per.items()):
        support = counts["tp"] + counts["fn"]
        row = _score(counts["tp"], counts["fp"], counts["fn"])
        row["support"] = support
        row["low_support"] = support < min_support
        out[pred_name] = row
    return out


def eval_bundle(bundle: Path, *, min_support: int = 20) -> dict[str, Any]:
    gt = pd.read_parquet(bundle / "gt.parquet")
    obs = pd.read_parquet(bundle / "obs_frames.parquet")
    pred = pd.read_parquet(bundle / "pred_relations.parquet")
    trace = pd.read_parquet(bundle / "entity_trace.parquet")
    gt_sets = _gt_relation_sets(gt)
    step_to_gt = _time_to_gt_step(obs, gt)
    track_map = _track_to_gt(trace)
    pred_sets = _pred_relation_sets(pred, step_to_gt, track_map)
    steps = sorted(set(step_to_gt.values()))
    per = _predicate_breakdown(gt_sets, pred_sets, steps=steps, min_support=min_support)
    tp = fp = fn = 0
    for step in steps:
        gt_set = gt_sets.get(step, set())
        pred_set = pred_sets.get(step, set())
        tp += len(gt_set & pred_set)
        fp += len(pred_set - gt_set)
        fn += len(gt_set - pred_set)
    macro = [
        row["f1"]
        for row in per.values()
        if not row["low_support"]
    ]
    return {
        "bundle": str(bundle).replace("\\", "/"),
        "micro": _score(tp, fp, fn),
        "macro_f1": float(np.mean(macro)) if macro else 0.0,
        "per_predicate": per,
        "gt_steps": len(steps),
        "pred_steps": len(pred_sets),
    }


def _report(result: dict[str, Any]) -> str:
    lines = [
        "# Relation correctness",
        "",
        f"> bundles: {len(result['bundles'])} under `{result['root']}`",
        "",
        "## Overall",
        "",
        "| bundle | TP | FP | FN | precision | recall | F1 | macro F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["bundles"]:
        m = row["micro"]
        lines.append(
            f"| `{row['bundle']}` | {m['tp']} | {m['fp']} | {m['fn']} | "
            f"{m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {row['macro_f1']:.3f} |"
        )
    lines += [
        "",
        "## By predicate",
        "",
        "| bundle | predicate | support | precision | recall | F1 | low support |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for row in result["bundles"]:
        for pred, m in row["per_predicate"].items():
            lines.append(
                f"| `{row['bundle']}` | `{pred}` | {m['support']} | {m['precision']:.3f} | "
                f"{m['recall']:.3f} | {m['f1']:.3f} | {m['low_support']} |"
            )
    lines += [
        "",
        "## How to read",
        "",
        "- `pred_relations` uses track ids; they are mapped to GT ids through `entity_trace` at the same step.",
        "- Steps are aligned by simulation time: each detection step maps to the closest GT physics step.",
        "- `macro_f1` ignores predicates with support below `--min-support` (default 20).",
        "- A missing track id stays as its own id and counts as a false positive.",
    ]
    return "\n".join(lines) + "\n"


def run(root: Path, *, min_support: int = 20) -> dict[str, Any]:
    bundles = sorted(p.parent for p in root.glob("**/pred_relations.parquet"))
    if not bundles:
        raise ValueError(f"no pred_relations.parquet under {root}")
    rows = [eval_bundle(b, min_support=min_support) for b in bundles]
    return {"root": str(root), "min_support": min_support, "bundles": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="bundles/dev/s3_relations_ood")
    ap.add_argument("--out", default="reports/experiments/p2_relations")
    ap.add_argument("--min-support", type=int, default=20)
    args = ap.parse_args()
    result = run(Path(args.root), min_support=args.min_support)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "relations_eval.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out / "REPORT.md").write_text(_report(result), encoding="utf-8")
    for row in result["bundles"]:
        print(
            f"{row['bundle']}: F1={row['micro']['f1']:.3f} "
            f"macro={row['macro_f1']:.3f} TP={row['micro']['tp']} "
            f"FP={row['micro']['fp']} FN={row['micro']['fn']}"
        )
    print(f"output: {out}")


if __name__ == "__main__":
    main()
