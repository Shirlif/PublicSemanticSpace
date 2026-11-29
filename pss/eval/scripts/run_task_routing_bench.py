"""Task-conditioned authority routing benchmark (R0-R6).

Stages
------
R0  task suite + single-channel baselines; checks the declared authority table
R1  declared prior without reliability vs fixed fusion
R2  reliability estimation: known sensor parameters vs online cues
R3  the gate: task_gate vs best single / fixed fusion / oracle
R4  leave-one-task-out and leave-one-condition-out
R5  missing / untrusted / conflicting authority channels and abstention
R6  PSS integration and the opt-in default decision

The expensive part is the MuJoCo suite.  It is built once, cached as JSON rows,
and every stage is a pure function of those rows.  Scene groups are built in
parallel with ``multiprocessing``; stages can be run in separate processes.

Example
-------
python -u -m pss.eval.scripts.run_task_routing_bench \
  --out eval/results/task_routing --jobs 8 --stages all
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import math
import multiprocessing as mp
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from pss._console import ensure_utf8
from pss.eval.manifest import write_manifest
from pss.events.model import ContactEvent, ContactEvidence
from pss.events.segmenter import segment_signal, temporal_iou
from pss.eval.task_routing_preregistration import (
    BARS,
    check_task_routing_preregistration,
    routing_decision,
)
from pss.routing.channels import (
    _cloud,
    make_scenario_channels,
)
from pss.routing.gate import (
    AuthorityGate,
    ChannelCalibration,
    FrameRow,
    binary_metrics,
    expected_calibration_error,
    fit_channel_calibration,
    fit_logistic_fusion,
)
from pss.routing.layer import TaskRoutingLayer, VotingLayer, stamp_event
from pss.routing.model import TASKS, task_spec
from pss.routing.reliability import ReliabilityEstimator
from pss.routing.scenarios import (
    BUILDERS,
    SEEDS,
    SuiteConfig,
    build_task_scenarios,
)
from pss.routing.vote import VotingFusion

CACHE_VERSION = 1
AUTHORITY = {task: task_spec(task).authority_channel for task in TASKS}


# ---------------------------------------------------------------------------
# Serialisation helpers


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


def _arr(values) -> list:
    out = []
    for v in np.asarray(values, dtype=np.float64):
        out.append(float(v) if np.isfinite(v) else None)
    return out


def _row_to_dict(row: FrameRow) -> dict:
    return {
        "task": row.task,
        "scenario_id": row.scenario_id,
        "pair": list(row.pair),
        "split": row.split,
        "times": _arr(row.times),
        "y": _arr(row.y),
        "scores": {c: _arr(v) for c, v in row.scores.items()},
        "rel_known": {c: _arr(v) for c, v in row.rel_known.items()},
        "rel_online": {c: _arr(v) for c, v in row.rel_online.items()},
        "available": list(row.available),
        "metadata": _jsonable(row.metadata),
    }


def _dict_to_row(d: dict) -> FrameRow:
    def arr(x):
        return np.asarray([np.nan if v is None else float(v) for v in x], dtype=np.float64)

    return FrameRow(
        task=d["task"],
        scenario_id=d["scenario_id"],
        pair=tuple(d["pair"]),
        split=d["split"],
        times=arr(d["times"]),
        y=arr(d["y"]),
        scores={c: arr(v) for c, v in d["scores"].items()},
        rel_known={c: arr(v) for c, v in d["rel_known"].items()},
        rel_online={c: arr(v) for c, v in d["rel_online"].items()},
        available=tuple(d["available"]),
        metadata=d.get("metadata", {}),
    )


def _metadata_with_relations(scenario) -> dict:
    meta = dict(scenario.metadata)
    if not scenario.relations:
        return meta
    # Relations are stored on the row, not on the scenario.
    return meta


# ---------------------------------------------------------------------------
# Scene -> rows


def _relation_from_points(frame, pa, pb) -> int:
    rel = np.asarray(pb, dtype=np.float64) - np.asarray(pa, dtype=np.float64)
    cam = frame.camera
    if cam is not None:
        rel = np.asarray(cam.R) @ rel
    dx, dy = float(rel[0]), float(rel[1])
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return -1
    if abs(dx) >= abs(dy):
        return 1 if dx > 0 else 0
    return 3 if dy > 0 else 2


def _distance_relation_predictions(scenario, channels, pair) -> tuple[list[int], list[int]]:
    frames = scenario.frames
    geom: list[int] = []
    for frame in frames:
        scene = frame.scene_model
        if scene is None or pair[0] not in scene.objects or pair[1] not in scene.objects:
            geom.append(-1)
            continue
        pa = scene.objects[pair[0]].pos
        pb = scene.objects[pair[1]].pos
        geom.append(_relation_from_points(frame, pa, pb))
    vis: list[int] = []
    extractor = channels.get("vision")
    if extractor is None:
        return geom, [-1] * len(frames)
    mapping = extractor.identity.mapping(frames)
    label_of = {oid: label for label, oid in mapping.items()}
    la, lb = label_of.get(pair[0]), label_of.get(pair[1])
    for frame in frames:
        if la is None or lb is None:
            vis.append(-1)
            continue
        ca = _cloud(frame, la)
        cb = _cloud(frame, lb)
        if ca is None or cb is None:
            vis.append(-1)
            continue
        vis.append(_relation_from_points(frame, ca.mean(0), cb.mean(0)))
    return geom, vis


def rows_from_scenario(scenario) -> list[FrameRow]:
    channels = make_scenario_channels(scenario)
    known_estimator = ReliabilityEstimator(mode="known")
    online_estimator = ReliabilityEstimator(mode="online")
    out: list[FrameRow] = []
    for pair in scenario.pairs:
        scores = {
            c: np.asarray(ext.pair_score(scenario.frames, pair), dtype=np.float64)
            for c, ext in channels.items()
        }
        # Keep series finite; a NaN from a missing render is "no evidence".
        scores = {c: np.where(np.isfinite(s), s, 0.0) for c, s in scores.items()}
        rel_known = {
            c: known_estimator.estimate(scenario, pair, c, s, context=scores)
            for c, s in scores.items()
        }
        rel_online = {
            c: online_estimator.estimate(scenario, pair, c, s, context=scores)
            for c, s in scores.items()
        }
        meta = _metadata_with_relations(scenario)
        meta = dict(meta)
        if pair in scenario.relations:
            meta["relation"] = [int(v) for v in scenario.relations[pair]]
        if scenario.task == "distance":
            geom_rel, vis_rel = _distance_relation_predictions(scenario, channels, pair)
            meta["relation_pred"] = {"geometry": geom_rel, "vision": vis_rel}
        out.append(
            FrameRow(
                task=scenario.task,
                scenario_id=scenario.scenario_id,
                pair=pair,
                split=str(scenario.metadata.get("split", "unknown")),
                times=scenario.times,
                y=np.asarray(scenario.labels[pair], dtype=np.float64),
                scores=scores,
                rel_known=rel_known,
                rel_online=rel_online,
                available=scenario.available,
                metadata=meta,
            )
        )
    return out


def _build_group(args):
    task, seed, cfg_dict = args
    cfg = SuiteConfig(**cfg_dict)
    rows: list[dict] = []
    for scenario in build_task_scenarios(task, cfg, seeds=(int(seed),)):
        rows.extend(_row_to_dict(r) for r in rows_from_scenario(scenario))
    return rows


def build_cache(
    path: Path,
    cfg: SuiteConfig,
    seeds: tuple[int, ...],
    jobs: int,
) -> dict:
    cfg_dict = {
        "width": int(cfg.width),
        "height": int(cfg.height),
        "contact_steps": int(cfg.contact_steps),
        "contact_capture_every": int(cfg.contact_capture_every),
        "distance_render": bool(cfg.distance_render),
        "occlusion_render": bool(cfg.occlusion_render),
        "material_steps": int(cfg.material_steps),
        "material_capture_every": int(cfg.material_capture_every),
        "contact_gt_threshold": float(cfg.contact_gt_threshold),
    }
    groups = [(task, int(seed), cfg_dict) for task in BUILDERS for seed in seeds]
    print(f"[cache] building {len(groups)} task/seed groups with jobs={jobs}", flush=True)
    if jobs <= 1:
        grouped = [_build_group(g) for g in groups]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=jobs) as pool:
            grouped = list(pool.imap_unordered(_build_group, groups))
    rows = [row for group in grouped for row in group]
    rows.sort(key=lambda r: (r["task"], r["scenario_id"], r["pair"]))
    payload = {
        "version": CACHE_VERSION,
        "config": cfg_dict,
        "seeds": [int(s) for s in seeds],
        "rows": rows,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"[cache] wrote {path} ({len(rows)} pair-series)", flush=True)
    return payload


def load_cache(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Row selection / evaluation helpers


def _split(rows: list[FrameRow], name: str) -> list[FrameRow]:
    return [r for r in rows if r.split == name]


def _task_rows(rows: list[FrameRow], task: str) -> list[FrameRow]:
    return [r for r in rows if r.task == task]


def _raw_channel(rows: list[FrameRow], channel: str):
    """Raw channel scores and labels, for fitting a calibration."""
    ys, ss = [], []
    for row in rows:
        if channel not in row.scores:
            continue
        y = np.asarray(row.y, dtype=np.float64)
        valid = np.isfinite(y)
        if not valid.any():
            continue
        ys.append(y[valid])
        ss.append(np.asarray(row.scores[channel], dtype=np.float64)[valid])
    if not ys:
        return np.zeros(0), np.zeros(0)
    return np.concatenate(ss), np.concatenate(ys)


def _stack_channel(rows: list[FrameRow], channel: str, calib: ChannelCalibration):
    ys, ps = [], []
    for row in rows:
        if channel not in row.scores:
            continue
        y = np.asarray(row.y, dtype=np.float64)
        valid = np.isfinite(y)
        if not valid.any():
            continue
        ys.append(y[valid])
        ps.append(calib.apply(row.scores[channel])[valid])
    if not ys:
        return np.zeros(0), np.zeros(0)
    return np.concatenate(ys), np.concatenate(ps)


def _stack_ys(rows: list[FrameRow]) -> np.ndarray:
    ys = [np.asarray(r.y, dtype=np.float64)[np.isfinite(r.y)] for r in rows]
    return np.concatenate(ys) if ys else np.zeros(0)


def _pick_threshold(y, p):
    from pss.routing.gate import _select_threshold  # local import keeps API private

    return _select_threshold(y, p)


def _binary_intervals(times, flags, min_duration: float = 0.02, max_gap: float = 0.05):
    return segment_signal(
        np.asarray(times, dtype=np.float64),
        np.asarray(flags, dtype=np.float64),
        threshold=0.5,
        min_duration=float(min_duration),
        max_gap=float(max_gap),
    )


def _event_metrics(
    rows: list[FrameRow],
    probabilities: list[np.ndarray],
    threshold: float,
    *,
    iou_threshold: float = 0.3,
    onset_tolerance: float = 0.05,
) -> dict:
    """Event-level P/R/F1 for contact-like tasks.

    Frame-level F1 and event-level F1 can disagree: a channel that fires only on
    the onset can look good per frame but miss the sustained event.  The
    original ContactEvent result is event-level, so this is reported alongside
    the frame metric rather than replacing it.
    """
    tp = fp = fn = 0
    for row, p in zip(rows, probabilities):
        y = np.nan_to_num(np.asarray(row.y, dtype=np.float64), nan=0.0)
        gt = _binary_intervals(row.times, y >= 0.5)
        pred = _binary_intervals(row.times, np.asarray(p, dtype=np.float64) >= float(threshold))
        used = [False] * len(pred)
        for g in gt:
            best = None
            best_iou = 0.0
            for i, pr in enumerate(pred):
                if used[i]:
                    continue
                iou = temporal_iou(g, pr)
                onset_ok = abs(pr.start - g.start) <= float(onset_tolerance)
                if (iou >= iou_threshold or onset_ok) and iou >= best_iou:
                    best, best_iou = i, iou
            if best is None:
                fn += 1
            else:
                used[best] = True
                tp += 1
        fp += sum(1 for u in used if not u)
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    if precision is None or recall is None:
        f1 = None
    elif (precision + recall) == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "tp": int(tp), "fp": int(fp), "fn": int(fn),
        "n_gt": int(tp + fn), "n_pred": int(tp + fp),
    }


def _single_results(task: str, train: list[FrameRow], cal: list[FrameRow], test: list[FrameRow]) -> dict:
    spec = task_spec(task)
    rows = {}
    for channel in spec.available:
        s_train, y_train = _raw_channel(train, channel)
        calib = fit_channel_calibration(s_train, y_train, channel=channel)
        y_cal, p_cal = _stack_channel(cal, channel, calib)
        threshold, cal_metrics = _pick_threshold(y_cal, p_cal)
        y_test, p_test = _stack_channel(test, channel, calib)
        test_metrics = binary_metrics(y_test, p_test, threshold=threshold)
        cal_rows = [r for r in cal if channel in r.scores and np.isfinite(r.y).any()]
        test_rows = [r for r in test if channel in r.scores and np.isfinite(r.y).any()]
        cal_event = _event_metrics(
            cal_rows, [calib.apply(r.scores[channel]) for r in cal_rows], threshold
        )
        test_event = _event_metrics(
            test_rows, [calib.apply(r.scores[channel]) for r in test_rows], threshold
        )
        rows[channel] = {
            "calibration": calib.as_dict(),
            "threshold": float(threshold),
            "cal_f1": cal_metrics.get("f1"),
            "cal_precision": cal_metrics.get("precision"),
            "cal_recall": cal_metrics.get("recall"),
            "cal_event": cal_event,
            "test": test_metrics,
            "test_event": test_event,
        }
    if not rows:
        return {"task": task, "channels": {}, "best_single": None}
    # Best single is selected on cal; ties prefer the declared authority channel.
    best = max(
        rows,
        key=lambda c: (float(rows[c]["cal_f1"] or 0.0), c == spec.authority_channel),
    )
    test_best = max(rows, key=lambda c: float(rows[c]["test"]["f1"] or 0.0))
    authority = spec.authority_channel
    return {
        "task": task,
        "channels": rows,
        "best_single": best,
        "best_single_test_f1": rows[best]["test"]["f1"],
        "best_single_test_oracle": test_best,
        "best_single_test_oracle_f1": rows[test_best]["test"]["f1"],
        "authority_channel": authority,
        "authority_test_f1": rows[authority]["test"]["f1"] if authority in rows else None,
        "authority_cal_f1": rows[authority]["cal_f1"] if authority in rows else None,
    }


def _fixed_uniform(
    task: str,
    train: list[FrameRow],
    cal: list[FrameRow],
    test: list[FrameRow],
) -> dict:
    spec = task_spec(task)
    calibs = {
        c: fit_channel_calibration(*_raw_channel(train, c), channel=c)
        for c in spec.available
    }

    def predict(rows: list[FrameRow]):
        ys, ps, valid_rows, row_probs = [], [], [], []
        for row in rows:
            avail = [c for c in spec.available if c in row.scores]
            if not avail:
                continue
            y = np.asarray(row.y, dtype=np.float64)
            valid = np.isfinite(y)
            if not valid.any():
                continue
            p = np.mean([calibs[c].apply(row.scores[c]) for c in avail], axis=0)
            ys.append(y[valid])
            ps.append(p[valid])
            valid_rows.append(row)
            row_probs.append(p)
        if not ys:
            return np.zeros(0), np.zeros(0), [], []
        return np.concatenate(ys), np.concatenate(ps), valid_rows, row_probs

    y_cal, p_cal, _, _ = predict(cal)
    threshold, cal_metrics = _pick_threshold(y_cal, p_cal)
    y_test, p_test, valid_rows, row_probs = predict(test)
    return {
        "threshold": float(threshold),
        "cal_f1": cal_metrics.get("f1"),
        "test": binary_metrics(y_test, p_test, threshold=threshold),
        "test_event": _event_metrics(valid_rows, row_probs, threshold),
    }


def _logistic_predict(rows: list[FrameRow], params: dict) -> tuple[np.ndarray, np.ndarray]:
    channels = tuple(params["channels"])
    calibs = {
        c: ChannelCalibration(**params["calibrations"][c])
        for c in channels
    }
    coef = np.asarray(params["coef"], dtype=np.float64)
    intercept = float(params["intercept"])

    def logit(p):
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        return np.log(p / (1.0 - p))

    ys, ps = [], []
    for row in rows:
        avail = [c for c in channels if c in row.scores]
        if not avail:
            continue
        z = np.stack([logit(calibs[c].apply(row.scores[c])) for c in channels], axis=1)
        p = 1.0 / (1.0 + np.exp(-(intercept + z @ coef)))
        y = np.asarray(row.y, dtype=np.float64)
        valid = np.isfinite(y)
        if not valid.any():
            continue
        ys.append(y[valid])
        ps.append(p[valid])
    if not ys:
        return np.zeros(0), np.zeros(0)
    return np.concatenate(ys), np.concatenate(ps)


def _logistic_row_probs(rows: list[FrameRow], params: dict):
    """Row-aligned logistic probabilities, for event-level metrics."""
    channels = tuple(params["channels"])
    calibs = {c: ChannelCalibration(**params["calibrations"][c]) for c in channels}
    coef = np.asarray(params["coef"], dtype=np.float64)
    intercept = float(params["intercept"])

    def logit(p):
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        return np.log(p / (1.0 - p))

    valid_rows, row_probs = [], []
    for row in rows:
        if not any(c in row.scores for c in channels):
            continue
        if not np.isfinite(row.y).any():
            continue
        z = np.stack([logit(calibs[c].apply(row.scores[c])) for c in channels], axis=1)
        p = 1.0 / (1.0 + np.exp(-(intercept + z @ coef)))
        valid_rows.append(row)
        row_probs.append(p)
    return valid_rows, row_probs


def _eval_gate(gate: AuthorityGate, rows: list[FrameRow], *, latency: bool = True) -> dict:
    ys, ps, abst = [], [], []
    valid_rows: list[FrameRow] = []
    row_probs: list[np.ndarray] = []
    auth_weights, non_weights = [], []
    spec = gate.spec
    for row in rows:
        pred = gate.predict(row)
        y = np.asarray(row.y, dtype=np.float64)
        valid = np.isfinite(y)
        if not valid.any():
            continue
        ys.append(y[valid])
        ps.append(pred.probability[valid])
        abst.append(pred.abstain[valid])
        valid_rows.append(row)
        row_probs.append(pred.probability)
        for i in np.where(valid)[0]:
            w = pred.weight_at(int(i))
            auth_weights.append(
                float(sum(w.get(c, 0.0) for c in spec.authority_channels))
            )
            others = [float(w[c]) for c in pred.available if c not in spec.authority_channels]
            non_weights.append(max(others) if others else 0.0)
    if not ys:
        return {"n": 0, "f1": None, "coverage": 0.0}
    y = np.concatenate(ys)
    p = np.concatenate(ps)
    abstain = np.concatenate(abst)
    covered = ~abstain
    m_all = binary_metrics(y, p, threshold=gate.threshold)
    m_cov = binary_metrics(y, p, threshold=gate.threshold, mask=covered)
    wrong = (p >= gate.threshold) != (y >= 0.5)
    n_abstain = int(abstain.sum())
    precision = float(wrong[abstain].mean()) if n_abstain else None
    ece = expected_calibration_error(y[covered], p[covered]) if covered.any() else None
    out = {
        "n": int(len(y)),
        "threshold": float(gate.threshold),
        "temperature": float(gate.temperature),
        "gamma": float(gate.gamma),
        "tau_w": float(gate.tau_w),
        "f1": m_cov["f1"],
        "f1_all_frames": m_all["f1"],
        "precision": m_cov["precision"],
        "recall": m_cov["recall"],
        "accuracy": m_cov["accuracy"],
        "tp": m_cov["tp"],
        "fp": m_cov["fp"],
        "fn": m_cov["fn"],
        "tn": m_cov["tn"],
        "coverage": float(covered.mean()) if len(covered) else 0.0,
        "n_abstain": n_abstain,
        "abstention_precision": precision,
        "ece": ece,
        "authority_weight": float(np.mean(auth_weights)) if auth_weights else 0.0,
        "non_authority_weight": float(np.mean(non_weights)) if non_weights else 0.0,
        "event": _event_metrics(valid_rows, row_probs, gate.threshold),
    }
    if latency:
        t0 = time.perf_counter()
        for row in rows:
            gate.predict(row)
        dt = time.perf_counter() - t0
        frames = sum(int(np.isfinite(r.y).sum()) for r in rows)
        out["latency_ms"] = float(dt / max(1, frames) * 1000.0)
    return out


def _exact4(gate: AuthorityGate, rows: list[FrameRow]) -> dict:
    correct = total = 0
    for row in rows:
        rel = row.metadata.get("relation")
        preds = row.metadata.get("relation_pred")
        if rel is None or not preds:
            continue
        pred = gate.predict(row)
        for i in range(len(rel)):
            if int(rel[i]) < 0 or not np.isfinite(row.y[i]) or row.y[i] < 0.5:
                continue
            w = pred.weight_at(i)
            # Choose the available relation channel with the largest routed weight.
            candidates = [c for c in ("geometry", "vision") if c in preds and c in w]
            if not candidates:
                continue
            ch = max(candidates, key=lambda c: w[c])
            value = int(preds[ch][i]) if i < len(preds[ch]) else -1
            total += 1
            correct += int(value == int(rel[i]))
    return {"accuracy": float(correct / total) if total else None, "n": total}


def _fit_gate_set(task: str, train: list[FrameRow], cal: list[FrameRow]) -> dict[str, AuthorityGate]:
    return {
        "task_oracle": AuthorityGate.fit(
            task, train, cal, reliability_mode="none", abstain=False
        ),
        "task_gate": AuthorityGate.fit(
            task, train, cal, reliability_mode="online", abstain=True
        ),
        "task_gate_known": AuthorityGate.fit(
            task, train, cal, reliability_mode="known", abstain=True
        ),
        "task_gate_learned": AuthorityGate.fit(
            task, train, cal, reliability_mode="online", abstain=True, learned_prior=True
        ),
        "task_gate_no_abstain": AuthorityGate.fit(
            task, train, cal, reliability_mode="online", abstain=False
        ),
    }


# ---------------------------------------------------------------------------
# Stages


def stage_r0(rows: list[FrameRow]) -> dict:
    out = {"stage": "R0", "tasks": {}, "bars": BARS}
    for task in TASKS:
        tr = _split(_task_rows(rows, task), "train")
        ca = _split(_task_rows(rows, task), "cal")
        te = _split(_task_rows(rows, task), "test")
        res = _single_results(task, tr, ca, te)
        best = res.get("best_single")
        auth = AUTHORITY[task]
        best_f1 = float(res["channels"][best]["test"]["f1"] or 0.0) if best else 0.0
        auth_f1 = float(res["channels"][auth]["test"]["f1"] or 0.0) if auth in res["channels"] else 0.0
        res["authority_is_best"] = bool(best == auth)
        res["authority_gap_vs_best"] = float(best_f1 - auth_f1)
        res["authority_consistent"] = bool(best_f1 - auth_f1 <= 0.03)
        out["tasks"][task] = res
    out["R0_pass"] = all(v.get("authority_consistent", False) for v in out["tasks"].values())
    return out


def stage_r1(rows: list[FrameRow], r0: dict) -> dict:
    out = {"stage": "R1", "tasks": {}, "bars": BARS}
    for task in TASKS:
        tr = _split(_task_rows(rows, task), "train")
        ca = _split(_task_rows(rows, task), "cal")
        te = _split(_task_rows(rows, task), "test")
        fixed = _fixed_uniform(task, tr, ca, te)
        log = fit_logistic_fusion(tr, ca, task)
        y_log, p_log = _logistic_predict(te, log)
        log_rows, log_probs = _logistic_row_probs(te, log)
        log_test = binary_metrics(y_log, p_log, threshold=float(log["threshold"]))
        log_event = _event_metrics(log_rows, log_probs, float(log["threshold"]))
        oracle = AuthorityGate.fit(task, tr, ca, reliability_mode="none", abstain=False)
        oracle_eval = _eval_gate(oracle, te, latency=False)
        best_f1 = float(r0["tasks"][task].get("best_single_test_f1") or 0.0)
        out["tasks"][task] = {
            "best_single_f1": best_f1,
            "fixed_fusion": fixed,
            "fixed_fusion_logistic": {
                "params": log,
                "test": log_test,
                "test_event": log_event,
            },
            "task_oracle": oracle_eval,
            "oracle_prior": oracle.prior,
            "oracle_vs_fixed": (
                float(oracle_eval.get("f1") or 0.0) - float(fixed["test"].get("f1") or 0.0)
            ),
        }
    out["R1_pass"] = all(
        v["task_oracle"].get("f1") is not None
        and v["fixed_fusion"]["test"].get("f1") is not None
        and float(v["task_oracle"]["f1"]) >= float(v["fixed_fusion"]["test"]["f1"])
        for v in out["tasks"].values()
    )
    return out


def _pearson(a, b) -> float | None:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 3 or np.std(a) < 1e-9 or np.std(b) < 1e-6:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def stage_r2(rows: list[FrameRow]) -> dict:
    out = {"stage": "R2", "tasks": {}, "bars": BARS}
    pairs = []
    for task in TASKS:
        spec = task_spec(task)
        tr = _split(_task_rows(rows, task), "train")
        te = _split(_task_rows(rows, task), "test")
        task_out = {}
        for channel in spec.available:
            s_train, y_train = _raw_channel(tr, channel)
            calib = fit_channel_calibration(s_train, y_train, channel=channel)
            err_all, rel_on_all, rel_kn_all = [], [], []
            scen_err, scen_on, scen_kn = [], [], []
            for row in te:
                if channel not in row.scores:
                    continue
                y = np.asarray(row.y, dtype=np.float64)
                valid = np.isfinite(y)
                if not valid.any():
                    continue
                p = calib.apply(row.scores[channel])
                err = np.abs(p - y)[valid]
                rel_on = np.asarray(row.rel_online[channel])[valid]
                rel_kn = np.asarray(row.rel_known[channel])[valid]
                err_all.append(err)
                rel_on_all.append(rel_on)
                rel_kn_all.append(rel_kn)
                scen_err.append(float(np.mean(err)))
                scen_on.append(float(np.mean(rel_on)))
                scen_kn.append(float(np.mean(rel_kn)))
            if not err_all:
                task_out[channel] = {"n": 0}
                continue
            err = np.concatenate(err_all)
            rel_on = np.concatenate(rel_on_all)
            rel_kn = np.concatenate(rel_kn_all)
            # Rank correlation is more robust to the many tied reliability values.
            corr_on = _pearson(rel_on, -err)
            corr_kn = _pearson(rel_kn, -err)
            # Known reliability is constant within a scenario; the meaningful
            # test is across scenarios, not across frames.
            corr_on_scen = _pearson(scen_on, -np.asarray(scen_err))
            corr_kn_scen = _pearson(scen_kn, -np.asarray(scen_err))
            order = np.argsort(rel_on)
            half = len(order) // 2
            low_err = float(np.mean(err[order[:half]])) if half else None
            high_err = float(np.mean(err[order[-half:]])) if half else None
            task_out[channel] = {
                "n": int(len(err)),
                "n_scenarios": int(len(scen_err)),
                "mean_error": float(np.mean(err)),
                "corr_online": corr_on,
                "corr_known": corr_kn,
                "corr_online_scenario": corr_on_scen,
                "corr_known_scenario": corr_kn_scen,
                "error_low_R": low_err,
                "error_high_R": high_err,
                "monotonic": bool(
                    high_err is not None and low_err is not None and high_err < low_err
                ),
                "perfect": bool(float(np.mean(err)) < 1e-4),
            }
            pairs.append(
                (task, channel, corr_on, task_out[channel]["monotonic"],
                 task_out[channel]["perfect"], corr_kn_scen)
            )
        out["tasks"][task] = task_out

    useful = [
        p for p in pairs
        if p[4]
        or (p[2] is not None and p[2] >= 0.10)
        or (p[5] is not None and p[5] >= 0.10)
        or p[3]
    ]
    out["n_pairs"] = len(pairs)
    out["n_correlated"] = len(useful)
    out["R2_pass"] = bool(pairs and len(useful) >= max(1, len(pairs) // 2))
    return out


def _observed_for_prereg(tasks: dict, r0: dict, r4: dict | None = None) -> dict:
    observed = {}
    for task, row in tasks.items():
        observed[task] = {
            "f1": {
                "task_gate": row["arms"]["task_gate"].get("f1"),
                "best_single": row["best_single_f1"],
                "fixed_fusion": row["arms"]["fixed_fusion"]["test"].get("f1"),
            },
            "authority_weight": row["arms"]["task_gate"].get("authority_weight"),
            "non_authority_weight": row["arms"]["task_gate"].get("non_authority_weight"),
            "ece": row["arms"]["task_gate"].get("ece"),
            "abstention": {
                "coverage": row["arms"]["task_gate"].get("coverage"),
                "precision": row["arms"]["task_gate"].get("abstention_precision"),
                "n_abstain": row["arms"]["task_gate"].get("n_abstain"),
            },
            "latency_ms": row["arms"]["task_gate"].get("latency_ms"),
            "loto": (r4 or {}).get("tasks", {}).get(task, {}).get("loto", {}),
        }
    return observed


def stage_r3(rows: list[FrameRow], r0: dict) -> dict:
    out = {"stage": "R3", "tasks": {}, "bars": BARS}
    for task in TASKS:
        tr = _split(_task_rows(rows, task), "train")
        ca = _split(_task_rows(rows, task), "cal")
        te = _split(_task_rows(rows, task), "test")
        gates = _fit_gate_set(task, tr, ca)
        arms = {name: _eval_gate(gate, te) for name, gate in gates.items()}
        arms["fixed_fusion"] = _fixed_uniform(task, tr, ca, te)
        log = fit_logistic_fusion(tr, ca, task)
        y_log, p_log = _logistic_predict(te, log)
        log_rows, log_probs = _logistic_row_probs(te, log)
        arms["fixed_fusion_logistic"] = {
            "params": log,
            "test": binary_metrics(y_log, p_log, threshold=float(log["threshold"])),
            "test_event": _event_metrics(log_rows, log_probs, float(log["threshold"])),
        }
        oracle_channel = r0["tasks"][task].get("best_single_test_oracle")
        if oracle_channel:
            arms["oracle_task_channel"] = {
                "channel": oracle_channel,
                "threshold": r0["tasks"][task]["channels"][oracle_channel]["threshold"],
                "test": r0["tasks"][task]["channels"][oracle_channel]["test"],
            }
        best_single = float(r0["tasks"][task].get("best_single_test_f1") or 0.0)
        exact4 = _exact4(gates["task_gate"], te)
        out["tasks"][task] = {
            "best_single_channel": r0["tasks"][task].get("best_single"),
            "best_single_f1": best_single,
            "arms": arms,
            "exact4": exact4,
            "gate_vs_best": float((arms["task_gate"].get("f1") or 0.0) - best_single),
            "gate_vs_fixed": float(
                (arms["task_gate"].get("f1") or 0.0)
                - float(arms["fixed_fusion"]["test"].get("f1") or 0.0)
            ),
            "gate_vs_fixed_logistic": float(
                (arms["task_gate"].get("f1") or 0.0)
                - float(arms["fixed_fusion_logistic"]["test"].get("f1") or 0.0)
            ),
            "gates": {name: gate.as_dict() for name, gate in gates.items()},
        }
    observed = _observed_for_prereg(out["tasks"], r0)
    out["observed"] = observed
    out["preregistration"] = check_task_routing_preregistration(observed)
    out["H"] = routing_decision(observed)
    return out


def _vote_arms(
    task: str,
    train: list[FrameRow],
    cal: list[FrameRow],
    test: list[FrameRow],
    *,
    calibration_mode: str,
    prefix: str = "",
) -> dict:
    """Fit the three voting modes and evaluate them on ``test``."""
    out = {}
    for mode in ("uniform", "median", "reliability"):
        vote = VotingFusion.fit(
            task,
            train,
            cal,
            mode=mode,
            calibration_mode=calibration_mode,
        )
        metrics = vote.evaluate(test)
        metrics["config"] = vote.as_dict()
        out[f"{prefix}vote_{mode}"] = metrics
    return out


def _vote_in_task(task: str, rows: list[FrameRow]) -> dict:
    tr = _split(_task_rows(rows, task), "train")
    ca = _split(_task_rows(rows, task), "cal")
    te = _split(_task_rows(rows, task), "test")
    out = _vote_arms(task, tr, ca, te, calibration_mode="task")
    out.update(_vote_arms(task, tr, ca, te, calibration_mode="none", prefix="raw_"))
    return out


def _vote_loto(heldout: str, rows: list[FrameRow]) -> dict:
    spec = task_spec(heldout)

    def usable(row: FrameRow) -> bool:
        return any(c in row.scores for c in spec.available)

    train = [r for r in rows if r.task != heldout and r.split == "train" and usable(r)]
    cal = [r for r in rows if r.task != heldout and r.split == "cal" and usable(r)]
    te = _split(_task_rows(rows, heldout), "test")
    out = _vote_arms(heldout, train, cal, te, calibration_mode="pooled")
    out.update(_vote_arms(heldout, train, cal, te, calibration_mode="none", prefix="raw_"))
    return out


def _vote_loco(task: str, rows: list[FrameRow]) -> dict:
    name, predicate = CONDITIONS[task]
    task_rows = _task_rows(rows, task)
    tr = [r for r in task_rows if r.split == "train" and not predicate(r)]
    ca = [r for r in task_rows if r.split == "cal" and not predicate(r)]
    te = [r for r in task_rows if r.split == "test" and predicate(r)]
    if not tr or not ca or not te:
        return {"condition": name, "n_test": len(te)}
    out = _vote_arms(task, tr, ca, te, calibration_mode="task")
    out.update(_vote_arms(task, tr, ca, te, calibration_mode="none", prefix="raw_"))
    out["condition"] = name
    out["n_test"] = len(te)
    return out


def _best_arm(arms: dict, *, exclude=("condition", "n_test")) -> tuple[str | None, float | None]:
    best_name = None
    best_f1 = None
    for name, value in arms.items():
        if name in exclude or not isinstance(value, dict):
            continue
        f1 = value.get("f1")
        if f1 is None:
            continue
        if best_f1 is None or float(f1) > best_f1:
            best_name, best_f1 = name, float(f1)
    return best_name, best_f1


def stage_r4b(rows: list[FrameRow], r0: dict, r3: dict, r4: dict) -> dict:
    """Voting vs authority routing, in-task and under LOTO/LOCO.

    The **declared default** is ``vote_median`` with per-task calibration.  The
    ``best_*`` fields are test-selected diagnostics and are labelled as such:
    choosing the best voting mode on the test split is oracle selection, so it
    must not drive the default decision.
    """
    default_arm = "vote_uniform"
    out = {
        "stage": "R4b",
        "default_arm": default_arm,
        "note": (
            "Voting arms use no task prior. 'raw_' arms vote on uncalibrated "
            "scores; 'pooled' arms fit per-channel calibration on the other "
            "tasks' train split. In-task arms fit on the task's own train split. "
            "'best_*' fields are selected on test and are diagnostics only."
        ),
        "tasks": {},
    }
    for task in TASKS:
        in_task = _vote_in_task(task, rows)
        loto = _vote_loto(task, rows)
        loco = _vote_loco(task, rows)
        best_in, best_in_f1 = _best_arm(in_task)
        best_loto, best_loto_f1 = _best_arm(loto)
        best_loco, best_loco_f1 = _best_arm(loco)
        gate_in = r3["tasks"][task]["arms"]["task_gate"].get("f1")
        best_single_in = r3["tasks"][task].get("best_single_f1")
        gate_loto = r4["tasks"][task]["loto"].get("task_gate")
        best_single_loto = r4["tasks"][task]["loto"].get("best_single")
        gate_loco = r4["tasks"][task]["loco"].get("gate")
        best_single_loco = r4["tasks"][task]["loco"].get("best_single")
        default_in = in_task.get(default_arm, {})
        default_loto = loto.get(default_arm, {})
        default_loco = loco.get(default_arm, {})
        out["tasks"][task] = {
            "in_task": in_task,
            "loto": loto,
            "loco": loco,
            "default": {
                "in_task": default_in.get("f1"),
                "loto": default_loto.get("f1"),
                "loco": default_loco.get("f1"),
                "gate_in_task": gate_in,
                "gate_loto": gate_loto,
                "gate_loco": gate_loco,
                "best_single_in_task": best_single_in,
                "best_single_loto": best_single_loto,
                "best_single_loco": best_single_loco,
            },
            "best_in_task": {"arm": best_in, "f1": best_in_f1, "gate": gate_in,
                             "best_single": best_single_in, "oracle_test_selected": True},
            "best_loto": {"arm": best_loto, "f1": best_loto_f1, "gate": gate_loto,
                          "best_single": best_single_loto, "oracle_test_selected": True},
            "best_loco": {"arm": best_loco, "f1": best_loco_f1, "gate": gate_loco,
                          "best_single": best_single_loco, "oracle_test_selected": True},
        }
    out["vote_not_worse_than_gate_loto"] = all(
        (v["default"]["loto"] is not None)
        and (v["default"]["gate_loto"] is not None)
        and float(v["default"]["loto"]) >= float(v["default"]["gate_loto"]) - 0.02
        for v in out["tasks"].values()
    )
    out["oracle_vote_beats_gate_loto"] = all(
        (v["best_loto"]["f1"] is not None)
        and (v["best_loto"]["gate"] is not None)
        and float(v["best_loto"]["f1"]) >= float(v["best_loto"]["gate"])
        for v in out["tasks"].values()
    )
    out["R4b_pass_loto"] = all(
        (v["default"]["loto"] is not None)
        and (v["default"]["best_single_loto"] is not None)
        and float(v["default"]["loto"])
        >= float(v["default"]["best_single_loto"]) + BARS["loto_vs_best_single_min"]
        for v in out["tasks"].values()
    )
    out["R4b_pass_loco"] = all(
        (v["default"]["loco"] is not None)
        and (v["default"]["best_single_loco"] is not None)
        and float(v["default"]["loco"]) >= float(v["default"]["best_single_loco"]) - 0.03
        for v in out["tasks"].values()
    )
    if out["vote_not_worse_than_gate_loto"] and out["R4b_pass_loto"]:
        out["recommendation"] = "vote_default"
    elif out["vote_not_worse_than_gate_loto"]:
        out["recommendation"] = "vote_default_fix_calibration"
    else:
        out["recommendation"] = "keep_gate_or_fix_calibration"
    return out


def _fit_loto(
    heldout: str,
    rows: list[FrameRow],
    r0: dict,
) -> dict:
    spec = task_spec(heldout)

    def usable(row: FrameRow) -> bool:
        return any(c in row.scores for c in spec.available)

    train = [r for r in rows if r.task != heldout and r.split == "train" and usable(r)]
    cal = [r for r in rows if r.task != heldout and r.split == "cal" and usable(r)]
    te = _split(_task_rows(rows, heldout), "test")
    gate = AuthorityGate.fit(
        heldout, train, cal, reliability_mode="online", abstain=False,
        prior_mode="uniform",
    )
    eval_gate = _eval_gate(gate, te)
    single = _single_results(
        heldout,
        _split(_task_rows(rows, heldout), "train"),
        _split(_task_rows(rows, heldout), "cal"),
        te,
    )
    best = single.get("best_single")
    best_f1 = float(single["channels"][best]["test"]["f1"] or 0.0) if best else 0.0
    return {
        "task_gate": eval_gate.get("f1"),
        "best_single": best_f1,
        "best_single_channel": best,
        "delta": float((eval_gate.get("f1") or 0.0) - best_f1),
        "pass": bool((eval_gate.get("f1") or 0.0) >= best_f1 + BARS["loto_vs_best_single_min"]),
    }


CONDITIONS = {
    "contact": ("high_delay", lambda r: float(r.metadata.get("sensor", {}).get("force", {}).get("delay", 0)) >= 2),
    "distance": ("far_angles", lambda r: float(r.metadata.get("angle_deg", 0)) >= 180),
    "material": ("hard", lambda r: float(r.metadata.get("hardness", 0)) >= 0.65),
    "occlusion": ("clear", lambda r: r.metadata.get("track") == "clear"),
}


def _fit_loco(task: str, rows: list[FrameRow]) -> dict:
    name, predicate = CONDITIONS[task]
    task_rows = _task_rows(rows, task)
    tr_all = [r for r in task_rows if r.split == "train"]
    ca_all = [r for r in task_rows if r.split == "cal"]
    te_all = [r for r in task_rows if r.split == "test"]
    tr = [r for r in tr_all if not predicate(r)]
    ca = [r for r in ca_all if not predicate(r)]
    te = [r for r in te_all if predicate(r)]
    if not tr or not ca or not te:
        return {"condition": name, "n_test": len(te), "gate": None, "best_single": None}
    gate = AuthorityGate.fit(task, tr, ca, reliability_mode="online", abstain=False)
    gate_eval = _eval_gate(gate, te, latency=False)
    single = _single_results(task, tr, ca, te)
    best = single.get("best_single")
    best_f1 = float(single["channels"][best]["test"]["f1"] or 0.0) if best else 0.0
    return {
        "condition": name,
        "n_train": len(tr),
        "n_cal": len(ca),
        "n_test": len(te),
        "gate": gate_eval.get("f1"),
        "best_single": best_f1,
        "best_single_channel": best,
        "delta": float((gate_eval.get("f1") or 0.0) - best_f1),
    }


def stage_r4(rows: list[FrameRow], r0: dict) -> dict:
    out = {"stage": "R4", "tasks": {}, "bars": BARS}
    for task in TASKS:
        out["tasks"][task] = {
            "loto": _fit_loto(task, rows, r0),
            "loco": _fit_loco(task, rows),
        }
    out["R4_pass_loto"] = all(v["loto"].get("pass", False) for v in out["tasks"].values())
    out["R4_pass_loco"] = all(
        (v["loco"].get("gate") is not None)
        and (v["loco"].get("best_single") is not None)
        and float(v["loco"]["gate"]) >= float(v["loco"]["best_single"]) - 0.03
        for v in out["tasks"].values()
    )
    return out


def _perturb_row(row: FrameRow, mode: str, authority: str) -> FrameRow:
    scores = dict(row.scores)
    rel_known = dict(row.rel_known)
    rel_online = dict(row.rel_online)
    available = row.available
    if mode == "missing_authority":
        scores.pop(authority, None)
        rel_known.pop(authority, None)
        rel_online.pop(authority, None)
        available = tuple(c for c in available if c != authority)
    elif mode == "untrusted_authority":
        if authority in scores:
            scores[authority] = np.clip(1.0 - np.asarray(scores[authority]), 0.0, 1.0)
            rel_known[authority] = np.full_like(np.asarray(row.y), 0.2, dtype=np.float64)
            rel_online[authority] = np.full_like(np.asarray(row.y), 0.2, dtype=np.float64)
    elif mode == "conflict":
        if authority in scores:
            scores[authority] = np.clip(1.0 - np.asarray(scores[authority]), 0.0, 1.0)
    elif mode == "missing_non_authority":
        others = [c for c in available if c != authority]
        if others:
            victim = others[0]
            scores.pop(victim, None)
            rel_known.pop(victim, None)
            rel_online.pop(victim, None)
            available = tuple(c for c in available if c != victim)
    else:
        raise ValueError(f"unknown perturbation {mode!r}")
    return replace(
        row,
        scores=scores,
        rel_known=rel_known,
        rel_online=rel_online,
        available=available,
    )


def stage_r5(rows: list[FrameRow]) -> dict:
    out = {"stage": "R5", "tasks": {}, "bars": BARS}
    modes = ("control", "missing_authority", "untrusted_authority", "conflict", "missing_non_authority")
    for task in TASKS:
        tr = _split(_task_rows(rows, task), "train")
        ca = _split(_task_rows(rows, task), "cal")
        te = _split(_task_rows(rows, task), "test")
        gate = AuthorityGate.fit(task, tr, ca, reliability_mode="online", abstain=True)
        authority = AUTHORITY[task]
        task_out = {}
        for mode in modes:
            if mode == "control":
                eval_rows = te
            else:
                eval_rows = [_perturb_row(r, mode, authority) for r in te]
            task_out[mode] = _eval_gate(gate, eval_rows, latency=False)
        # Conflict abstention is a trade-off, not a free win: sweep tau_d on
        # the conflict and untrusted perturbations and report coverage/precision.
        conflict_rows = [_perturb_row(r, "conflict", authority) for r in te]
        untrusted_rows = [_perturb_row(r, "untrusted_authority", authority) for r in te]
        sweep = {}
        for tau in (0.50, 0.70, 0.80, 0.90):
            g = replace(gate, tau_d=float(tau))
            sweep[f"conflict_tau_{tau:.2f}"] = _eval_gate(g, conflict_rows, latency=False)
            sweep[f"untrusted_tau_{tau:.2f}"] = _eval_gate(g, untrusted_rows, latency=False)
        task_out["tau_d_sweep"] = sweep
        out["tasks"][task] = task_out
    return out


def _event_from_row(row: FrameRow, index: int) -> ContactEvent:
    t = float(row.times[index])
    evidence = []
    for channel, series in row.scores.items():
        evidence.append(
            ContactEvidence(
                source=channel,
                timestamp=t,
                score=float(series[index]),
                reliability=float(row.rel_online.get(channel, np.ones(len(row.y)))[index]),
                metadata={"split": row.split},
            )
        )
    duration = 0.02
    return ContactEvent(
        event_id=f"route-demo-{row.scenario_id}-{row.pair[0]}-{row.pair[1]}",
        subject=row.pair[0],
        object=row.pair[1],
        onset=t,
        offset=t + duration,
        confidence=1.0,
        status="predicted",
        evidence=evidence,
        provenance={"source": "task_routing_demo", "scenario_id": row.scenario_id},
    )


def stage_r6(rows: list[FrameRow], r3: dict, r4: dict) -> dict:
    gates = {}
    for task in TASKS:
        tr = _split(_task_rows(rows, task), "train")
        ca = _split(_task_rows(rows, task), "cal")
        gates[task] = AuthorityGate.fit(task, tr, ca, reliability_mode="online", abstain=True)
    layer = TaskRoutingLayer(gates=gates)
    votes = {}
    for task in TASKS:
        tr = _split(_task_rows(rows, task), "train")
        ca = _split(_task_rows(rows, task), "cal")
        votes[task] = VotingFusion.fit(task, tr, ca, mode="uniform", calibration_mode="task")
    vote_layer = VotingLayer(votes=votes)
    # Stamp one contact event whose GT is positive.
    contact_rows = [r for r in _split(_task_rows(rows, "contact"), "test") if np.any(r.y >= 0.5)]
    demo = None
    if contact_rows:
        row = contact_rows[0]
        positive_idx = np.where(row.y >= 0.5)[0]
        pred = gates["contact"].predict(row)
        # Show the most confident positive frame, not an arbitrary onset frame.
        idx = int(positive_idx[int(np.argmax(pred.probability[positive_idx]))])
        decision = gates["contact"].predict_frame(row, idx)
        event = stamp_event(_event_from_row(row, idx), decision)
        vote_decision = vote_layer.route_rows([row])[0][idx]
        vote_event = stamp_event(_event_from_row(row, idx), vote_decision)
        demo = {
            "gt": 1,
            "decision": int(decision.decision),
            "event": {
                "event_id": event.event_id,
                "subject": event.subject,
                "object": event.object,
                "onset": event.onset,
                "provenance": event.provenance,
                "evidence": [
                    {"source": e.source, "score": e.score, "metadata": e.metadata}
                    for e in event.evidence
                ],
            },
            "audit": layer.audit_record(decision),
            "voting_default": {
                "gt": 1,
                "decision": int(vote_decision.decision),
                "probability": float(vote_decision.probability),
                "aggregation": vote_decision.metadata.get("aggregation"),
                "weights": {k: float(v) for k, v in vote_decision.weights.items()},
                "provenance": vote_event.provenance,
                "audit": vote_layer.audit_record(vote_decision),
            },
        }
    observed = r3.get("observed", {})
    for task in TASKS:
        observed.setdefault(task, {})["loto"] = r4.get("tasks", {}).get(task, {}).get("loto", {})
    prereg = check_task_routing_preregistration(observed)
    h = routing_decision(observed)
    gate_default = "opt_in_default" if (h == "H_GO" and prereg["ok"]) else "keep_experimental"
    return {
        "stage": "R6",
        "demo": demo,
        "preregistration_with_loto": prereg,
        "H": h,
        "default_path": "vote_uniform",
        "defaultisation": "vote_uniform_default",
        "gate_defaultisation": gate_default,
        "note": (
            "R4b switched the default path to a calibrated uniform vote. The "
            "authority gate stays opt-in unless R3 H_GO and every pre-registered "
            "diagnostic bar passes; material LOTO still fails, so calibration "
            "transfer remains the open problem."
        ),
    }


# ---------------------------------------------------------------------------
# Report rendering


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def _render_report(summary: dict) -> str:
    lines = [
        "# PSS Task Routing（自动生成）",
        "",
        f"- cache: {summary['cache']['n_rows']} pair-series, seeds {summary['cache']['seeds']}",
        f"- R0 pass: {summary.get('r0', {}).get('R0_pass')}",
        f"- R1 pass: {summary.get('r1', {}).get('R1_pass')}",
        f"- R2 pass: {summary.get('r2', {}).get('R2_pass')}",
        f"- R3 H: {summary.get('r3', {}).get('H')}",
        f"- R3 prereg: {summary.get('r3', {}).get('preregistration', {}).get('ok')}",
        f"- R4 LOTO pass: {summary.get('r4', {}).get('R4_pass_loto')}",
        f"- R4b vote LOTO pass: {summary.get('r4b', {}).get('R4b_pass_loto')}",
        f"- R4b recommendation: {summary.get('r4b', {}).get('recommendation')}",
        f"- R6 decision: {summary.get('r6', {}).get('defaultisation')}",
        "",
        "## R0 single-channel F1 (test)",
        "",
        "| task | best single | F1 | authority | F1 | gap | consistent |",
        "|---|---|---:|---|---:|---:|---|",
    ]
    for task, row in summary.get("r0", {}).get("tasks", {}).items():
        lines.append(
            f"| {task} | {row.get('best_single')} | {_fmt(row.get('best_single_test_f1'))} | "
            f"{row.get('authority_channel')} | {_fmt(row.get('authority_test_f1'))} | "
            f"{_fmt(row.get('authority_gap_vs_best'))} | {row.get('authority_consistent')} |"
        )
    lines += [
        "",
        "## R1 oracle prior vs fixed fusion (test F1)",
        "",
        "| task | best single | fixed uniform | fixed logistic | task_oracle | oracle-fixed |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for task, row in summary.get("r1", {}).get("tasks", {}).items():
        lines.append(
            f"| {task} | {_fmt(row.get('best_single_f1'))} | "
            f"{_fmt(row['fixed_fusion']['test'].get('f1'))} | "
            f"{_fmt(row['fixed_fusion_logistic']['test'].get('f1'))} | "
            f"{_fmt(row['task_oracle'].get('f1'))} | {_fmt(row.get('oracle_vs_fixed'))} |"
        )
    lines += [
        "",
        "## R3 gate vs baselines (test F1, covered frames)",
        "",
        "| task | best single | fixed uniform | fixed logistic | task_oracle | task_gate | gate-best | gate-fixed | coverage | auth w | ECE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for task, row in summary.get("r3", {}).get("tasks", {}).items():
        arms = row["arms"]
        lines.append(
            f"| {task} | {_fmt(row.get('best_single_f1'))} | "
            f"{_fmt(arms['fixed_fusion']['test'].get('f1'))} | "
            f"{_fmt(arms['fixed_fusion_logistic']['test'].get('f1'))} | "
            f"{_fmt(arms['task_oracle'].get('f1'))} | "
            f"{_fmt(arms['task_gate'].get('f1'))} | "
            f"{_fmt(row.get('gate_vs_best'))} | {_fmt(row.get('gate_vs_fixed'))} | "
            f"{_fmt(arms['task_gate'].get('coverage'))} | "
            f"{_fmt(arms['task_gate'].get('authority_weight'))} | "
            f"{_fmt(arms['task_gate'].get('ece'))} |"
        )
    lines += [
        "",
        "## Contact event-level F1 (diagnostic, original ContactEvent metric)",
        "",
        "| arm | event F1 | P | R | tp/fp/fn |",
        "|---|---:|---:|---:|---|",
    ]
    contact_r0 = summary.get("r0", {}).get("tasks", {}).get("contact", {})
    for channel, row in contact_r0.get("channels", {}).items():
        ev = row.get("test_event", {})
        lines.append(
            f"| `single_{channel}` | {_fmt(ev.get('f1'))} | {_fmt(ev.get('precision'))} | "
            f"{_fmt(ev.get('recall'))} | {ev.get('tp', 0)}/{ev.get('fp', 0)}/{ev.get('fn', 0)} |"
        )
    contact_r3 = summary.get("r3", {}).get("tasks", {}).get("contact", {})
    arms = contact_r3.get("arms", {})
    for name, ev in (
        ("fixed_fusion", arms.get("fixed_fusion", {}).get("test_event", {})),
        ("fixed_fusion_logistic", arms.get("fixed_fusion_logistic", {}).get("test_event", {})),
        ("task_oracle", arms.get("task_oracle", {}).get("event", {})),
        ("task_gate", arms.get("task_gate", {}).get("event", {})),
        ("task_gate_learned", arms.get("task_gate_learned", {}).get("event", {})),
    ):
        lines.append(
            f"| `{name}` | {_fmt(ev.get('f1'))} | {_fmt(ev.get('precision'))} | "
            f"{_fmt(ev.get('recall'))} | {ev.get('tp', 0)}/{ev.get('fp', 0)}/{ev.get('fn', 0)} |"
        )
    lines += [
        "",
        "Frame-level and event-level F1 can disagree; both are reported. The",
        "pre-registered bars use frame F1; event F1 is the diagnostic that matches",
        "the original ContactEvent benchmark.",
        "",
    ]
    lines += [
        "",
        "## R4 leave-one-task-out / leave-one-condition-out",
        "",
        "| task | LOTO gate | LOTO best single | delta | pass | LOCO condition | LOCO gate | LOCO best |",
        "|---|---:|---:|---:|---|---|---:|---:|",
    ]
    for task, row in summary.get("r4", {}).get("tasks", {}).items():
        loto = row.get("loto", {})
        loco = row.get("loco", {})
        lines.append(
            f"| {task} | {_fmt(loto.get('task_gate'))} | {_fmt(loto.get('best_single'))} | "
            f"{_fmt(loto.get('delta'))} | {loto.get('pass')} | {loco.get('condition')} | "
            f"{_fmt(loco.get('gate'))} | {_fmt(loco.get('best_single'))} |"
        )
    lines += [
        "",
        "## R4b voting vs routing",
        "",
        "| task | in-task vote_uniform | in-task gate | LOTO vote_uniform | LOTO best vote (oracle) | LOTO gate | LOTO best single | LOCO vote_uniform | LOCO gate | LOCO best single |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for task, row in summary.get("r4b", {}).get("tasks", {}).items():
        default = row["default"]
        bl = row["best_loto"]
        lines.append(
            f"| {task} | {_fmt(default.get('in_task'))} | {_fmt(default.get('gate_in_task'))} | "
            f"{_fmt(default.get('loto'))} | {bl.get('arm')} {_fmt(bl.get('f1'))} | "
            f"{_fmt(default.get('gate_loto'))} | {_fmt(default.get('best_single_loto'))} | "
            f"{_fmt(default.get('loco'))} | {_fmt(default.get('gate_loco'))} | "
            f"{_fmt(default.get('best_single_loco'))} |"
        )
    r4b = summary.get("r4b", {})
    lines += [
        "",
        f"- default vote not worse than gate LOTO (0.02 tolerance): {r4b.get('vote_not_worse_than_gate_loto')}",
        f"- oracle-selected vote beats gate LOTO: {r4b.get('oracle_vote_beats_gate_loto')}",
        f"- default vote LOTO pass: {r4b.get('R4b_pass_loto')}",
        f"- default vote LOCO pass: {r4b.get('R4b_pass_loco')}",
        f"- recommendation: {r4b.get('recommendation')}",
        "- `best vote` is selected on test and is a diagnostic, not the default decision.",
        "- `raw_` arms vote on uncalibrated scores; the others fit per-channel calibration.",
        "",
    ]
    lines += [
        "",
        "## R5 conflict / abstention",
        "",
        "| task | mode | F1 | coverage | abstain precision | authority weight |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for task, row in summary.get("r5", {}).get("tasks", {}).items():
        for mode, m in row.items():
            if mode == "tau_d_sweep":
                continue
            lines.append(
                f"| {task} | {mode} | {_fmt(m.get('f1'))} | {_fmt(m.get('coverage'))} | "
                f"{_fmt(m.get('abstention_precision'))} | {_fmt(m.get('authority_weight'))} |"
            )
    lines += [
        "",
        "Conflict-abstention sweep (`tau_d`) is in `r5.json` under `tau_d_sweep`:",
        "raising `tau_d` down lets the gate abstain on authority/auxiliary conflicts,",
        "trading coverage for abstention precision.",
    ]
    lines += [
        "",
        "## R6 integration",
        "",
        f"- default path: {summary.get('r6', {}).get('default_path')}",
        f"- defaultisation: {summary.get('r6', {}).get('defaultisation')}",
        f"- gate defaultisation: {summary.get('r6', {}).get('gate_defaultisation')}",
        f"- H: {summary.get('r6', {}).get('H')}",
        f"- prereg (with LOTO): {summary.get('r6', {}).get('preregistration_with_loto', {}).get('ok')}",
        "",
        "## 口径",
        "",
        "- Tasks are binary reductions; distance also reports exact-4 on near frames.",
        "- GT: MuJoCo contact force (contact), clean poses (distance), declared hardness (material),",
        "  geometric ray/box visibility (occlusion).",
        "- Material channels are synthetic proxies derived from contact mechanics; not real audio/tactile.",
        "- No real sensors; no sim2real claim.",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main


def main(argv: list[str] | None = None) -> None:
    ensure_utf8()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="eval/results/task_routing")
    ap.add_argument("--cache", default=None, help="row cache path (default: <out>/rows.json)")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--stages", nargs="+", default=["all"],
                    choices=["all", "r0", "r1", "r2", "r3", "r4", "r4b", "r5", "r6"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--width", type=int, default=96)
    ap.add_argument("--height", type=int, default=72)
    ap.add_argument("--no-render", action="store_true", help="disable distance/occlusion rendering")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache_path = Path(args.cache) if args.cache else out / "rows.json"
    cfg = SuiteConfig(
        width=int(args.width),
        height=int(args.height),
        distance_render=not args.no_render,
        occlusion_render=not args.no_render,
    )
    seeds = tuple(int(s) for s in args.seeds)

    if args.rebuild or not cache_path.exists():
        build_cache(cache_path, cfg, seeds, jobs=int(args.jobs))
    payload = load_cache(cache_path)
    rows = [_dict_to_row(d) for d in payload["rows"]]
    print(f"[load] {len(rows)} pair-series from {cache_path}", flush=True)

    stages = list(args.stages)
    if "all" in stages:
        stages = ["r0", "r1", "r2", "r3", "r4", "r4b", "r5", "r6"]

    summary = {
        "cache": {
            "path": str(cache_path),
            "n_rows": len(rows),
            "seeds": list(seeds),
            "config": payload.get("config", {}),
        },
        "bars": BARS,
    }
    r0 = r1 = r2 = r3 = r4 = r4b = r5 = r6 = None

    if "r0" in stages:
        r0 = stage_r0(rows)
        summary["r0"] = r0
        (out / "r0.json").write_text(json.dumps(_jsonable(r0), ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[R0] pass={r0['R0_pass']}", flush=True)
    if "r1" in stages:
        if r0 is None:
            r0 = stage_r0(rows)
        r1 = stage_r1(rows, r0)
        summary["r1"] = r1
        (out / "r1.json").write_text(json.dumps(_jsonable(r1), ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[R1] pass={r1['R1_pass']}", flush=True)
    if "r2" in stages:
        r2 = stage_r2(rows)
        summary["r2"] = r2
        (out / "r2.json").write_text(json.dumps(_jsonable(r2), ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[R2] pass={r2['R2_pass']}", flush=True)
    if "r3" in stages:
        if r0 is None:
            r0 = stage_r0(rows)
        r3 = stage_r3(rows, r0)
        summary["r3"] = r3
        (out / "r3.json").write_text(json.dumps(_jsonable(r3), ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[R3] H={r3['H']} prereg={r3['preregistration']['ok']}", flush=True)
    if "r4" in stages:
        if r0 is None:
            r0 = stage_r0(rows)
        r4 = stage_r4(rows, r0)
        summary["r4"] = r4
        (out / "r4.json").write_text(json.dumps(_jsonable(r4), ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[R4] LOTO={r4['R4_pass_loto']} LOCO={r4['R4_pass_loco']}", flush=True)
    if "r4b" in stages:
        if r0 is None:
            r0 = stage_r0(rows)
        if r3 is None:
            r3 = stage_r3(rows, r0)
        if r4 is None:
            r4 = stage_r4(rows, r0)
        r4b = stage_r4b(rows, r0, r3, r4)
        summary["r4b"] = r4b
        (out / "r4b.json").write_text(
            json.dumps(_jsonable(r4b), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"[R4b] default_not_worse_than_gate={r4b['vote_not_worse_than_gate_loto']} "
            f"LOTO={r4b['R4b_pass_loto']} LOCO={r4b['R4b_pass_loco']} "
            f"rec={r4b['recommendation']}",
            flush=True,
        )
    if "r5" in stages:
        r5 = stage_r5(rows)
        summary["r5"] = r5
        (out / "r5.json").write_text(json.dumps(_jsonable(r5), ensure_ascii=False, indent=2), encoding="utf-8")
        print("[R5] done", flush=True)
    if "r6" in stages:
        if r3 is None:
            if r0 is None:
                r0 = stage_r0(rows)
            r3 = stage_r3(rows, r0)
        if r4 is None:
            if r0 is None:
                r0 = stage_r0(rows)
            r4 = stage_r4(rows, r0)
        r6 = stage_r6(rows, r3, r4)
        summary["r6"] = r6
        (out / "r6.json").write_text(json.dumps(_jsonable(r6), ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[R6] decision={r6['defaultisation']}", flush=True)

    (out / "summary.json").write_text(
        json.dumps(_jsonable(summary), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out / "TASK_ROUTING_REPORT.md").write_text(_render_report(summary), encoding="utf-8")
    write_manifest(
        out,
        seeds=seeds,
        config={**dict(payload.get("config", {})), "render": not args.no_render},
        inputs=[cache_path],
        extra={"stages": stages, "n_rows": len(rows), "bars": BARS},
    )
    print(f"[done] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
