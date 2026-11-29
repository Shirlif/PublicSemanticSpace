"""Cross-task calibration transfer for the routing vote (I1, mechanism-only).

The experiment asks one question: when the calibrated uniform vote is fitted on
*other* tasks (leave-one-task-out), can a source-task hierarchical calibration
prior plus a small labelled target refit recover the F1 lost by the current
pooled 1-D logistic?

Arms
----
``per_task``
    The current in-task estimator: one 1-D logistic per channel on the target
    task's train split, uniform vote, threshold on the target cal split.
``pooled``
    The R4b leave-one-task-out estimator: one 1-D logistic per channel on the
    pooled train split of the other three tasks, threshold on their pooled cal
    split.  This reproduces contact 0.647 / material 0.250.
``hier_shrink``
    A hierarchical logistic per channel: shared slope, one random intercept per
    source task.  At k=0 the target score distribution is aligned to the source
    distribution by an unlabelled quantile map (the degeneration named in I1).
    With k>0 labelled target frames, the shared slope is applied to the **raw**
    target logits and the target intercept is a MAP estimate under the source
    intercept prior; the slope stays shared.  Threshold: source cal for k=0,
    target cal for k>0.
``quantile_k0``
    The pooled calibration plus the same unlabelled quantile alignment.  This
    isolates the alignment mechanism from the hierarchy.

Protocol invariants
-------------------
* Only train/cal rows are used to fit or select anything; the test split is
  evaluated once by the runner.
* The k labelled frames are drawn from the target cal split (deterministic,
  class-balanced, scenario-spread) and *the whole target cal split* is used to
  select the threshold for k>0.  This is an optimistic protocol for the k-shot
  arm and is stated in the report.
* No target labels are touched by ``pooled``, ``quantile_k0`` or
  ``hier_shrink`` at k=0, including threshold selection.
* The vote is always uniform over available channels.  The only changed object
  is the calibration estimator, never the vote or the channel set.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .gate import (
    ChannelCalibration,
    FrameRow,
    _logit,
    _select_threshold,
    _sigmoid,
    _stack_rows,
    binary_metrics,
    expected_calibration_error,
    fit_channel_calibration,
)
from .model import task_spec

_EPS = 1e-4
_SLOPE_MIN = 1e-3
_SLOPE_MAX = 50.0
_INTERCEPT_MIN = -50.0
_INTERCEPT_MAX = 50.0


# ---------------------------------------------------------------------------
# small numerical helpers


def _clean_logits(scores) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    x = _logit(s)
    return x[np.isfinite(x)]


def _auc(y, scores) -> float | None:
    """Rank AUC (Mann-Whitney), used only for mechanism diagnostics."""
    y = np.asarray(y, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    keep = np.isfinite(y) & np.isfinite(s)
    y, s = y[keep], s[keep]
    n_pos = int(np.sum(y >= 0.5))
    n_neg = int(np.sum(y < 0.5))
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    # Average ranks for ties.
    sorted_s = s[order]
    i = 0
    while i < len(sorted_s):
        j = i + 1
        while j < len(sorted_s) and sorted_s[j] == sorted_s[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = np.mean(ranks[order[i:j]])
        i = j
    rank_sum = float(np.sum(ranks[y >= 0.5]))
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


# ---------------------------------------------------------------------------
# hierarchical calibration


@dataclass
class HierarchicalChannelCalibration:
    """Shared slope + per-source-task intercept, in logit space."""

    channel: str
    slope: float = 1.0
    task_intercepts: dict[str, float] = field(default_factory=dict)
    prior_mean: float = 0.0
    prior_sd: float = 1.5
    source_tasks: tuple[str, ...] = ()
    source_logits: np.ndarray = field(default_factory=lambda: np.zeros(0))
    n_frames: int = 0
    fallback: bool = False

    def intercept_for(self, task: str | None) -> float:
        if task is not None and task in self.task_intercepts:
            return float(self.task_intercepts[task])
        return float(self.prior_mean)

    def probability(self, scores, *, intercept: float | None = None,
                    task: str | None = None) -> np.ndarray:
        b = self.intercept_for(task) if intercept is None else float(intercept)
        return _sigmoid(self.slope * _logit(scores) + b)

    def as_dict(self) -> dict:
        return {
            "channel": self.channel,
            "slope": float(self.slope),
            "task_intercepts": {k: float(v) for k, v in self.task_intercepts.items()},
            "prior_mean": float(self.prior_mean),
            "prior_sd": float(self.prior_sd),
            "source_tasks": list(self.source_tasks),
            "n_frames": int(self.n_frames),
            "fallback": bool(self.fallback),
        }


def _gather_channel(rows: list[FrameRow], channel: str):
    xs, ys, ts = [], [], []
    for row in rows:
        if channel not in row.scores:
            continue
        s = np.asarray(row.scores[channel], dtype=np.float64)
        y = np.asarray(row.y, dtype=np.float64)
        keep = np.isfinite(s) & np.isfinite(y)
        if not keep.any():
            continue
        xs.append(_logit(s[keep]))
        ys.append(y[keep])
        ts.extend([row.task] * int(keep.sum()))
    if not xs:
        return np.zeros(0), np.zeros(0), []
    return np.concatenate(xs), np.concatenate(ys), ts


def fit_hierarchical_calibration(
    rows: list[FrameRow],
    channel: str,
    *,
    slope_prior_mean: float = 1.0,
    slope_ridge: float = 0.25,
    intercept_ridge: float = 0.02,
    prior_sd_floor: float = 1.5,
    prior_sd_cap: float = 5.0,
    n_iter: int = 200,
) -> HierarchicalChannelCalibration:
    """Fit ``p = sigmoid(a * logit(s) + b_task)`` on pooled source rows.

    ``a`` gets a Gaussian prior centred at 1 with variance ``1/slope_ridge``;
    each ``b_task`` gets a weak zero-centred prior.  The empirical spread of the
    source intercepts sets the target prior sd (floored, because many channels
    occur in only one source task).
    """
    x, y, task_ids = _gather_channel(rows, channel)
    tasks = tuple(sorted(set(task_ids)))
    if len(x) < 4 or len(tasks) == 0:
        return HierarchicalChannelCalibration(channel=channel, source_tasks=tasks,
                                              n_frames=int(len(x)), fallback=True)
    n_pos = int(np.sum(y >= 0.5))
    n_neg = int(np.sum(y < 0.5))
    if n_pos < 2 or n_neg < 2:
        return HierarchicalChannelCalibration(
            channel=channel,
            slope=1.0,
            task_intercepts={t: 0.0 for t in tasks},
            prior_mean=0.0,
            prior_sd=float(prior_sd_floor),
            source_tasks=tasks,
            source_logits=x,
            n_frames=int(len(x)),
            fallback=True,
        )

    n_tasks = len(tasks)
    task_index = {t: i for i, t in enumerate(tasks)}
    onehot = np.zeros((len(x), n_tasks), dtype=np.float64)
    for i, t in enumerate(task_ids):
        onehot[i, task_index[t]] = 1.0
    Z = np.column_stack([x, onehot])
    w = np.zeros(1 + n_tasks, dtype=np.float64)
    w[0] = float(slope_prior_mean)

    penalty = np.full(1 + n_tasks, float(intercept_ridge), dtype=np.float64)
    penalty[0] = float(slope_ridge)
    prior_grad = np.zeros_like(w)
    prior_grad[0] = float(slope_ridge) * (w[0] - float(slope_prior_mean))

    for _ in range(int(n_iter)):
        eta = Z @ w
        p = _sigmoid(eta)
        weight = p * (1.0 - p) + 1e-9
        grad = Z.T @ (p - y) + prior_grad
        hess = (Z * weight[:, None]).T @ Z + np.diag(penalty)
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hess, grad, rcond=None)[0]
        w -= step
        w[0] = float(np.clip(w[0], _SLOPE_MIN, _SLOPE_MAX))
        w[1:] = np.clip(w[1:], _INTERCEPT_MIN, _INTERCEPT_MAX)
        prior_grad[0] = float(slope_ridge) * (w[0] - float(slope_prior_mean))
        if float(np.max(np.abs(step))) < 1e-10:
            break

    if not np.isfinite(w).all():
        return HierarchicalChannelCalibration(
            channel=channel,
            slope=1.0,
            task_intercepts={t: 0.0 for t in tasks},
            prior_mean=0.0,
            prior_sd=float(prior_sd_floor),
            source_tasks=tasks,
            source_logits=x,
            n_frames=int(len(x)),
            fallback=True,
        )

    intercepts = {t: float(w[1 + task_index[t]]) for t in tasks}
    values = np.asarray([intercepts[t] for t in tasks], dtype=np.float64)
    prior_mean = float(values.mean())
    if n_tasks >= 2:
        spread = float(np.std(values, ddof=1))
    else:
        spread = float(prior_sd_floor)
    prior_sd = float(np.clip(spread, prior_sd_floor, prior_sd_cap))
    return HierarchicalChannelCalibration(
        channel=channel,
        slope=float(w[0]),
        task_intercepts=intercepts,
        prior_mean=prior_mean,
        prior_sd=prior_sd,
        source_tasks=tasks,
        source_logits=x,
        n_frames=int(len(x)),
        fallback=False,
    )


def fit_target_intercept(
    slope: float,
    x,
    y,
    *,
    prior_mean: float,
    prior_sd: float,
    n_iter: int = 100,
) -> float:
    """MAP estimate of the target intercept under a Gaussian source prior."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    tau2 = max(float(prior_sd), 1e-6) ** 2
    b = float(prior_mean)
    for _ in range(int(n_iter)):
        p = _sigmoid(slope * x + b)
        grad = -float(np.sum(y - p)) + (b - prior_mean) / tau2
        hess = float(np.sum(p * (1.0 - p))) + 1.0 / tau2
        if abs(hess) < 1e-12:
            break
        step = grad / hess
        b -= step
        b = float(np.clip(b, _INTERCEPT_MIN, _INTERCEPT_MAX))
        if abs(step) < 1e-10:
            break
    return b


# ---------------------------------------------------------------------------
# unlabelled quantile alignment


@dataclass
class QuantileMap:
    """Monotone map from a target score distribution to a source distribution."""

    levels: np.ndarray
    target_values: np.ndarray
    source_values: np.ndarray
    degenerate: bool = False

    def apply(self, scores) -> np.ndarray:
        x = _logit(scores)
        if self.degenerate or len(self.target_values) < 2:
            return np.full_like(x, float(np.median(self.source_values)))
        pct = np.interp(x, self.target_values, self.levels)
        return np.interp(pct, self.levels, self.source_values)

    def as_dict(self) -> dict:
        return {
            "degenerate": bool(self.degenerate),
            "n_levels": int(len(self.levels)),
            "target_range": [
                float(self.target_values.min()) if len(self.target_values) else None,
                float(self.target_values.max()) if len(self.target_values) else None,
            ],
            "source_range": [
                float(self.source_values.min()) if len(self.source_values) else None,
                float(self.source_values.max()) if len(self.source_values) else None,
            ],
        }


def fit_quantile_map(
    source_logits,
    target_logits,
    *,
    n_levels: int = 99,
    q_min: float = 0.01,
    q_max: float = 0.99,
) -> QuantileMap:
    levels = np.linspace(float(q_min), float(q_max), int(n_levels))
    src = np.asarray(source_logits, dtype=np.float64)
    tgt = np.asarray(target_logits, dtype=np.float64)
    src = src[np.isfinite(src)]
    tgt = tgt[np.isfinite(tgt)]
    if len(src) < 2 or len(tgt) < 2:
        vals = src if len(src) else np.zeros(1)
        return QuantileMap(levels=levels, target_values=np.zeros(0),
                           source_values=vals, degenerate=True)
    source_values = np.quantile(src, levels)
    target_values = np.quantile(tgt, levels)
    degenerate = bool(
        np.ptp(target_values) < 1e-9 or np.ptp(source_values) < 1e-9
    )
    # ``np.interp`` needs strictly increasing xp; collapse duplicate quantiles.
    keep = np.concatenate([[True], np.diff(target_values) > 1e-12])
    return QuantileMap(
        levels=levels[keep],
        target_values=target_values[keep],
        source_values=source_values[keep],
        degenerate=degenerate,
    )


# ---------------------------------------------------------------------------
# k-shot sampling


@dataclass
class LabeledFrame:
    row_index: int
    frame_index: int
    label: float
    task: str
    scenario_id: str


def sample_labeled_frames(
    cal_rows: list[FrameRow],
    k: int,
    *,
    seed: int = 20261129,
) -> tuple[list[LabeledFrame], int]:
    """Draw up to ``k`` labelled frames, class-balanced and scenario-spread.

    The sampler is deterministic for a given ``seed``.  Positives and negatives
    are interleaved; within a class, frames are taken round-robin over
    scenarios so a single pair-series cannot dominate the k-shot set.
    """
    if k <= 0:
        return [], 0
    pool_pos: list[LabeledFrame] = []
    pool_neg: list[LabeledFrame] = []
    for ri, row in enumerate(cal_rows):
        y = np.asarray(row.y, dtype=np.float64)
        for fi, value in enumerate(y):
            if not np.isfinite(value):
                continue
            item = LabeledFrame(ri, fi, float(value), row.task, row.scenario_id)
            (pool_pos if value >= 0.5 else pool_neg).append(item)

    rng = np.random.default_rng(int(seed))

    def spread(pool: list[LabeledFrame]) -> list[LabeledFrame]:
        by_scenario: dict[str, list[LabeledFrame]] = {}
        for item in pool:
            by_scenario.setdefault(item.scenario_id, []).append(item)
        keys = sorted(by_scenario)
        rng.shuffle(keys)
        for key in keys:
            order = rng.permutation(len(by_scenario[key]))
            by_scenario[key] = [by_scenario[key][i] for i in order]
        out: list[LabeledFrame] = []
        cursor = 0
        while any(by_scenario[key] for key in keys):
            key = keys[cursor % len(keys)]
            if by_scenario[key]:
                out.append(by_scenario[key].pop(0))
            cursor += 1
        return out

    pos = spread(pool_pos)
    neg = spread(pool_neg)
    chosen: list[LabeledFrame] = []
    want_pos = k // 2
    want_neg = k - want_pos
    # Interleave so a small k does not become single-class when both exist.
    pi = ni = 0
    while len(chosen) < k and (pi < len(pos) or ni < len(neg)):
        if pi < len(pos) and (pi < want_pos or ni >= len(neg)):
            chosen.append(pos[pi]); pi += 1
        elif ni < len(neg):
            chosen.append(neg[ni]); ni += 1
        else:
            break
    return chosen[:k], len(chosen[:k])


# ---------------------------------------------------------------------------
# one fitted arm


@dataclass
class CalibrationTransferFit:
    task: str
    arm: str
    k: int
    threshold: float
    channels: tuple[str, ...]
    calibrations: dict[str, ChannelCalibration] = field(default_factory=dict)
    hierarchical: dict[str, HierarchicalChannelCalibration] = field(default_factory=dict)
    quantile_maps: dict[str, QuantileMap] = field(default_factory=dict)
    target_intercepts: dict[str, float] = field(default_factory=dict)
    reference_logits: dict[str, np.ndarray] = field(default_factory=dict)
    k_effective: int = 0
    uses_target_labels: bool = False
    selection: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)

    # -- per-channel probabilities -----------------------------------------

    def _target_channel_prob(self, row: FrameRow, channel: str) -> np.ndarray:
        scores = np.asarray(row.scores[channel], dtype=np.float64)
        if self.arm in ("per_task", "pooled"):
            return self.calibrations[channel].apply(scores)
        if self.arm == "quantile_k0":
            mapped = self.quantile_maps[channel].apply(scores)
            cal = self.calibrations[channel]
            return _sigmoid(cal.a * mapped + cal.b)
        if self.arm == "hier_shrink":
            h = self.hierarchical[channel]
            if self.k == 0:
                mapped = self.quantile_maps[channel].apply(scores)
                return _sigmoid(h.slope * mapped + h.prior_mean)
            b = self.target_intercepts.get(channel, h.prior_mean)
            # k>0: the labelled target frames estimate the intercept directly;
            # the k=0 quantile map is deliberately not applied here (I1 says
            # alignment is the *zero-shot* degeneration).
            return _sigmoid(h.slope * _logit(scores) + b)
        raise ValueError(f"unknown arm {self.arm!r}")

    def _source_channel_prob(self, row: FrameRow, channel: str) -> np.ndarray:
        """Probability for threshold selection on the source cal split."""
        scores = np.asarray(row.scores[channel], dtype=np.float64)
        if self.arm in ("pooled", "quantile_k0"):
            return self.calibrations[channel].apply(scores)
        if self.arm == "hier_shrink":
            h = self.hierarchical[channel]
            return _sigmoid(h.slope * _logit(scores) + h.intercept_for(row.task))
        raise ValueError(f"{self.arm} has no source-domain mapping")

    def _fuse(self, rows: list[FrameRow], *, domain: str) -> tuple[np.ndarray, np.ndarray]:
        ys, ps = [], []
        fn = self._target_channel_prob if domain == "target" else self._source_channel_prob
        for row in rows:
            available = [c for c in self.channels if c in row.scores]
            if not available:
                continue
            y = np.asarray(row.y, dtype=np.float64)
            valid = np.isfinite(y)
            if not valid.any():
                continue
            probs = np.stack([fn(row, c) for c in available], axis=1)
            fused = probs.mean(axis=1)
            ys.append(y[valid])
            ps.append(fused[valid])
        if not ys:
            return np.zeros(0), np.zeros(0)
        return np.concatenate(ys), np.concatenate(ps)

    def predict(self, rows: list[FrameRow]) -> tuple[np.ndarray, np.ndarray]:
        return self._fuse(rows, domain="target")

    def predict_by_scenario(self, rows: list[FrameRow]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        out: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        for row in rows:
            available = [c for c in self.channels if c in row.scores]
            if not available:
                continue
            y = np.asarray(row.y, dtype=np.float64)
            valid = np.isfinite(y)
            if not valid.any():
                continue
            probs = np.stack([self._target_channel_prob(row, c) for c in available], axis=1)
            out.setdefault(row.scenario_id, []).append(
                (y[valid], probs.mean(axis=1)[valid])
            )
        return {
            key: (np.concatenate([v[0] for v in vals]), np.concatenate([v[1] for v in vals]))
            for key, vals in out.items()
        }

    def support_coverage(self, rows: list[FrameRow]) -> float | None:
        """Fraction of frames whose scores lie in the reference 1-99% support."""
        total = 0
        inside = 0
        for row in rows:
            available = [c for c in self.channels if c in row.scores]
            if not available:
                continue
            n = len(row.y)
            mask = np.isfinite(np.asarray(row.y, dtype=np.float64))
            total += int(mask.sum())
            ok = np.ones(n, dtype=bool)
            for channel in available:
                ref = self.reference_logits.get(channel)
                if ref is None or len(ref) < 2:
                    continue
                lo, hi = np.quantile(ref, [0.01, 0.99])
                x = _logit(row.scores[channel])
                ok &= (x >= lo) & (x <= hi)
            inside += int(np.sum(ok & mask))
        if total == 0:
            return None
        return float(inside / total)

    def evaluate(self, rows: list[FrameRow]) -> dict:
        y, p = self.predict(rows)
        metrics = binary_metrics(y, p, threshold=self.threshold)
        metrics["ece"] = expected_calibration_error(y, p)
        # No abstention in the vote: coverage is 1.0 by construction.
        metrics["coverage"] = 1.0
        metrics["reference_support_coverage"] = self.support_coverage(rows)
        metrics["n_scenarios"] = len({r.scenario_id for r in rows})
        metrics["n_pos"] = int(np.sum(y >= 0.5))
        metrics["n_frames"] = int(len(y))
        metrics["threshold"] = float(self.threshold)
        metrics["arm"] = self.arm
        metrics["k"] = int(self.k)
        metrics["k_effective"] = int(self.k_effective)
        metrics["uses_target_labels"] = bool(self.uses_target_labels)
        # Per-test-seed F1, for a seed-level mean +/- std independent of the
        # cluster bootstrap.
        by_seed: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        for row in rows:
            seed = (row.metadata or {}).get("seed")
            if seed is None:
                continue
            available = [c for c in self.channels if c in row.scores]
            if not available:
                continue
            yv = np.asarray(row.y, dtype=np.float64)
            valid = np.isfinite(yv)
            if not valid.any():
                continue
            probs = np.stack([self._target_channel_prob(row, c) for c in available], axis=1)
            by_seed.setdefault(int(seed), []).append((yv[valid], probs.mean(axis=1)[valid]))
        seed_f1 = []
        for seed in sorted(by_seed):
            vals = by_seed[seed]
            yy = np.concatenate([v[0] for v in vals])
            pp = np.concatenate([v[1] for v in vals])
            seed_f1.append(float(binary_metrics(yy, pp, threshold=self.threshold)["f1"]))
        metrics["seed_f1"] = {int(s): float(v) for s, v in zip(sorted(by_seed), seed_f1)}
        metrics["seed_f1_mean"] = float(np.mean(seed_f1)) if seed_f1 else None
        metrics["seed_f1_std"] = float(np.std(seed_f1, ddof=1)) if len(seed_f1) > 1 else 0.0
        return metrics

    def as_dict(self) -> dict:
        return {
            "task": self.task,
            "arm": self.arm,
            "k": int(self.k),
            "threshold": float(self.threshold),
            "channels": list(self.channels),
            "uses_target_labels": bool(self.uses_target_labels),
            "k_effective": int(self.k_effective),
            "calibrations": {c: v.as_dict() for c, v in self.calibrations.items()},
            "hierarchical": {c: v.as_dict() for c, v in self.hierarchical.items()},
            "quantile_maps": {c: v.as_dict() for c, v in self.quantile_maps.items()},
            "target_intercepts": {c: float(v) for c, v in self.target_intercepts.items()},
            "selection": self.selection,
            "diagnostics": self.diagnostics,
        }


# ---------------------------------------------------------------------------
# fitting entry points


def _threshold_for(fit: CalibrationTransferFit, rows: list[FrameRow], *,
                   domain: str) -> tuple[float, dict]:
    y, p = fit._fuse(rows, domain=domain)
    if len(y) == 0:
        return 0.5, {"f1": None}
    return _select_threshold(y, p)


def fit_calibration_transfer(
    task: str,
    source_train: list[FrameRow],
    source_cal: list[FrameRow],
    target_train: list[FrameRow],
    target_cal: list[FrameRow],
    *,
    arm: str,
    k: int = 0,
    seed: int = 20261129,
    channels: tuple[str, ...] | None = None,
    hierarchy: dict | None = None,
    threshold_domain: str | None = None,
) -> CalibrationTransferFit:
    """Fit one arm.  Test rows are never accepted here."""
    spec = task_spec(task)
    chans = tuple(channels or spec.available)
    hp = {
        "slope_prior_mean": 1.0,
        "slope_ridge": 0.25,
        "intercept_ridge": 0.02,
        "prior_sd_floor": 1.5,
        "prior_sd_cap": 5.0,
    }
    hp.update(hierarchy or {})

    fit = CalibrationTransferFit(task=task, arm=arm, k=int(k), threshold=0.5,
                                 channels=chans)

    if arm == "per_task":
        fit.calibrations = {
            c: fit_channel_calibration(*_stack_rows(target_train, c), channel=c)
            for c in chans
        }
        fit.reference_logits = {
            c: _clean_logits([s for r in target_train if c in r.scores
                              for s in r.scores[c]])
            for c in chans
        }
        fit.uses_target_labels = True
        domain = "target"
        rows_for_threshold = target_cal
    elif arm == "pooled":
        fit.calibrations = {
            c: fit_channel_calibration(*_stack_rows(source_train, c), channel=c)
            for c in chans
        }
        fit.reference_logits = {
            c: _clean_logits([s for r in source_train if c in r.scores
                              for s in r.scores[c]])
            for c in chans
        }
        fit.uses_target_labels = False
        domain = "source"
        rows_for_threshold = source_cal
    elif arm == "quantile_k0":
        fit.calibrations = {
            c: fit_channel_calibration(*_stack_rows(source_train, c), channel=c)
            for c in chans
        }
        fit.reference_logits = {
            c: _clean_logits([s for r in source_train if c in r.scores
                              for s in r.scores[c]])
            for c in chans
        }
        for c in chans:
            target_ref = _clean_logits(
                [s for r in target_cal if c in r.scores for s in r.scores[c]]
            )
            fit.quantile_maps[c] = fit_quantile_map(fit.reference_logits[c], target_ref)
        fit.uses_target_labels = False
        domain = "source"
        rows_for_threshold = source_cal
    elif arm == "hier_shrink":
        fit.hierarchical = {
            c: fit_hierarchical_calibration(
                source_train, c,
                slope_prior_mean=hp["slope_prior_mean"],
                slope_ridge=hp["slope_ridge"],
                intercept_ridge=hp["intercept_ridge"],
                prior_sd_floor=hp["prior_sd_floor"],
                prior_sd_cap=hp["prior_sd_cap"],
            )
            for c in chans
        }
        fit.reference_logits = {c: fit.hierarchical[c].source_logits for c in chans}
        if k > 0:
            chosen, k_eff = sample_labeled_frames(target_cal, k, seed=seed)
            fit.k_effective = k_eff
            fit.uses_target_labels = True
            for c in chans:
                xs, ys = [], []
                for item in chosen:
                    row = target_cal[item.row_index]
                    if c not in row.scores:
                        continue
                    score = float(row.scores[c][item.frame_index])
                    if not np.isfinite(score):
                        continue
                    xs.append(float(_logit(np.array([score]))[0]))
                    ys.append(item.label)
                h = fit.hierarchical[c]
                if xs:
                    fit.target_intercepts[c] = fit_target_intercept(
                        h.slope, np.asarray(xs), np.asarray(ys),
                        prior_mean=h.prior_mean, prior_sd=h.prior_sd,
                    )
                else:
                    fit.target_intercepts[c] = h.prior_mean
            domain = "target"
            rows_for_threshold = target_cal
        else:
            # k=0: no labels, so align the target score distribution to the
            # source distribution (the degeneration named in I1).
            for c in chans:
                target_ref = _clean_logits(
                    [s for r in target_cal if c in r.scores for s in r.scores[c]]
                )
                fit.quantile_maps[c] = fit_quantile_map(
                    fit.reference_logits[c], target_ref
                )
            fit.k_effective = 0
            fit.uses_target_labels = False
            domain = "source"
            rows_for_threshold = source_cal
    else:
        raise ValueError(f"unknown arm {arm!r}")

    if threshold_domain is not None:
        domain = threshold_domain
        rows_for_threshold = target_cal if domain == "target" else source_cal
    threshold, metrics = _threshold_for(fit, rows_for_threshold, domain=domain)
    fit.threshold = float(threshold)
    fit.selection = {
        "threshold_domain": domain,
        "threshold_cal_f1": metrics.get("f1"),
        "n_threshold_rows": len(rows_for_threshold),
        "hierarchy": hp,
    }
    return fit


def fit_no_audio_diagnostic(
    task: str,
    source_train: list[FrameRow],
    source_cal: list[FrameRow],
    target_train: list[FrameRow],
    target_cal: list[FrameRow],
    *,
    k: int,
    seed: int = 20261129,
) -> CalibrationTransferFit:
    """Same hierarchical arm with ``audio`` removed from the vote."""
    spec = task_spec(task)
    channels = tuple(c for c in spec.available if c != "audio")
    return fit_calibration_transfer(
        task, source_train, source_cal, target_train, target_cal,
        arm="hier_shrink", k=k, seed=seed, channels=channels,
    )


__all__ = [
    "CalibrationTransferFit",
    "HierarchicalChannelCalibration",
    "LabeledFrame",
    "QuantileMap",
    "fit_calibration_transfer",
    "fit_hierarchical_calibration",
    "fit_no_audio_diagnostic",
    "fit_quantile_map",
    "fit_target_intercept",
    "sample_labeled_frames",
]
