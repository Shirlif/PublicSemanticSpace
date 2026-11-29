"""Authority gate: ``A(task, c)/T + log R_c + b_c -> weights -> p(y|e)``.

The gate is deliberately small and inspectable.  It has no hidden learned
representation: the only fitted objects are a one-dimensional calibration per
``(task, channel)`` (fit on train), a temperature / prior-sharpening scalar and
a decision threshold (selected on cal).  That is enough to test the routing
hypothesis without letting a larger model absorb the comparison.

Design choices recorded here, not after seeing results
------------------------------------------------------
- Per-channel calibration is fit on the **train** split only.
- ``T`` (and ``gamma`` for the learned-prior arm) is selected on **cal** by
  event F1; the decision threshold is selected on cal for every arm.
- ``b_c`` is fixed at zero in v1.  The per-channel logistic intercept already
  absorbs a channel's base rate, and a free per-channel bias on a small cal
  split would be another overfitting surface.  ``task_gate_learned`` instead
  sharpens the declared prior with ``A ** gamma`` and selects ``gamma`` on cal.
- Missing channels are masked out of the softmax.  They never receive a zero
  weight that is then renormalised with present channels.
- Abstention: ``max(w) < tau_w``, or the authority channel is absent and the
  best auxiliary probability is below ``tau_c``, or the available channels
  disagree by more than ``tau_d``.  ``tau_w`` is selected on cal; ``tau_c`` and
  ``tau_d`` are declared defaults and swept in R5.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .model import RouteDecision, TASK_SPECS, TaskSpec, task_spec

_SCORE_EPS = 1e-4
_TEMPERATURES = (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.75, 1.00)
_GAMMAS = (0.5, 1.0, 2.0, 4.0)
_THRESHOLDS = tuple(np.round(np.arange(0.05, 1.0, 0.05), 2))


def _tau_grid(task: str) -> tuple[float, ...]:
    """Candidate ``tau_w`` values around the task's prior scale.

    A fixed 0.3-0.6 grid is wrong for a task with two equal authorities: the
    material gate's largest weight is ~0.44, so a 0.5 threshold abstains on
    almost everything.  The grid spans from just above uniform
    (``1/n_available``) to just below the largest declared prior.
    """
    spec = task_spec(task)
    n = max(1, len(spec.available))
    max_prior = max(spec.authority.values())
    lo = max(1.0 / n, 0.25)
    hi = max(lo, max_prior * 0.95)
    return tuple(float(v) for v in np.round(np.linspace(lo, hi, 5), 4))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def _logit(scores) -> np.ndarray:
    s = np.clip(np.asarray(scores, dtype=np.float64), _SCORE_EPS, 1.0 - _SCORE_EPS)
    return np.log(s / (1.0 - s))


def _calibrate_scalar(p: float, a: float, b: float) -> float:
    p = float(np.clip(p, _SCORE_EPS, 1.0 - _SCORE_EPS))
    z = a * float(np.log(p / (1.0 - p))) + b
    if z >= 0:
        return float(1.0 / (1.0 + np.exp(-z)))
    e = float(np.exp(z))
    return e / (1.0 + e)


@dataclass
class ChannelCalibration:
    """One-dimensional logistic calibration ``p = sigmoid(a * logit(s) + b)``."""

    channel: str
    a: float = 1.0
    b: float = 0.0
    n_pos: int = 0
    n_neg: int = 0

    def apply(self, scores) -> np.ndarray:
        return _sigmoid(self.a * _logit(scores) + self.b)

    def as_dict(self) -> dict:
        return {"channel": self.channel, "a": float(self.a), "b": float(self.b),
                "n_pos": int(self.n_pos), "n_neg": int(self.n_neg)}


def fit_channel_calibration(
    scores,
    labels,
    channel: str,
    *,
    n_iter: int = 100,
) -> ChannelCalibration:
    """Fit a 1-D logistic on train rows; fall back to identity if degenerate."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    valid = np.isfinite(s) & np.isfinite(y)
    s, y = s[valid], y[valid]
    n_pos = int(np.sum(y >= 0.5))
    n_neg = int(np.sum(y < 0.5))
    if n_pos < 2 or n_neg < 2:
        return ChannelCalibration(channel=channel, a=1.0, b=0.0, n_pos=n_pos, n_neg=n_neg)
    x = _logit(s)
    # IRLS with a tiny ridge so perfectly separable data stay finite.
    w = np.array([1.0, 0.0], dtype=np.float64)  # [a, b]
    Z = np.stack([x, np.ones_like(x)], axis=1)
    ridge = np.diag([1e-3, 1e-3])
    for _ in range(n_iter):
        p = _sigmoid(Z @ w)
        W = p * (1.0 - p) + 1e-9
        grad = Z.T @ (y - p) - ridge @ w
        hess = (Z * W[:, None]).T @ Z + ridge
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hess, grad, rcond=None)[0]
        w += step
        if float(np.max(np.abs(step))) < 1e-9:
            break
    if not np.isfinite(w).all():
        return ChannelCalibration(channel=channel, a=1.0, b=0.0, n_pos=n_pos, n_neg=n_neg)
    return ChannelCalibration(
        channel=channel,
        a=float(w[0]),
        b=float(w[1]),
        n_pos=n_pos,
        n_neg=n_neg,
    )


@dataclass
class FrameRow:
    """Per-pair, per-frame evidence row used by the bench and the gate.

    ``scores`` are raw channel evidence; ``rel_known`` / ``rel_online`` are the
    two reliability estimates.  ``y`` is 1/0 with ``NaN`` for excluded frames.
    """

    task: str
    scenario_id: str
    pair: tuple[str, str]
    split: str
    times: np.ndarray
    y: np.ndarray
    scores: dict[str, np.ndarray]
    rel_known: dict[str, np.ndarray]
    rel_online: dict[str, np.ndarray]
    available: tuple[str, ...]
    metadata: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.y)

    @property
    def valid(self) -> np.ndarray:
        return np.isfinite(self.y)

    def reliability(self, mode: str) -> dict[str, np.ndarray]:
        if mode in ("none", "off", None):
            return {c: np.ones_like(self.y) for c in self.scores}
        if mode == "known":
            return {c: np.asarray(v, dtype=np.float64) for c, v in self.rel_known.items()}
        if mode == "online":
            return {c: np.asarray(v, dtype=np.float64) for c, v in self.rel_online.items()}
        raise ValueError(f"unknown reliability mode {mode!r}")


@dataclass
class GatePrediction:
    """Routed probabilities for one row."""

    task: str
    pair: tuple[str, str]
    times: np.ndarray
    probability: np.ndarray
    weights: dict[str, np.ndarray]
    reliability: dict[str, np.ndarray]
    channel_probs: dict[str, np.ndarray]
    abstain: np.ndarray
    reasons: list[str]
    available: tuple[str, ...]
    authority: dict[str, float]

    def weight_at(self, i: int) -> dict[str, float]:
        return {c: float(v[i]) for c, v in self.weights.items()}


def normalize_prior(authority: dict[str, float], available: tuple[str, ...]) -> dict[str, float]:
    raw = {c: max(0.0, float(authority.get(c, 0.0))) for c in available}
    total = float(sum(raw.values()))
    if total <= 0:
        return {c: 1.0 / len(available) for c in available}
    return {c: raw[c] / total for c in available}


def route_weights(
    authority: dict[str, float],
    *,
    temperature: float,
    reliability: dict[str, float],
    biases: dict[str, float] | None = None,
    available: tuple[str, ...] | None = None,
) -> dict[str, float]:
    """Softmax over ``A/T + log R + b`` on the available channels."""
    names = tuple(available) if available is not None else tuple(authority)
    names = tuple(c for c in names if c in authority)
    if not names:
        raise ValueError("no available channels")
    biases = biases or {}
    logits = []
    for c in names:
        r = float(np.clip(float(reliability.get(c, 1.0)), 1e-6, 1.0))
        logits.append(float(authority.get(c, 0.0)) / max(float(temperature), 1e-6)
                      + float(np.log(r)) + float(biases.get(c, 0.0)))
    z = np.asarray(logits, dtype=np.float64)
    z -= float(z.max())
    e = np.exp(z)
    w = e / float(e.sum())
    return {c: float(w[i]) for i, c in enumerate(names)}


def binary_metrics(
    y,
    p,
    *,
    threshold: float = 0.5,
    mask=None,
) -> dict:
    """Frame-level binary metrics on evaluated (finite-label) frames."""
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    keep = np.isfinite(y)
    if mask is not None:
        keep &= np.asarray(mask, dtype=bool)
    if not keep.any():
        return {"n": 0, "precision": None, "recall": None, "f1": None,
                "accuracy": None, "tp": 0, "fp": 0, "fn": 0, "tn": 0}
    yy = (y[keep] >= 0.5)
    pred = (p[keep] >= float(threshold))
    tp = int(np.sum(pred & yy))
    fp = int(np.sum(pred & ~yy))
    fn = int(np.sum(~pred & yy))
    tn = int(np.sum(~pred & ~yy))
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    if precision is None or recall is None or (precision + recall) == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "n": int(keep.sum()),
        "precision": precision,
        "recall": recall,
        "f1": float(f1),
        "accuracy": float((tp + tn) / max(1, keep.sum())),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def expected_calibration_error(y, p, bins: int = 10) -> float | None:
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    keep = np.isfinite(y)
    y, p = y[keep], p[keep]
    if len(y) == 0:
        return None
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
        if not m.any():
            continue
        ece += m.mean() * abs(float(y[m].mean() - p[m].mean()))
    return float(ece)


def _select_threshold(y, p, grid=_THRESHOLDS) -> tuple[float, dict]:
    best_t = 0.5
    best_key = (-1.0, -1)
    best_row = {"f1": None}
    for t in grid:
        m = binary_metrics(y, p, threshold=float(t))
        f1 = -1.0 if m["f1"] is None else float(m["f1"])
        key = (f1, -int(m["fp"]))
        if key > best_key:
            best_key = key
            best_t = float(t)
            best_row = m
    return best_t, best_row


def _stack_rows(rows: list[FrameRow], channel: str) -> tuple[np.ndarray, np.ndarray]:
    ss, ys = [], []
    for row in rows:
        if channel not in row.scores:
            continue
        s = np.asarray(row.scores[channel], dtype=np.float64)
        y = np.asarray(row.y, dtype=np.float64)
        valid = np.isfinite(y)
        ss.append(s[valid])
        ys.append(y[valid])
    if not ss:
        return np.zeros(0), np.zeros(0)
    return np.concatenate(ss), np.concatenate(ys)


@dataclass
class AuthorityGate:
    """A fitted authority gate for one task."""

    task: str
    calibrations: dict[str, ChannelCalibration]
    temperature: float = 0.25
    gamma: float = 1.0
    biases: dict[str, float] = field(default_factory=dict)
    threshold: float = 0.5
    tau_w: float = 0.0
    tau_c: float = 0.60
    tau_d: float = 1.01  # conflict abstention off by default; swept in R5
    final_a: float = 1.0
    final_b: float = 0.0
    reliability_mode: str = "online"
    abstain: bool = True
    prior_mode: str = "declared"
    selection: dict = field(default_factory=dict)

    @property
    def spec(self) -> TaskSpec:
        return task_spec(self.task)

    @property
    def prior(self) -> dict[str, float]:
        if self.prior_mode == "uniform":
            return {c: 1.0 / len(self.spec.available) for c in self.spec.available}
        base = normalize_prior(self.spec.authority, self.spec.available)
        if abs(self.gamma - 1.0) < 1e-12:
            return base
        powered = {c: v ** float(self.gamma) for c, v in base.items()}
        total = sum(powered.values())
        return {c: v / total for c, v in powered.items()} if total > 0 else base

    # -- fitting -------------------------------------------------------------

    @classmethod
    def fit(
        cls,
        task: str,
        train_rows: list[FrameRow],
        cal_rows: list[FrameRow],
        *,
        reliability_mode: str = "online",
        abstain: bool = True,
        learned_prior: bool = False,
        temperatures=_TEMPERATURES,
        gammas=_GAMMAS,
        prior_mode: str = "declared",
    ) -> "AuthorityGate":
        spec = task_spec(task)
        calibrations = {
            c: fit_channel_calibration(*_stack_rows(train_rows, c), channel=c)
            for c in spec.available
        }
        best: AuthorityGate | None = None
        best_key = (-1.0, -1)
        gamma_grid = gammas if learned_prior else (1.0,)
        for gamma in gamma_grid:
            for temperature in temperatures:
                gate = cls(
                    task=task,
                    calibrations=calibrations,
                    temperature=float(temperature),
                    gamma=float(gamma),
                    reliability_mode=reliability_mode,
                    abstain=abstain,
                    prior_mode=prior_mode,
                )
                y, p, _ = gate.stack_predict(cal_rows)
                if len(y) == 0:
                    continue
                threshold, metrics = _select_threshold(y, p)
                gate = replace(gate, threshold=float(threshold))
                key = (
                    float(metrics["f1"] or 0.0),
                    -int(metrics["fp"]),
                )
                if key > best_key:
                    best_key = key
                    best = gate
        if best is None:
            best = cls(task=task, calibrations=calibrations,
                       reliability_mode=reliability_mode, abstain=abstain)
        # Final Platt scaling of the fused probability on cal.  The decision
        # threshold is transformed with the same monotone map, so F1 is
        # unchanged; only the reported probability and ECE change.
        raw = replace(best, final_a=1.0, final_b=0.0)
        y_cal, p_cal, _ = raw.stack_predict(cal_rows)
        fused = None
        if len(y_cal) >= 10 and 0.0 < float(y_cal.mean()) < 1.0:
            fused = fit_channel_calibration(p_cal, y_cal, channel="fused")
            if (
                fused.a > 0
                and np.isfinite(fused.a)
                and np.isfinite(fused.b)
                and fused.a <= 20.0
                and abs(fused.b) <= 50.0
            ):
                raw_threshold = float(best.threshold)
                best = replace(best, final_a=float(fused.a), final_b=float(fused.b))
                best = replace(
                    best,
                    threshold=_calibrate_scalar(raw_threshold, fused.a, fused.b),
                )
        if abstain:
            best = best.with_abstain_selected(cal_rows)
        best.selection = {
            "train_rows": len(train_rows),
            "cal_rows": len(cal_rows),
            "temperature": float(best.temperature),
            "gamma": float(best.gamma),
            "threshold": float(best.threshold),
            "tau_w": float(best.tau_w),
            "tau_c": float(best.tau_c),
            "tau_d": float(best.tau_d),
            "final_calibration": None if fused is None else fused.as_dict(),
            "calibrations": {c: v.as_dict() for c, v in calibrations.items()},
        }
        return best

    def with_abstain_selected(self, cal_rows: list[FrameRow]) -> "AuthorityGate":
        """Select ``tau_w`` on cal: abstain only when it demonstrably helps.

        The plan's bar is abstention precision >= 0.90 at coverage >= 0.80.  A
        threshold that does not reach both on cal is disabled instead of being
        carried into the test split.  Tasks with more than one declared
        authority (material: audio + tactile) cannot have a single channel above
        0.50 by construction, so the max-weight rule is disabled there; the
        absence and conflict rules still apply.
        """
        if len(self.spec.authority_channels) > 1:
            return replace(self, tau_w=0.0)
        best_tau = 0.0
        best_key = (-1.0, -1.0)
        for tau in _tau_grid(self.task):
            gate = replace(self, tau_w=float(tau))
            stats = _abstention_stats(gate, cal_rows)
            coverage = stats["coverage"]
            precision = stats["precision"]
            # Leave a coverage margin: a cal-selected threshold that only just
            # clears 0.80 can collapse on test.
            if coverage < 0.90 or precision is None or stats["n_abstain"] < 5:
                continue
            key = (float(precision), float(coverage))
            if key > best_key:
                best_key = key
                best_tau = float(tau)
        if best_key[0] < 0.90:
            best_tau = 0.0
        return replace(self, tau_w=best_tau)

    # -- prediction ----------------------------------------------------------

    def channel_probs(self, scores: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        out = {}
        for c, cal in self.calibrations.items():
            if c in scores:
                out[c] = cal.apply(scores[c])
        return out

    def predict(self, row: FrameRow) -> GatePrediction:
        probs = self.channel_probs(row.scores)
        rel = row.reliability(self.reliability_mode)
        n = len(row.y)
        available = tuple(c for c in self.spec.available if c in probs)
        if not available:
            raise ValueError(f"task {self.task}: no channel scores in row")
        prior = (
            {c: 1.0 / len(available) for c in available}
            if self.prior_mode == "uniform"
            else normalize_prior(self.spec.authority, available)
        )
        if self.prior_mode != "uniform" and abs(self.gamma - 1.0) > 1e-12:
            prior = {c: v ** self.gamma for c, v in prior.items()}
            total = sum(prior.values())
            prior = {c: v / total for c, v in prior.items()}

        weights = {c: np.zeros(n, dtype=np.float64) for c in available}
        probability = np.zeros(n, dtype=np.float64)
        abstain = np.zeros(n, dtype=bool)
        reasons = [""] * n
        authority_channels = self.spec.authority_channels
        authority_available = any(c in available for c in authority_channels)

        for i in range(n):
            rel_i = {c: float(np.clip(rel[c][i], 1e-6, 1.0)) for c in available}
            w = route_weights(
                prior,
                temperature=self.temperature,
                reliability=rel_i,
                biases=self.biases,
                available=available,
            )
            p_raw = float(sum(w[c] * float(probs[c][i]) for c in available))
            p = _calibrate_scalar(p_raw, self.final_a, self.final_b)
            for c in available:
                weights[c][i] = w[c]
            probability[i] = p
            if not self.abstain:
                continue
            reason = ""
            if max(w.values()) < self.tau_w:
                reason = "low_max_weight"
            elif not authority_available and max(probs[c][i] for c in available) < self.tau_c:
                reason = "authority_absent_low_confidence"
            else:
                auth_ps = [
                    float(probs[c][i]) for c in available
                    if c in self.spec.authority_channels
                ]
                aux_ps = [
                    float(probs[c][i]) for c in available
                    if c not in self.spec.authority_channels
                ]
                if auth_ps and aux_ps:
                    # Compare the authority block with the best auxiliary
                    # channel even when the prior gives the auxiliary a small
                    # weight; otherwise a sharp prior hides a contradiction.
                    if abs(max(auth_ps) - max(aux_ps)) > self.tau_d:
                        reason = "channel_conflict"
                else:
                    ps = [float(probs[c][i]) for c in available if w[c] >= 0.15]
                    if len(ps) >= 2 and (max(ps) - min(ps)) > self.tau_d:
                        reason = "channel_conflict"
            abstain[i] = bool(reason)
            reasons[i] = reason

        return GatePrediction(
            task=self.task,
            pair=row.pair,
            times=np.asarray(row.times, dtype=np.float64),
            probability=probability,
            weights=weights,
            reliability={c: rel[c] for c in available},
            channel_probs={c: probs[c] for c in available},
            abstain=abstain,
            reasons=reasons,
            available=available,
            authority=prior,
        )

    def stack_predict(self, rows: list[FrameRow]) -> tuple[np.ndarray, np.ndarray, list[GatePrediction]]:
        ys, ps, preds = [], [], []
        for row in rows:
            pred = self.predict(row)
            preds.append(pred)
            y = np.asarray(row.y, dtype=np.float64)
            valid = np.isfinite(y)
            ys.append(y[valid])
            ps.append(pred.probability[valid])
        if not ys:
            return np.zeros(0), np.zeros(0), preds
        return np.concatenate(ys), np.concatenate(ps), preds

    def predict_frame(self, row: FrameRow, index: int) -> RouteDecision:
        pred = self.predict(row)
        i = int(index)
        return RouteDecision(
            task=self.task,
            pair=row.pair,
            t=float(pred.times[i]),
            probability=float(pred.probability[i]),
            weights=pred.weight_at(i),
            reliability={c: float(v[i]) for c, v in pred.reliability.items()},
            authority=dict(pred.authority),
            available=pred.available,
            abstain=bool(pred.abstain[i]),
            reason=pred.reasons[i],
            threshold=float(self.threshold),
            metadata={"scenario_id": row.scenario_id, "split": row.split},
        )

    def as_dict(self) -> dict:
        return {
            "task": self.task,
            "temperature": float(self.temperature),
            "gamma": float(self.gamma),
            "threshold": float(self.threshold),
            "tau_w": float(self.tau_w),
            "tau_c": float(self.tau_c),
            "tau_d": float(self.tau_d),
            "final_a": float(self.final_a),
            "final_b": float(self.final_b),
            "reliability_mode": self.reliability_mode,
            "abstain": bool(self.abstain),
            "prior_mode": self.prior_mode,
            "prior": {c: float(v) for c, v in self.prior.items()},
            "calibrations": {c: v.as_dict() for c, v in self.calibrations.items()},
            "selection": self.selection,
        }


def _abstention_stats(gate: AuthorityGate, rows: list[FrameRow]) -> dict:
    """Coverage and abstention precision: of abstained frames, how many are errors."""
    n_total = n_abstain = n_error_abstained = 0
    for row in rows:
        pred = gate.predict(row)
        y = np.asarray(row.y, dtype=np.float64)
        valid = np.isfinite(y)
        if not valid.any():
            continue
        base = pred.probability >= gate.threshold
        wrong = base != (y >= 0.5)
        n_total += int(valid.sum())
        n_abstain += int(np.sum(pred.abstain & valid))
        n_error_abstained += int(np.sum(pred.abstain & valid & wrong))
    coverage = (n_total - n_abstain) / n_total if n_total else 0.0
    precision = n_error_abstained / n_abstain if n_abstain else None
    return {
        "n": n_total,
        "n_abstain": n_abstain,
        "coverage": float(coverage),
        "precision": None if precision is None else float(precision),
    }


def uniform_weights(available: tuple[str, ...]) -> dict[str, float]:
    n = max(1, len(available))
    return {c: 1.0 / n for c in available}


def fit_logistic_fusion(
    train_rows: list[FrameRow],
    cal_rows: list[FrameRow],
    task: str,
    *,
    channels: tuple[str, ...] | None = None,
    lambdas=(0.01, 0.1, 1.0, 10.0),
) -> dict:
    """Per-task fixed-weight logistic baseline over calibrated channel logits.

    This is the *generous* fixed-fusion comparator: one weight vector shared by
    every condition of the task, fitted on train and selected on cal.  The
    task-independent ``fixed_fusion`` arm (uniform weights) is the stricter
    reading of "fixed weights"; both are reported.
    """
    spec = task_spec(task)
    channels = tuple(channels or spec.available)
    calibs = {
        c: fit_channel_calibration(*_stack_rows(train_rows, c), channel=c)
        for c in channels
    }

    def design(rows: list[FrameRow]) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for row in rows:
            avail = tuple(c for c in channels if c in row.scores)
            if not avail:
                continue
            z = np.stack([np.log(np.clip(calibs[c].apply(row.scores[c]), 1e-6, 1 - 1e-6)
                                / np.clip(1 - calibs[c].apply(row.scores[c]), 1e-6, 1)) for c in avail], axis=1)
            # Zero-impute absent channels (per-task availability is constant in
            # practice, so this is only a safety net).
            full = np.zeros((len(z), len(channels)), dtype=np.float64)
            for j, c in enumerate(avail):
                full[:, channels.index(c)] = z[:, j]
            xs.append(full)
            ys.append(np.asarray(row.y, dtype=np.float64))
        X = np.vstack(xs) if xs else np.zeros((0, len(channels)))
        y = np.concatenate(ys) if ys else np.zeros(0)
        valid = np.isfinite(y)
        return X[valid], y[valid]

    Xtr, ytr = design(train_rows)
    Xca, yca = design(cal_rows)
    Ztr = np.hstack([np.ones((len(Xtr), 1)), Xtr])
    Zca = np.hstack([np.ones((len(Xca), 1)), Xca])

    def fit(lam: float) -> np.ndarray:
        w = np.zeros(Ztr.shape[1], dtype=np.float64)
        pen = lam * np.eye(Ztr.shape[1])
        pen[0, 0] = 0.0
        for _ in range(100):
            p = _sigmoid(Ztr @ w)
            W = p * (1 - p) + 1e-9
            grad = Ztr.T @ (ytr - p) - pen @ w
            hess = (Ztr * W[:, None]).T @ Ztr + pen
            try:
                step = np.linalg.solve(hess, grad)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(hess, grad, rcond=None)[0]
            w += step
            if np.max(np.abs(step)) < 1e-9:
                break
        return w

    best_lam, best_w, best_loss = None, None, float("inf")
    for lam in lambdas:
        w = fit(lam)
        p = _sigmoid(Zca @ w) if len(Zca) else _sigmoid(Ztr @ w)
        y_eval = yca if len(yca) else ytr
        loss = float(-np.mean(y_eval * np.log(np.clip(p, 1e-9, 1))
                              + (1 - y_eval) * np.log(np.clip(1 - p, 1e-9, 1))))
        if loss < best_loss:
            best_loss, best_lam, best_w = loss, float(lam), w
    y_cal, p_cal = yca, _sigmoid(Zca @ best_w) if len(Zca) else (ytr, _sigmoid(Ztr @ best_w))
    threshold, metrics = _select_threshold(y_cal, p_cal)
    return {
        "task": task,
        "channels": list(channels),
        "coef": [float(v) for v in best_w[1:]],
        "intercept": float(best_w[0]),
        "lambda": best_lam,
        "threshold": float(threshold),
        "cal_metrics": metrics,
        "calibrations": {c: v.as_dict() for c, v in calibs.items()},
    }


__all__ = [
    "AuthorityGate",
    "ChannelCalibration",
    "FrameRow",
    "GatePrediction",
    "binary_metrics",
    "expected_calibration_error",
    "fit_channel_calibration",
    "fit_logistic_fusion",
    "normalize_prior",
    "route_weights",
    "uniform_weights",
]
