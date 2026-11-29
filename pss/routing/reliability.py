"""Per-channel reliability ``R_c`` for the authority gate.

Two estimators are provided because the plan asks for both:

``known``
    Read the sensor degradation parameters the scenario was generated with
    (force sigma / dropout / delay, geometry mismatch, vision occlusion).  This
    is the "first version" allowed by the plan: it verifies the routing logic
    before an online estimator exists.

``online``
    Estimate reliability from the observed series only.  The cues are
    deliberately *independent of the channel's own label* where possible:
    temporal roughness, saturation, zero-runs surrounded by activity, and --
    for geometry -- disagreement with force/tactile on the contact frames.
    Using force to estimate force reliability would be circular, so the force
    estimator never consults the force label.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EPS = 0.02


def _clip(x: float) -> float:
    return float(np.clip(float(x), 0.02, 1.0))


def _series(scores) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    return np.where(np.isfinite(s), s, 0.0)


def _second_difference(s: np.ndarray) -> np.ndarray:
    if len(s) < 3:
        return np.zeros(max(0, len(s) - 2), dtype=np.float64)
    return np.abs(np.diff(s, n=2))


def _zero_runs_surrounded(s: np.ndarray, low: float = 0.02, high: float = 0.30) -> float:
    """Fraction of near-zero samples that are bracketed by active samples.

    A force dropout is a zero in the middle of a contact, not a zero before or
    after it.  This cue is independent of the GT.
    """
    if len(s) == 0:
        return 0.0
    flags = s < low
    if not flags.any():
        return 0.0
    hits = 0
    for i, flag in enumerate(flags):
        if not flag:
            continue
        left = s[max(0, i - 2) : i]
        right = s[i + 1 : i + 3]
        if (left.size and left.max() >= high) or (right.size and right.max() >= high):
            hits += 1
    return float(hits / max(1, int(flags.sum())))


def _roughness(s: np.ndarray) -> float:
    if len(s) < 3:
        return 0.0
    d1 = float(np.mean(np.abs(np.diff(s))))
    d2 = float(np.mean(_second_difference(s)))
    if d1 <= 1e-9:
        return 0.0
    return float(np.clip(d2 / (d1 + 1e-9), 0.0, 1.0))


@dataclass
class ReliabilityEstimator:
    """Estimate ``R_c in (0, 1]`` for a channel series.

    Parameters
    ----------
    mode:
        ``"known"`` reads scenario metadata; ``"online"`` uses observed cues.
    """

    mode: str = "online"

    def __post_init__(self) -> None:
        if self.mode not in ("known", "online"):
            raise ValueError(f"unknown reliability mode {self.mode!r}")

    # -- known ---------------------------------------------------------------

    def _known(self, scenario, channel: str) -> float:
        sensor = scenario.metadata.get("sensor", {})
        cfg = dict(sensor.get(channel, {}))
        meta = scenario.metadata
        if channel == "force":
            sigma = float(cfg.get("sigma", 0.0))
            dropout = float(cfg.get("dropout", 0.0))
            delay = float(cfg.get("delay", 0.0))
            return _clip(1.0 / (1.0 + sigma) * (1.0 - dropout) / (1.0 + 0.25 * delay))
        if channel == "tactile":
            return _clip(1.0 - 0.5 * float(cfg.get("dropout", 0.0)))
        if channel == "geometry":
            mismatch = float(cfg.get("mismatch_m", meta.get("geometry_mismatch_m", 0.0)))
            return _clip(1.0 / (1.0 + mismatch / EPS))
        if channel == "vision":
            if cfg.get("occluded", False):
                return 0.55
            return 1.0
        if channel == "audio":
            # The audio proxy inherits the force sensor degradation, with an
            # extra factor because it only sees the transient.
            force_cfg = dict(sensor.get("force", {}))
            sigma = float(force_cfg.get("sigma", 0.0))
            dropout = float(force_cfg.get("dropout", 0.0))
            return _clip(0.8 / (1.0 + sigma) * (1.0 - dropout))
        return 1.0

    # -- online --------------------------------------------------------------

    @staticmethod
    def _generic(s: np.ndarray) -> float:
        if len(s) == 0:
            return 0.02
        saturated = float(np.mean((s < 0.01) | (s > 0.99)))
        rough = _roughness(s)
        return _clip(1.0 - 0.35 * saturated - 0.20 * rough)

    def _online(self, channel: str, s: np.ndarray, context: dict | None) -> float:
        # Event-level channels (material) broadcast one score over the window;
        # a constant series is judged by how far it is from the uninformative
        # 0.5, not by temporal dynamics.
        if len(s) and float(np.std(s)) < 1e-9:
            value = float(np.median(s))
            return _clip(0.20 + 0.80 * abs(2.0 * value - 1.0))
        base = self._generic(s)
        if channel == "force":
            dropout = _zero_runs_surrounded(s)
            noise = float(np.std(_second_difference(s)) / (np.std(s) + 1e-6)) if len(s) > 2 else 0.0
            noise = float(np.clip(noise, 0.0, 2.0))
            return _clip(base * (1.0 - 0.8 * dropout) / (1.0 + noise))
        if channel == "tactile":
            saturated = float(np.mean(s > 0.99)) if len(s) else 0.0
            return _clip(base * (1.0 - 0.6 * saturated))
        if channel == "geometry":
            # Disagreement with force/tactile on frames where a contact exists.
            ref = None
            for name in ("force", "tactile"):
                other = (context or {}).get(name)
                if other is not None and np.any(np.asarray(other) >= 0.5):
                    ref = np.asarray(other, dtype=np.float64)
                    break
            if ref is None:
                return base
            active = ref >= 0.5
            if not active.any():
                return base
            disagree = float(np.mean(np.abs(s[active] - ref[active])))
            return _clip(base * (1.0 - 0.8 * disagree))
        if channel == "vision":
            if len(s) == 0:
                return 0.02
            dynamic = float(np.std(s))
            active = float(np.mean(s > 0.05))
            # A constant-zero vision series is uninformative; a series that
            # moves between occluded and visible carries information.
            return _clip(0.20 + 0.60 * min(1.0, 2.0 * dynamic) + 0.20 * active)
        if channel == "audio":
            if len(s) == 0:
                return 0.02
            med = float(np.median(s))
            scale = float(np.std(s)) + 1e-6
            snr = float((np.max(s) - med) / scale)
            force_r = None
            force = (context or {}).get("force")
            if force is not None:
                force_r = self._online("force", np.asarray(force, dtype=np.float64), None)
            r = np.clip(snr / (snr + 2.0), 0.02, 1.0)
            return _clip(float(r) * (0.7 + 0.3 * (force_r if force_r is not None else 1.0)))
        return base

    # -- public --------------------------------------------------------------

    def estimate(
        self,
        scenario,
        pair,
        channel: str,
        scores,
        context: dict | None = None,
    ) -> np.ndarray:
        s = _series(scores)
        if self.mode == "known":
            value = self._known(scenario, channel)
            return np.full(len(s), value, dtype=np.float64)
        # Per-frame online estimate: use a trailing window so the series can
        # move (e.g. occlusion starts, force becomes noisy).
        n = len(s)
        out = np.zeros(n, dtype=np.float64)
        window = max(5, min(25, n))
        for i in range(n):
            lo = max(0, i - window + 1)
            ctx = {}
            for name, values in (context or {}).items():
                arr = np.asarray(values, dtype=np.float64)
                if len(arr) == n:
                    ctx[name] = arr[lo : i + 1]
            out[i] = self._online(channel, s[lo : i + 1], ctx)
        if n == 0:
            return out
        # A single value per channel is enough for the first version; the
        # per-frame array keeps the interface honest for later online work.
        return out


__all__ = ["ReliabilityEstimator"]
