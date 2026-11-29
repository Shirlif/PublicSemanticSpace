"""Multi-expert voting baselines for the routing comparison.

This module exists to answer one question with data: **is the authority gate
earning its complexity over a plain vote?**  It is deliberately separate from
``gate.py`` so the default can change without touching the routing code.

Modes
-----
``uniform``
    Mean of the calibrated per-channel probabilities over available channels.
    This is the ``fixed_fusion`` arm from the R0-R6 report.
``median``
    Median of the calibrated probabilities.  Robust to a single bad expert,
    but less sensitive when one expert is the only informative one.
``reliability``
    Reliability-weighted mean, ``w_c proportional to R_c``, with **no task
    prior**.  This is the middle ground: it can down-weight a channel that is
    currently noisy without deciding in advance who is authoritative.

Calibration
-----------
``task`` / ``pooled``
    Fit a one-dimensional logistic per channel on the supplied train rows.
    In-task this is the task's train split; in leave-one-task-out this is the
    pooled train split of the other tasks.
``none``
    Identity calibration: vote on the raw channel scores.  This is the most
    transferable option and the one the "just vote" proposal implies.

The threshold is selected on cal for every mode.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .gate import (
    ChannelCalibration,
    FrameRow,
    _stack_rows,
    _select_threshold,
    binary_metrics,
    expected_calibration_error,
    fit_channel_calibration,
)
from .model import task_spec

MODES = ("uniform", "median", "reliability")
CALIBRATION_MODES = ("task", "pooled", "none")


def _identity(channel: str) -> ChannelCalibration:
    return ChannelCalibration(channel=channel, a=1.0, b=0.0)


@dataclass
class VotingFusion:
    """Per-task or pooled multi-expert vote, with no authority prior."""

    task: str
    calibrations: dict[str, ChannelCalibration]
    mode: str = "uniform"
    reliability_mode: str = "none"
    calibration_mode: str = "task"
    threshold: float = 0.5
    selection: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"unknown voting mode {self.mode!r}; known: {MODES}")
        if self.calibration_mode not in CALIBRATION_MODES:
            raise ValueError(f"unknown calibration mode {self.calibration_mode!r}")

    @property
    def spec(self):
        return task_spec(self.task)

    @classmethod
    def fit(
        cls,
        task: str,
        train_rows: list[FrameRow],
        cal_rows: list[FrameRow],
        *,
        mode: str = "uniform",
        reliability_mode: str | None = None,
        calibration_mode: str = "task",
    ) -> "VotingFusion":
        spec = task_spec(task)
        if calibration_mode == "none":
            calibrations = {c: _identity(c) for c in spec.available}
        else:
            calibrations = {
                c: fit_channel_calibration(*_stack_rows(train_rows, c), channel=c)
                for c in spec.available
            }
        if reliability_mode is None:
            reliability_mode = "online" if mode == "reliability" else "none"
        vote = cls(
            task=task,
            calibrations=calibrations,
            mode=mode,
            reliability_mode=reliability_mode,
            calibration_mode=calibration_mode,
        )
        y_cal, p_cal = vote.stack_predict(cal_rows)
        threshold, cal_metrics = _select_threshold(y_cal, p_cal)
        vote.threshold = float(threshold)
        vote.selection = {
            "mode": mode,
            "reliability_mode": reliability_mode,
            "calibration_mode": calibration_mode,
            "threshold": float(threshold),
            "cal_f1": cal_metrics.get("f1"),
            "calibrations": {c: v.as_dict() for c, v in calibrations.items()},
        }
        return vote

    def channel_probs(self, row: FrameRow) -> dict[str, np.ndarray]:
        return {
            c: self.calibrations[c].apply(row.scores[c])
            for c in self.spec.available
            if c in row.scores and c in self.calibrations
        }

    def predict(self, row: FrameRow) -> np.ndarray:
        probs = self.channel_probs(row)
        available = tuple(probs)
        if not available:
            raise ValueError(f"task {self.task}: no channel scores in row")
        n = len(row.y)
        out = np.zeros(n, dtype=np.float64)
        rel = row.reliability(self.reliability_mode)
        for i in range(n):
            ps = np.asarray([float(probs[c][i]) for c in available], dtype=np.float64)
            if self.mode == "median":
                out[i] = float(np.median(ps))
            elif self.mode == "reliability":
                w = np.asarray([max(1e-6, float(rel[c][i])) for c in available], dtype=np.float64)
                w = w / float(w.sum())
                out[i] = float(np.dot(w, ps))
            else:
                out[i] = float(ps.mean())
        return out

    def stack_predict(self, rows: list[FrameRow]) -> tuple[np.ndarray, np.ndarray]:
        ys, ps = [], []
        for row in rows:
            if not any(c in row.scores for c in self.spec.available):
                continue
            y = np.asarray(row.y, dtype=np.float64)
            valid = np.isfinite(y)
            if not valid.any():
                continue
            p = self.predict(row)
            ys.append(y[valid])
            ps.append(p[valid])
        if not ys:
            return np.zeros(0), np.zeros(0)
        return np.concatenate(ys), np.concatenate(ps)

    def evaluate(self, rows: list[FrameRow]) -> dict:
        y, p = self.stack_predict(rows)
        metrics = binary_metrics(y, p, threshold=self.threshold)
        metrics["ece"] = expected_calibration_error(y, p)
        metrics["threshold"] = float(self.threshold)
        metrics["mode"] = self.mode
        metrics["calibration_mode"] = self.calibration_mode
        return metrics

    def as_dict(self) -> dict:
        return {
            "task": self.task,
            "mode": self.mode,
            "reliability_mode": self.reliability_mode,
            "calibration_mode": self.calibration_mode,
            "threshold": float(self.threshold),
            "prior_used": False,
            "calibrations": {c: v.as_dict() for c, v in self.calibrations.items()},
            "selection": self.selection,
        }


__all__ = ["CALIBRATION_MODES", "MODES", "VotingFusion"]
