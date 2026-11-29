"""Tests for the multi-expert voting baselines."""

from __future__ import annotations

import numpy as np
import pytest

from pss.routing.gate import ChannelCalibration, FrameRow
from pss.routing.model import task_spec
from pss.routing.vote import VotingFusion


def _row(task: str, scores: dict[str, list[float]], y: list[float] | None = None) -> FrameRow:
    n = len(next(iter(scores.values())))
    if y is None:
        y = [1.0] * n
    spec = task_spec(task)
    rel = {c: np.linspace(1.0, 0.2, n) if len(scores) > 1 else np.ones(n) for c in scores}
    return FrameRow(
        task=task,
        scenario_id="test",
        pair=("a", "b"),
        split="test",
        times=np.arange(n) * 0.01,
        y=np.asarray(y, dtype=np.float64),
        scores={c: np.asarray(v, dtype=np.float64) for c, v in scores.items()},
        rel_known={c: np.ones(n) for c in scores},
        rel_online=rel,
        available=spec.available,
        metadata={},
    )


def _fit(task: str, *, mode: str, calibration_mode: str = "none", reliability_mode=None):
    tr = [
        _row(task, {"force": [0.1, 0.9], "geometry": [0.2, 0.8]}, [0.0, 1.0]),
        _row(task, {"force": [0.2, 0.8], "geometry": [0.1, 0.9]}, [0.0, 1.0]),
    ]
    ca = [_row(task, {"force": [0.1, 0.9], "geometry": [0.2, 0.8]}, [0.0, 1.0])]
    return VotingFusion.fit(
        "contact" if task == "contact" else task,
        tr,
        ca,
        mode=mode,
        calibration_mode=calibration_mode,
        reliability_mode=reliability_mode,
    )


def test_uniform_and_median_on_the_same_row():
    row = _row("contact", {"force": [1.0], "tactile": [0.0], "geometry": [0.9]}, [1.0])
    uniform = VotingFusion(
        task="contact",
        calibrations={c: ChannelCalibration(c) for c in row.scores},
        mode="uniform",
    )
    median = VotingFusion(
        task="contact",
        calibrations=uniform.calibrations,
        mode="median",
    )
    assert uniform.predict(row)[0] == pytest.approx((1.0 + 0.0 + 0.9) / 3.0)
    assert median.predict(row)[0] == pytest.approx(0.9)


def test_missing_channel_is_dropped_not_zeroed():
    from pss.routing.gate import ChannelCalibration

    row = _row("distance", {"geometry": [1.0], "vision": [0.0]}, [1.0])
    row.scores.pop("vision")
    vote = VotingFusion(
        task="distance",
        calibrations={
            "geometry": ChannelCalibration("geometry"),
            "vision": ChannelCalibration("vision"),
        },
        mode="uniform",
    )
    assert vote.predict(row)[0] == pytest.approx(1.0, abs=1e-3)


def test_reliability_weighting_changes_the_vote():
    from pss.routing.gate import ChannelCalibration

    row = _row(
        "contact",
        {"force": [1.0], "tactile": [0.0], "geometry": [0.0]},
        [1.0],
    )
    row.rel_online = {
        "force": np.array([1.0]),
        "tactile": np.array([0.1]),
        "geometry": np.array([0.1]),
    }
    vote = VotingFusion(
        task="contact",
        calibrations={c: ChannelCalibration(c) for c in row.scores},
        mode="reliability",
        reliability_mode="online",
    )
    p = vote.predict(row)[0]
    assert p > 0.8


def test_fit_selects_a_threshold_and_predicts():
    vote = _fit("contact", mode="uniform")
    assert 0.0 < vote.threshold < 1.0
    row = _row("contact", {"force": [0.9], "geometry": [0.8]}, [1.0])
    assert vote.predict(row).shape == (1,)


def test_voting_layer_routes_and_audits():
    from pss.routing.layer import VotingLayer

    vote = _fit("contact", mode="median")
    layer = VotingLayer({"contact": vote})
    row = _row("contact", {"force": [0.9], "geometry": [0.8]}, [1.0])
    decisions = layer.route_rows([row])[0]
    decision = decisions[0]
    assert abs(sum(decision.weights.values()) - 1.0) < 1e-9
    assert decision.metadata["aggregation"] == "median"
    assert decision.metadata["fusion"] == "vote"
    assert decision.authority_weight == 0.0
    audit = layer.audit_record(decision)
    assert audit["kind"] == "vote_decision"
    assert audit["decision"] == int(decision.probability >= vote.threshold)


def test_raw_and_calibrated_are_both_available():
    raw = _fit("contact", mode="uniform", calibration_mode="none")
    cal = _fit("contact", mode="uniform", calibration_mode="task")
    assert raw.calibration_mode == "none"
    assert cal.calibration_mode == "task"
    assert raw.threshold != 0.5 or cal.threshold != 0.5
