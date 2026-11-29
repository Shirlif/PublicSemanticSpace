"""Unit tests for task-conditioned authority routing.

The simulator-backed tests are marked ``slow``; the routing math and the
pre-registration checks run in the fast gate.
"""

from __future__ import annotations

import numpy as np
import pytest

from pss.eval.task_routing_preregistration import (
    BARS,
    check_task_routing_preregistration,
    routing_decision,
)
from pss.routing.gate import (
    AuthorityGate,
    ChannelCalibration,
    FrameRow,
    binary_metrics,
    expected_calibration_error,
    fit_channel_calibration,
    normalize_prior,
    route_weights,
    uniform_weights,
)
from pss.routing.model import AUTHORITY_PRIOR, TASKS, task_spec


def _row(task: str, split: str, n: int = 120, seed: int = 0) -> FrameRow:
    rng = np.random.default_rng(seed)
    spec = task_spec(task)
    y = (rng.random(n) < 0.35).astype(np.float64)
    scores = {}
    for channel in spec.available:
        noise = rng.normal(0.0, 0.35, n)
        if channel in spec.authority_channels:
            noise *= 0.35
        scores[channel] = 1.0 / (1.0 + np.exp(-(2.0 * y - 1.0 + noise)))
    rel_known = {c: np.ones(n, dtype=np.float64) for c in scores}
    rel_online = {c: np.ones(n, dtype=np.float64) for c in scores}
    return FrameRow(
        task=task,
        scenario_id=f"{task}-{split}",
        pair=("a", "b"),
        split=split,
        times=np.arange(n, dtype=np.float64) * 0.01,
        y=y,
        scores=scores,
        rel_known=rel_known,
        rel_online=rel_online,
        available=spec.available,
        metadata={},
    )


@pytest.mark.parametrize("task", TASKS)
def test_authority_prior_normalises_over_available(task):
    spec = task_spec(task)
    assert set(spec.authority) == set(spec.available)
    assert abs(sum(spec.authority.values()) - 1.0) < 1e-9
    assert spec.authority_channels
    assert all(c in spec.available for c in spec.authority_channels)


def test_material_has_two_authorities():
    spec = task_spec("material")
    assert set(spec.authority_channels) == {"audio", "tactile"}
    assert spec.authority_channel == "audio"


def test_route_weights_mask_and_reliability():
    authority = {"force": 0.5, "geometry": 0.2, "tactile": 0.2}
    w = route_weights(
        authority,
        temperature=0.25,
        reliability={"force": 1.0, "geometry": 0.05, "tactile": 0.9},
        available=("force", "geometry", "tactile"),
    )
    assert abs(sum(w.values()) - 1.0) < 1e-9
    assert w["force"] > w["geometry"]
    only = route_weights(
        authority, temperature=0.25, reliability={"force": 1.0},
        available=("force",),
    )
    assert only == {"force": 1.0}


def test_normalize_prior_and_uniform():
    p = normalize_prior({"force": 2.0, "geometry": 0.0}, ("force", "geometry"))
    assert abs(p["force"] - 1.0) < 1e-12
    assert p["geometry"] == 0.0
    u = uniform_weights(("a", "b", "c"))
    assert u == {"a": 1 / 3, "b": 1 / 3, "c": 1 / 3}


def test_calibration_is_monotone_and_degenerate_safe():
    scores = np.linspace(0.0, 1.0, 50)
    labels = (scores > 0.5).astype(np.float64)
    cal = fit_channel_calibration(scores, labels, channel="x")
    p = cal.apply(scores)
    assert np.all(np.diff(p) >= -1e-9)
    flat = fit_channel_calibration(np.zeros(10), np.zeros(10), channel="x")
    assert flat.a == 1.0 and flat.b == 0.0


def test_gate_predicts_normalised_weights():
    for task in TASKS:
        tr = [_row(task, "train", seed=1)]
        ca = [_row(task, "cal", seed=2)]
        te = [_row(task, "test", seed=3)]
        gate = AuthorityGate.fit(task, tr, ca, reliability_mode="online", abstain=True)
        pred = gate.predict(te[0])
        assert len(pred.probability) == len(te[0])
        assert np.all((pred.probability >= 0.0) & (pred.probability <= 1.0))
        for i in range(len(pred.times)):
            assert abs(sum(pred.weight_at(i).values()) - 1.0) < 1e-9
        assert 0.0 < gate.threshold < 1.0


def test_gate_abstains_when_authority_absent_and_auxiliary_weak():
    task = "distance"
    gate = AuthorityGate.fit(
        task,
        [_row(task, "train", seed=1)],
        [_row(task, "cal", seed=2)],
        reliability_mode="online",
        abstain=True,
    )
    gate = gate.__class__(**{**gate.__dict__, "tau_c": 0.99, "tau_d": 2.0})
    row = _row(task, "test", seed=3)
    row.scores.pop("geometry")
    row.rel_known.pop("geometry")
    row.rel_online.pop("geometry")
    row.scores["vision"] = np.full(len(row.y), 0.5, dtype=np.float64)
    pred = gate.predict(row)
    assert pred.abstain.all()
    assert all(r == "authority_absent_low_confidence" for r in pred.reasons)


def test_binary_metrics_and_ece():
    y = np.array([1.0, 1.0, 0.0, 0.0])
    p = np.array([0.9, 0.8, 0.2, 0.1])
    m = binary_metrics(y, p, threshold=0.5)
    assert m["tp"] == 2 and m["tn"] == 2 and m["f1"] == 1.0
    assert expected_calibration_error(y, p) is not None


def test_prereg_accepts_a_clean_row():
    observed = {}
    for task in TASKS:
        observed[task] = {
            "f1": {"task_gate": 0.90, "best_single": 0.88, "fixed_fusion": 0.80},
            "authority_weight": 0.70,
            "non_authority_weight": 0.15,
            "ece": 0.02,
            "abstention": {"coverage": 0.90, "precision": 0.95, "n_abstain": 20},
            "latency_ms": 1.0,
            "loto": {"task_gate": 0.87, "best_single": 0.88},
        }
    result = check_task_routing_preregistration(observed)
    assert result["ok"], result["mismatches"]
    assert routing_decision(observed) == "H_GO"


def test_prereg_rejects_a_regression_and_unexercised_abstention():
    observed = {
        "contact": {
            "f1": {"task_gate": 0.70, "best_single": 0.88, "fixed_fusion": 0.60},
            "authority_weight": 0.40,
            "non_authority_weight": 0.30,
            "ece": 0.20,
            "abstention": {"coverage": 1.0, "precision": None, "n_abstain": 0},
            "latency_ms": 6.0,
            "loto": {"task_gate": 0.60, "best_single": 0.88},
        }
    }
    result = check_task_routing_preregistration(observed)
    assert not result["ok"]
    assert any("task_gate" in m for m in result["mismatches"])
    assert any("authority_weight" in m for m in result["mismatches"])
    assert any("latency" in m for m in result["mismatches"])
    assert routing_decision(observed) == "H_NO_GO"


def test_prereg_handles_missing_tasks_as_incomplete():
    assert routing_decision({}) == "H_INCOMPLETE"


def test_bars_are_the_plan_values():
    assert BARS["gate_vs_best_single_min"] == -0.020
    assert BARS["gate_vs_fixed_fusion_min"] == 0.050
    assert BARS["authority_weight_min"] == 0.50
    assert BARS["abstention_precision_min"] == 0.90


@pytest.mark.slow
def test_distance_labels_follow_the_gap_profile():
    from pss.routing.scenarios import DISTANCE_GAP_PROFILE, SuiteConfig, build_distance_scenarios

    scenario = build_distance_scenarios(SuiteConfig(distance_render=False), 0)[0]
    pair = scenario.pairs[0]
    expected = [1.0 if gap <= 0.06 else 0.0 for gap in DISTANCE_GAP_PROFILE]
    assert scenario.labels[pair].tolist() == expected


@pytest.mark.slow
def test_material_labels_are_evaluated_only_during_contact():
    from pss.routing.scenarios import SuiteConfig, build_material_scenarios

    scenarios = build_material_scenarios(SuiteConfig(material_steps=80), 0)
    any_contact = False
    for scenario in scenarios:
        y = scenario.labels[scenario.pairs[0]]
        finite = np.isfinite(y)
        any_contact = any_contact or bool(finite.any())
        if finite.any():
            # The material label is constant on contact frames.
            assert len(np.unique(y[finite])) == 1
    assert any_contact
