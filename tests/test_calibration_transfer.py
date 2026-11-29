"""Fast tests for cross-task calibration transfer (I1).

These use synthetic rows only; the MuJoCo suite is not required.  The tests
check the three properties the experiment relies on: shrinkage moves toward the
target as k grows, the k=0 quantile alignment is stable, and all arms return the
same finite output shape.
"""

from __future__ import annotations

import numpy as np
import pytest

from pss.routing.calibration_transfer import (
    _auc,
    fit_calibration_transfer,
    fit_hierarchical_calibration,
    fit_quantile_map,
    fit_target_intercept,
    sample_labeled_frames,
)
from pss.routing.gate import FrameRow, _sigmoid
from pss.routing.model import task_spec


def _row(task: str, split: str, *, n: int = 120, seed: int = 0,
         shift: float = 0.0, channels=None, metadata=None) -> FrameRow:
    rng = np.random.default_rng(seed)
    spec = task_spec(task)
    chans = tuple(channels or spec.available)
    y = (rng.random(n) < 0.40).astype(np.float64)
    scores = {}
    for channel in chans:
        noise = rng.normal(0.0, 0.6, n)
        scores[channel] = _sigmoid(1.2 * y + noise + shift)
    rel = {c: np.ones(n, dtype=np.float64) for c in scores}
    return FrameRow(
        task=task,
        scenario_id=f"{task}-{split}-{seed}",
        pair=("a", "b"),
        split=split,
        times=np.arange(n, dtype=np.float64) * 0.01,
        y=y,
        scores=scores,
        rel_known=rel,
        rel_online=rel,
        available=chans,
        metadata={"seed": seed, "split": split, **(metadata or {})},
    )


def _slices(task: str = "material"):
    spec = task_spec(task)
    source_tasks = [t for t in ("contact", "distance", "occlusion") if t != task]
    source_train = [
        _row(t, "train", n=100, seed=10 + i, shift=0.4,
             channels=spec.available, metadata={"seed": i})
        for i, t in enumerate(source_tasks)
    ]
    source_cal = [
        _row(t, "cal", n=40, seed=20 + i, shift=0.4,
             channels=spec.available, metadata={"seed": i})
        for i, t in enumerate(source_tasks)
    ]
    target_train = [_row(task, "train", n=100, seed=1, shift=-0.5,
                         channels=spec.available, metadata={"seed": 0})]
    target_cal = [
        _row(task, "cal", n=60, seed=2, shift=-0.5,
             channels=spec.available, metadata={"seed": 1}),
        _row(task, "cal", n=60, seed=3, shift=-0.5,
             channels=spec.available, metadata={"seed": 2}),
    ]
    target_test = [
        _row(task, "test", n=80, seed=4, shift=-0.5,
             channels=spec.available, metadata={"seed": 3}),
        _row(task, "test", n=80, seed=5, shift=-0.5,
             channels=spec.available, metadata={"seed": 4}),
    ]
    return {
        "source_train": source_train,
        "source_cal": source_cal,
        "target_train": target_train,
        "target_cal": target_cal,
        "target_test": target_test,
    }


def test_hierarchical_fit_shares_slope_and_has_task_intercepts():
    sl = _slices()
    h = fit_hierarchical_calibration(sl["source_train"], "force")
    assert set(h.task_intercepts) == {"contact", "distance", "occlusion"}
    assert h.source_tasks == ("contact", "distance", "occlusion")
    assert np.isfinite(h.slope) and h.slope > 0.0
    assert np.isfinite(h.prior_mean)
    assert h.prior_sd >= 1.5


def test_shrinkage_moves_toward_target_as_k_grows():
    rng = np.random.default_rng(7)
    x = np.linspace(-3.0, 3.0, 500)
    y = (rng.random(len(x)) < _sigmoid(1.0 * x + 2.5)).astype(np.float64)
    prior_mean, prior_sd = -1.0, 1.5
    # Random subsets, not the first k sorted frames: a contiguous slice of
    # linspace covers only one region of x and can be separable.
    order = rng.permutation(len(x))

    def subset(k: int):
        idx = order[:k]
        return x[idx], y[idx]

    # Weakly penalised target MLE (kept finite by a wide prior).
    mle = fit_target_intercept(1.0, x, y, prior_mean=0.0, prior_sd=10.0)
    x10, y10 = subset(10)
    x100, y100 = subset(100)
    b10 = fit_target_intercept(1.0, x10, y10,
                               prior_mean=prior_mean, prior_sd=prior_sd)
    b100 = fit_target_intercept(1.0, x100, y100,
                                prior_mean=prior_mean, prior_sd=prior_sd)
    b500 = fit_target_intercept(1.0, x, y,
                                prior_mean=prior_mean, prior_sd=prior_sd)

    assert abs(b10 - mle) >= abs(b100 - mle) - 1e-9
    assert abs(b100 - mle) >= abs(b500 - mle) - 1e-9
    # k=0 (no data) stays at the source prior.
    assert fit_target_intercept(1.0, [], [], prior_mean=prior_mean,
                                prior_sd=prior_sd) == pytest.approx(prior_mean)


def test_quantile_k0_alignment_is_stable():
    rng = np.random.default_rng(11)
    source = rng.normal(0.0, 1.0, 2000)
    target = rng.normal(3.0, 0.5, 2000)
    qm = fit_quantile_map(source, target)
    mapped = qm.apply(_sigmoid(target))
    assert np.all(np.isfinite(mapped))
    assert abs(float(np.median(mapped)) - float(np.median(source))) < 0.15
    # Degenerate target distribution must not produce NaN/inf.
    qd = fit_quantile_map(source, np.zeros(100))
    out = qd.apply(np.array([0.1, 0.5, 0.9]))
    assert np.all(np.isfinite(out))


def test_sample_labeled_frames_is_balanced_and_deterministic():
    rows = _slices()["target_cal"]
    a, n_a = sample_labeled_frames(rows, 10, seed=123)
    b, n_b = sample_labeled_frames(rows, 10, seed=123)
    assert n_a == n_b == 10
    assert [(x.row_index, x.frame_index) for x in a] == \
           [(x.row_index, x.frame_index) for x in b]
    labels = [x.label for x in a]
    assert 0 < sum(labels) < len(labels)  # both classes present


def test_arms_have_matching_output_shape_and_range():
    sl = _slices()
    test = sl["target_test"]
    expected = sum(len(r.y) for r in test)
    configs = [
        ("per_task", 0),
        ("pooled", 0),
        ("hier_shrink", 0),
        ("hier_shrink", 5),
        ("hier_shrink", 20),
        ("quantile_k0", 0),
    ]
    for arm, k in configs:
        fit = fit_calibration_transfer(
            "material",
            sl["source_train"], sl["source_cal"],
            sl["target_train"], sl["target_cal"],
            arm=arm, k=k, seed=20261129,
        )
        y, p = fit.predict(test)
        assert len(y) == len(p) == expected, (arm, k, len(y), len(p), expected)
        assert np.all(np.isfinite(p)), (arm, k)
        assert np.all((p >= 0.0) & (p <= 1.0)), (arm, k)
        metrics = fit.evaluate(test)
        assert metrics["f1"] is not None
        assert metrics["coverage"] == 1.0
        assert metrics["seed_f1_mean"] is not None


def test_rank_auc_is_orientation_correct():
    assert _auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert _auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)
