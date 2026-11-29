"""Pre-registered protocol for the I1 cross-task calibration transfer experiment.

Written **before** the test split is evaluated.  ``PREREGISTERED_BEFORE_RUN`` and
``PREREGISTERED_AT_UTC`` record that fact.  The bars below are copied from
``research/02_ideas/I1.md`` and ``research/03_decision_B.md``; a mismatch after
the run is a harness bug or a false pre-registration, never a reason to relax a
bar.

Scope
-----
This is a **mechanism-only** experiment.  The data are MuJoCo proxies (tier B),
the channels are generated from the same contact mechanics that define the
labels (``configs/channel_provenance.json``), and the test split is six seeds.
Nothing here supports a capability or SOTA claim.  The only admissible reading
is: "on this proxy, plugging a known calibration-transfer mechanism into the
routing vote changes the LOTO F1 to X".

Primary question
----------------
Does a source-task hierarchical calibration prior plus a small target-task
labelled refit recover the leave-one-task-out (LOTO) F1 that per-channel
calibration fitted on unrelated source tasks loses?

Primary bars (fixed at ``PRIMARY_K``)
-------------------------------------
* material LOTO F1 >= 0.90 (pooled baseline 0.250)
* contact LOTO F1 >= 0.75 (pooled baseline 0.647)
* no task falls more than 0.03 below its own ``per_task`` calibration

Kill criterion (fixed at ``KILL_K``)
------------------------------------
If material < 0.60, contact < 0.72, or any task regresses more than 0.03
relative to ``per_task`` at k=20, the mechanism is rejected and the line of
work stops.

Statistics
----------
The primary delta (``hier_shrink`` at ``PRIMARY_K`` minus ``pooled``) gets a
paired cluster bootstrap over test pair-series (``scenario_id``), at least 2000
resamples, 95% percentile interval.  The delta is supported only if the interval
excludes zero.

Zero-shot scope
---------------
``hier_shrink`` at k=0 and the ``quantile_k0`` control use no target labels.
If only k>0 clears the bars, the conclusion is limited to deployment-time
few-shot refitting and must not be phrased as zero-shot transfer.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = [
    "ARMS",
    "BARS",
    "BOOTSTRAP",
    "CONTROL_TASKS",
    "HYPOTHESES",
    "KILL",
    "K_VALUES",
    "MEASUREMENT_SCOPE",
    "PREREGISTERED_AT_UTC",
    "PREREGISTERED_BEFORE_RUN",
    "PRIMARY_K",
    "PRIMARY_TASKS",
    "TASKS",
    "calibration_transfer_decision",
]

PREREGISTERED_BEFORE_RUN = True
PREREGISTERED_AT_UTC = "2026-11-29T06:30:55+00:00"

#: Test seeds are 3, 4, 5; train seeds 0, 1; cal seed 2 (unchanged from rows.json).
SEEDS = (0, 1, 2, 3, 4, 5)

TASKS: tuple[str, ...] = ("contact", "distance", "material", "occlusion")
PRIMARY_TASKS: tuple[str, ...] = ("contact", "material")
CONTROL_TASKS: tuple[str, ...] = ("distance", "occlusion")

#: k = number of labelled *frames* drawn from the target task's cal split.
#: The material cal split has only 42 frames (6 positive), so k is frames, not
#: pair-series; the sampler caps k at the number of available cal frames.
K_VALUES: tuple[int, ...] = (0, 5, 10, 20)
PRIMARY_K = 10
KILL_K = 20

ARMS: tuple[str, ...] = ("per_task", "pooled", "hier_shrink", "quantile_k0")

BARS = {
    # research/02_ideas/I1.md, restated in research/03_decision_B.md
    "material_loto_f1_min": 0.90,
    "contact_loto_f1_min": 0.75,
    # "不伤害": no task may fall behind its own per-task calibration.
    "per_task_regression_max": 0.03,
}

KILL = {
    "material_f1_min_at_k20": 0.60,
    "contact_f1_min_at_k20": 0.72,
    "per_task_regression_max": 0.03,
}

BOOTSTRAP = {
    "resamples": 2000,
    "confidence": 0.95,
    "unit": "scenario_id",
    "seed": 20261129,
    "min_resamples": 2000,
}

#: Hierarchical source fit and target refit hyper-parameters.  Fixed here so the
#: source fit is not tuned against the test split.
HIERARCHY = {
    "slope_prior_mean": 1.0,
    "slope_ridge": 0.25,      # Gaussian prior sd = 2.0 on the shared slope
    "intercept_ridge": 0.02,  # Gaussian prior sd ~= 7.1 on source intercepts
    "intercept_prior_sd_floor": 1.5,
    "intercept_prior_sd_cap": 5.0,
    "quantile_levels": 99,
    "quantile_min": 0.01,
    "quantile_max": 0.99,
}

HYPOTHESES = {
    "H1_material_bar": (
        "hier_shrink at k=10 reaches material LOTO F1 >= 0.90 "
        "(pooled baseline 0.250)."
    ),
    "H2_contact_bar": (
        "hier_shrink at k=10 reaches contact LOTO F1 >= 0.75 "
        "(pooled baseline 0.647)."
    ),
    "H3_no_harm": (
        "No task at k=10 falls more than 0.03 below its own per_task "
        "calibration F1."
    ),
    "H4_zero_shot": (
        "hier_shrink at k=0 (no target labels) also clears both primary bars."
    ),
    "H5_paired_ci": (
        "The paired cluster-bootstrap 95% CI of "
        "(hier_shrink k=10 - pooled) excludes zero for both contact and "
        "material."
    ),
}

MEASUREMENT_SCOPE = {
    "data": "MuJoCo proxy suite, 138 pair-series, seeds 0-5",
    "tier": "B",
    "channel_provenance": "configs/channel_provenance.json",
    "same_source_channels": True,
    "allowed_claim": "mechanism-only, on this proxy",
    "forbidden_claims": [
        "capability improvement",
        "SOTA improvement",
        "zero-shot transfer if only k>0 passes",
        "routing-rule improvement if the gain is calibration absorption",
    ],
}


def _f(value: Any) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out else None  # NaN -> None


def _arm_f1(results: Mapping, task: str, arm: str, k: int | None = None) -> float | None:
    task_row = (results.get("tasks") or {}).get(task) or {}
    if arm == "per_task":
        return _f((task_row.get("per_task") or {}).get("f1"))
    if arm == "pooled":
        return _f(((task_row.get("arms") or {}).get("pooled") or {}).get("f1"))
    if arm == "hier_shrink":
        return _f(
            (((task_row.get("arms") or {}).get("hier_shrink") or {}).get(str(k)) or {}).get("f1")
        )
    if arm == "quantile_k0":
        return _f(
            (((task_row.get("arms") or {}).get("quantile_k0") or {}).get("0") or {}).get("f1")
        )
    return None


def _bootstrap_ci(results: Mapping, task: str, comparison: str) -> dict | None:
    boot = ((results.get("bootstrap") or {}).get(task) or {}).get(comparison)
    if not isinstance(boot, Mapping):
        return None
    return {
        "delta": _f(boot.get("delta")),
        "ci_low": _f(boot.get("ci_low")),
        "ci_high": _f(boot.get("ci_high")),
        "n_bootstrap": boot.get("n_bootstrap"),
    }


def calibration_transfer_decision(results: Mapping) -> dict:
    """Apply the frozen bars, no-harm rule, kill rule and CI rule.

    ``results`` is the schema written by
    ``pss/eval/scripts/run_calibration_transfer.py``.  Missing values are
    failures, not passes: an unmeasured claim must not look supported.
    """
    checks: list[dict] = []

    def record(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    def require_f1(task: str, arm: str, k: int | None, label: str) -> float | None:
        value = _arm_f1(results, task, arm, k)
        if value is None:
            record(label, False, f"{task}/{arm}/k={k}: missing F1")
        return value

    # -- primary bars -------------------------------------------------------
    material = require_f1("material", "hier_shrink", PRIMARY_K, "material_bar")
    if material is not None:
        record(
            "material_bar",
            material >= BARS["material_loto_f1_min"],
            f"material hier_shrink k={PRIMARY_K} F1={material:.4f} "
            f"vs bar {BARS['material_loto_f1_min']:.2f}",
        )

    contact = require_f1("contact", "hier_shrink", PRIMARY_K, "contact_bar")
    if contact is not None:
        record(
            "contact_bar",
            contact >= BARS["contact_loto_f1_min"],
            f"contact hier_shrink k={PRIMARY_K} F1={contact:.4f} "
            f"vs bar {BARS['contact_loto_f1_min']:.2f}",
        )

    # -- no harm against per-task calibration -------------------------------
    no_harm = True
    for task in TASKS:
        f1 = _arm_f1(results, task, "hier_shrink", PRIMARY_K)
        base = _arm_f1(results, task, "per_task")
        if f1 is None or base is None:
            record("no_harm", False, f"{task}: missing hier_shrink/per_task F1")
            no_harm = False
            continue
        regression = base - f1
        ok = regression <= BARS["per_task_regression_max"] + 1e-12
        no_harm &= ok
        record(
            "no_harm",
            ok,
            f"{task}: per_task={base:.4f}, hier_shrink k={PRIMARY_K}={f1:.4f}, "
            f"regression={regression:+.4f}",
        )
    record("no_harm_all", no_harm, "all four tasks within the 0.03 regression cap")

    # -- kill rule ----------------------------------------------------------
    kill_hits: list[str] = []
    for task, key in (("material", "material_f1_min_at_k20"),
                      ("contact", "contact_f1_min_at_k20")):
        f1 = _arm_f1(results, task, "hier_shrink", KILL_K)
        if f1 is None or f1 < KILL[key]:
            kill_hits.append(
                f"{task} k={KILL_K}: F1={f1} < {KILL[key]:.2f}"
            )
    for task in TASKS:
        f1 = _arm_f1(results, task, "hier_shrink", KILL_K)
        base = _arm_f1(results, task, "per_task")
        if f1 is None or base is None:
            kill_hits.append(f"{task} k={KILL_K}: missing hier_shrink/per_task F1")
        elif base - f1 > KILL["per_task_regression_max"] + 1e-12:
            kill_hits.append(
                f"{task} k={KILL_K}: regression {base - f1:+.4f} > "
                f"{KILL['per_task_regression_max']:.2f}"
            )
    record("kill_rule", not kill_hits, "; ".join(kill_hits) if kill_hits else "not triggered")

    # -- paired bootstrap ---------------------------------------------------
    ci_ok = True
    for task in PRIMARY_TASKS:
        ci = _bootstrap_ci(results, task, f"hier_shrink_k{PRIMARY_K}_vs_pooled")
        if ci is None:
            record("paired_ci", False, f"{task}: missing paired bootstrap")
            ci_ok = False
            continue
        n_boot = ci.get("n_bootstrap")
        enough = isinstance(n_boot, int) and n_boot >= BOOTSTRAP["min_resamples"]
        excludes_zero = (
            ci["ci_low"] is not None
            and ci["ci_high"] is not None
            and (ci["ci_low"] > 0.0 or ci["ci_high"] < 0.0)
        )
        ok = bool(enough and excludes_zero)
        ci_ok &= ok
        record(
            "paired_ci",
            ok,
            f"{task}: delta={ci['delta']:+.4f} "
            f"CI=[{ci['ci_low']:+.4f}, {ci['ci_high']:+.4f}], "
            f"n_bootstrap={n_boot}, excludes_zero={excludes_zero}",
        )
    record("paired_ci_all", ci_ok, "both primary deltas exclude zero with >=2000 resamples")

    # -- hypothesis verdicts ------------------------------------------------
    h1 = _arm_f1(results, "material", "hier_shrink", PRIMARY_K)
    h2 = _arm_f1(results, "contact", "hier_shrink", PRIMARY_K)
    zero_material = _arm_f1(results, "material", "hier_shrink", 0)
    zero_contact = _arm_f1(results, "contact", "hier_shrink", 0)
    hypotheses = {
        "H1_material_bar": {
            "passed": h1 is not None and h1 >= BARS["material_loto_f1_min"],
            "observed": h1,
            "bar": BARS["material_loto_f1_min"],
        },
        "H2_contact_bar": {
            "passed": h2 is not None and h2 >= BARS["contact_loto_f1_min"],
            "observed": h2,
            "bar": BARS["contact_loto_f1_min"],
        },
        "H3_no_harm": {"passed": no_harm},
        "H4_zero_shot": {
            "passed": (
                zero_material is not None
                and zero_contact is not None
                and zero_material >= BARS["material_loto_f1_min"]
                and zero_contact >= BARS["contact_loto_f1_min"]
            ),
            "observed": {"material": zero_material, "contact": zero_contact},
        },
        "H5_paired_ci": {"passed": ci_ok},
    }

    kill_triggered = bool(kill_hits)
    supported = bool(
        PREREGISTERED_BEFORE_RUN
        and not kill_triggered
        and hypotheses["H1_material_bar"]["passed"]
        and hypotheses["H2_contact_bar"]["passed"]
        and hypotheses["H3_no_harm"]["passed"]
        and hypotheses["H5_paired_ci"]["passed"]
    )
    if supported and not hypotheses["H4_zero_shot"]["passed"]:
        scope = "few-shot only (k>0); zero-shot transfer not demonstrated"
    elif supported:
        scope = "few-shot and zero-shot on this proxy"
    else:
        scope = "not supported"

    return {
        "preregistered_before_run": PREREGISTERED_BEFORE_RUN,
        "preregistered_at_utc": PREREGISTERED_AT_UTC,
        "supported": supported,
        "kill_triggered": kill_triggered,
        "kill_hits": kill_hits,
        "scope": scope,
        "checks": checks,
        "hypotheses": hypotheses,
    }
