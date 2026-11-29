"""Pre-registered bars for the task-conditioned routing experiment.

Executable form of ``docs/plans/PSS-任务条件化路由实验计划.md`` section 6.
Fixed before the run; a mismatch is a harness bug or a false pre-registration,
never a reason to relax a bar after seeing results.

The bars are **deltas**, not absolute F1.  Absolute F1 depends on the task
suite's difficulty (the drop scenarios are short, the material channels are
synthetic proxies); the claim is that routing does not fall behind the best
single channel and recovers the fixed-fusion deficit where one exists.
"""

from __future__ import annotations

from collections.abc import Mapping

__all__ = [
    "BARS",
    "TASK_BARS",
    "check_task_routing_preregistration",
    "routing_decision",
]

BARS = {
    # Section 6.1: gate must not fall behind the task's best single channel.
    "gate_vs_best_single_min": -0.020,
    # Section 6.1: on tasks where fixed fusion is materially worse, gate must
    # recover at least +0.05 over it.
    "gate_vs_fixed_fusion_min": 0.050,
    "fixed_fusion_materially_worse": 0.020,
    # Section 6.2: routing diagnostics.
    "authority_weight_min": 0.50,
    "non_authority_gap_min": 0.20,
    "ece_max": 0.05,
    "abstention_precision_min": 0.90,
    "abstention_coverage_min": 0.80,
    "routing_latency_ms_max": 5.0,
    # Section 6.3: leave-one-task-out generalisation.
    "loto_vs_best_single_min": -0.030,
}

TASK_BARS = {
    "contact": {
        "authority_channel": "force",
        "note": "force is the GT source; a non-force winner means the suite or the prior is wrong",
    },
    "distance": {
        "authority_channel": "geometry",
        "note": "geometry sees the clean pose; vision must be close but not ahead",
    },
    "material": {
        "authority_channel": "audio",
        "note": "audio/tactile tie is acceptable; force is auxiliary by design",
    },
    "occlusion": {
        "authority_channel": "vision",
        "note": "vision is the only channel that sees the occluder",
    },
}


def _f(value) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def check_task_routing_preregistration(observed: Mapping[str, Mapping[str, object]]) -> dict:
    """Compare observed per-task routing diagnostics against the frozen bars.

    ``observed`` maps task -> metrics.  A task absent from ``observed`` is not
    checked, so stage-by-stage runs remain usable.  A task present but missing
    a declared metric is a mismatch: an unmeasured claim must not look passing.
    """
    mismatches: list[str] = []
    not_exercised: list[str] = []
    checked = 0

    for task in ("contact", "distance", "material", "occlusion"):
        row = observed.get(task)
        if row is None:
            continue
        checked += 1
        arms = row.get("f1", {})
        gate = _f(arms.get("task_gate"))
        best = _f(arms.get("best_single"))
        fixed = _f(arms.get("fixed_fusion"))

        if gate is None or best is None:
            mismatches.append(f"{task}: missing task_gate/best_single F1")
        elif gate < best + BARS["gate_vs_best_single_min"]:
            mismatches.append(
                f"{task}.task_gate={gate:.4f} < best_single{best:+.4f} "
                f"- {abs(BARS['gate_vs_best_single_min']):.3f}"
            )

        fixed_worse = (
            fixed is not None and best is not None
            and fixed < best - BARS["fixed_fusion_materially_worse"]
        )
        if fixed_worse:
            if gate is None or fixed is None:
                mismatches.append(f"{task}: fixed fusion is worse but gate/fixed missing")
            elif gate < fixed + BARS["gate_vs_fixed_fusion_min"]:
                mismatches.append(
                    f"{task}.task_gate={gate:.4f} < fixed_fusion{fixed:+.4f} "
                    f"+ {BARS['gate_vs_fixed_fusion_min']:.3f}"
                )

        auth_w = _f(row.get("authority_weight"))
        non_auth_w = _f(row.get("non_authority_weight"))
        if auth_w is None or non_auth_w is None:
            mismatches.append(f"{task}: missing authority/non-authority weight")
        else:
            if auth_w < BARS["authority_weight_min"]:
                mismatches.append(
                    f"{task}.authority_weight={auth_w:.4f} < {BARS['authority_weight_min']:.2f}"
                )
            if auth_w - non_auth_w < BARS["non_authority_gap_min"]:
                mismatches.append(
                    f"{task}.authority_gap={auth_w - non_auth_w:.4f} "
                    f"< {BARS['non_authority_gap_min']:.2f}"
                )

        ece = _f(row.get("ece"))
        if ece is None:
            mismatches.append(f"{task}: missing ECE")
        elif ece > BARS["ece_max"]:
            mismatches.append(f"{task}.ece={ece:.4f} > {BARS['ece_max']:.2f}")

        abst = row.get("abstention", {}) or {}
        coverage = _f(abst.get("coverage"))
        precision = _f(abst.get("precision"))
        n_abstain = abst.get("n_abstain")
        if coverage is not None:
            if coverage < BARS["abstention_coverage_min"]:
                mismatches.append(
                    f"{task}.abstention_coverage={coverage:.4f} "
                    f"< {BARS['abstention_coverage_min']:.2f}"
                )
            elif n_abstain is not None and int(n_abstain) < 10:
                # Too few abstentions to estimate precision; the arm did not
                # claim abstention at this operating point.
                not_exercised.append(
                    f"{task}: abstention not exercised (n_abstain={int(n_abstain)})"
                )
            elif precision is None:
                not_exercised.append(f"{task}: abstention precision undefined")
            elif precision < BARS["abstention_precision_min"]:
                mismatches.append(
                    f"{task}.abstention_precision={precision:.4f} "
                    f"< {BARS['abstention_precision_min']:.2f}"
                )

        latency = _f(row.get("latency_ms"))
        if latency is None:
            mismatches.append(f"{task}: missing routing latency")
        elif latency > BARS["routing_latency_ms_max"]:
            mismatches.append(
                f"{task}.latency_ms={latency:.3f} > {BARS['routing_latency_ms_max']:.1f}"
            )

        loto = row.get("loto", {}) or {}
        loto_gate = _f(loto.get("task_gate"))
        loto_best = _f(loto.get("best_single"))
        if loto_gate is not None and loto_best is not None:
            if loto_gate < loto_best + BARS["loto_vs_best_single_min"]:
                mismatches.append(
                    f"{task}.loto_gate={loto_gate:.4f} < loto_best{loto_best:+.4f} "
                    f"- {abs(BARS['loto_vs_best_single_min']):.3f}"
                )

    return {
        "ok": not mismatches,
        "mismatches": mismatches,
        "not_exercised": not_exercised,
        "checked": checked,
    }


def routing_decision(observed: Mapping[str, Mapping[str, object]]) -> str:
    """R3 H go/no-go, computed only from the pre-registered primary bars.

    ``H_GO`` requires every task to clear the best-single bar and every task
    where fixed fusion is materially worse to clear the +0.05 recovery bar.
    Diagnostic bars (weights, ECE, abstention) are reported but do not gate
    the H decision; they gate the *defaultisation* decision in R6.
    """
    for task in ("contact", "distance", "material", "occlusion"):
        row = observed.get(task)
        if row is None:
            return "H_INCOMPLETE"
        arms = row.get("f1", {})
        gate = _f(arms.get("task_gate"))
        best = _f(arms.get("best_single"))
        fixed = _f(arms.get("fixed_fusion"))
        if gate is None or best is None:
            return "H_INCOMPLETE"
        if gate < best + BARS["gate_vs_best_single_min"]:
            return "H_NO_GO"
        if (
            fixed is not None
            and best is not None
            and fixed < best - BARS["fixed_fusion_materially_worse"]
            and gate < fixed + BARS["gate_vs_fixed_fusion_min"]
        ):
            return "H_NO_GO"
    return "H_GO"
