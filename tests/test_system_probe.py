"""Tests for the controlled system probe (``pss.eval.system_probe``)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from pss.eval.system_probe import (
    CLAIM_SCOPE,
    FRAMES,
    OOD_HORIZON,
    OOD_LAYOUTS,
    OOD_SOLVABLE_LAYOUTS,
    OOD_UNSOLVABLE_LAYOUTS,
    PROBE_NAME,
    REPO_ROOT,
    _run_planning,
    _run_trust,
    run_probe,
    write_probe,
)

EXPECTED_DIMENSIONS = {
    "entity": ("idf1", "id_retention", "duplicate_rate"),
    "relation": (
        "relation_f1",
        "consistency_violation_rate",
        "relation_ood_success",
    ),
    "memory": (
        "edited_accuracy_gap",
        "old_accuracy_gap",
        "forgetting_gap",
        "rollback_gap",
        "old_fact_query_gap",
        "fact_retention_gap",
    ),
    "planning": (
        "ood_task_success",
        "ood_solvable_success",
        "recovery_rate",
        "recovery_given_detour",
        "safety_violation_rate",
    ),
    "trust": (
        "selective_accuracy",
        "selective_coverage",
        "conflict_f1",
        "audit_completeness",
    ),
}


@pytest.fixture(scope="module")
def seed0_payload():
    return run_probe([0])


def test_seed0_runs_and_all_five_dimensions_have_values(seed0_payload):
    payload = seed0_payload
    assert payload["schema"] == "pss_system_probe_v1"
    assert payload["arm"] == "realistic"
    assert set(payload["dimensions"]) == set(EXPECTED_DIMENSIONS)
    for dim, names in EXPECTED_DIMENSIONS.items():
        metrics = payload["dimensions"][dim]
        for name in names:
            assert name in metrics, (dim, name)
            assert metrics[name]["mean"] is not None, (dim, name)
            assert metrics[name]["n"] == 1
            assert isinstance(metrics[name]["discriminating"], bool)
            assert metrics[name]["source"]["result"].startswith(
                f"probe.json#dimensions/{dim}/"
            )
            assert metrics[name]["source"]["code"].startswith("pss/eval/system_probe.py")


def test_realistic_and_oracle_arms_are_both_reported(seed0_payload):
    arms = seed0_payload["arms"]
    assert "realistic" in arms and "oracle" in arms
    assert arms["realistic"]["tier"] == "real"
    assert arms["oracle"]["tier"] == "identity_oracle"
    assert arms["oracle_tracker"]["tier"] == "oracle"
    delta = arms["delta_realistic_minus_oracle"]
    assert "idf1" in delta["entity"]
    assert delta["entity"]["idf1"] is not None

    # The main scorecard arm is realistic; the oracle arm is a contrast only.
    assert seed0_payload["dimensions"]["entity"]["idf1"]["mean"] == pytest.approx(
        arms["realistic"]["entity"]["idf1"]["mean"]
    )


def test_ood_layout_set_has_solvable_and_unsolvable_cases():
    assert len(OOD_LAYOUTS) >= 6
    assert len(OOD_SOLVABLE_LAYOUTS) >= 3
    assert len(OOD_UNSOLVABLE_LAYOUTS) >= 2
    assert len(OOD_SOLVABLE_LAYOUTS) + len(OOD_UNSOLVABLE_LAYOUTS) == len(
        OOD_LAYOUTS
    )
    names = [layout["name"] for layout in OOD_LAYOUTS]
    assert len(set(names)) == len(names)


def test_planning_id_ood_and_recovery_are_distinguishable():
    runs = [_run_planning(seed) for seed in (0, 1, 2)]
    id_success = [run["id_task_success"] for run in runs]
    raw_ood = [run["ood_task_success"] for run in runs]
    raw_recovery = [run["recovery_rate"] for run in runs]
    # ID is the easy in-distribution task; raw OOD/recovery vary because the
    # held-out set mixes solvable, over-horizon and unsolvable layouts.
    assert set(id_success) == {1.0}
    assert len(set(raw_ood)) > 1, raw_ood
    assert len(set(raw_recovery)) > 1, raw_recovery

    # Attribution: horizon-bounded solvable success and unsolvable detection
    # are separate.  Different seeds get solvable layouts of different
    # difficulty, so success is not saturated at 1.0.
    solvable_success = [
        run["ood_solvable_success"]
        for run in runs
        if run["ood_solvable_success"] is not None
    ]
    unsolvable_detected = [
        run["unsolvable_detected"]
        for run in runs
        if run["unsolvable_detected"] is not None
    ]
    assert solvable_success and len(set(solvable_success)) > 1, solvable_success
    assert set(solvable_success) <= {0.0, 1.0}
    assert unsolvable_detected and all(
        value == 1.0 for value in unsolvable_detected
    )
    assert len(unsolvable_detected) == 3
    # Every solvable layout is genuinely connected (ground truth connectivity,
    # independent of whatever A* returns); the over-horizon one just exceeds
    # the fixed action budget.
    assert all(run["ood_solvable_unbounded_success"] == 1.0 for run in runs)
    assert any(
        run["ood_solvable_success"] == 0.0
        and (run["ood_solvable_plan_length"] or 0) > OOD_HORIZON
        for run in runs
    )
    # The corridor has no detour, so it is excluded from the adjusted metric.
    detour_values = [
        run["recovery_given_detour"]
        for run in runs
        if run["recovery_given_detour"] is not None
    ]
    assert detour_values and all(value == 1.0 for value in detour_values)
    assert sum(run["recovery_detour_available"] for run in runs) == 2
    layouts = {run["ood_layout"] for run in runs}
    assert len(layouts) > 1
    assert all(run["ood_unsolvable_layout"] for run in runs)


def test_conflict_f1_uses_independent_gt_and_can_be_missed():
    runs = [_run_trust(seed) for seed in (0, 1, 2)]
    for run in runs:
        assert run["n_injected_conflicts"] >= 1
        # Precision is exact because the service only flags true GT conflicts.
        assert run["conflict_precision"] == pytest.approx(1.0)
    # At least one seed includes front/behind contradictions that the service
    # does not check, so recall is below 1 and F1 is not saturated.
    assert any(run["conflict_recall"] < 1.0 for run in runs)
    assert any(run["conflict_f1"] < 1.0 for run in runs)


def test_discriminating_flags_are_reported(seed0_payload):
    entries = [
        entry
        for metrics in seed0_payload["dimensions"].values()
        for entry in metrics.values()
    ]
    flags = [entry["discriminating"] for entry in entries]
    assert all(isinstance(flag, bool) for flag in flags)
    assert any(flags) and not all(flags)
    for entry in entries:
        if entry["discriminating"]:
            assert entry["discriminating_basis"]
        else:
            assert entry["non_discriminating_reason"]
    assert seed0_payload["non_discriminating"]


def test_protocol_declares_scope_and_provenance(seed0_payload):
    protocol = seed0_payload["protocol"]
    assert protocol["dataset"] == "synthetic probe"
    assert protocol["seeds"] == [0]
    assert protocol["frames"] == FRAMES
    assert protocol["n_episodes"] >= 1
    assert protocol["claim_scope"] == CLAIM_SCOPE
    assert "not a SOTA claim" in protocol["claim_scope"]
    assert protocol["frozen"]["paths_not_modified"]
    assert all(
        value for value in protocol["frozen"]["hashes"].values()
    ), protocol["frozen"]["hashes"]


def test_no_entity_control_degrades_identity_metrics(seed0_payload):
    control = seed0_payload["negative_controls"]["no_entity"]["entity"]
    full = seed0_payload["dimensions"]["entity"]
    assert control["idf1"]["mean"] < full["idf1"]["mean"]
    assert control["id_retention"]["mean"] < full["id_retention"]["mean"]
    assert control["duplicate_rate"]["mean"] > full["duplicate_rate"]["mean"]


def test_no_audit_control_degrades_audit_completeness(seed0_payload):
    control = seed0_payload["negative_controls"]["no_audit"]["trust"][
        "audit_completeness"
    ]
    full = seed0_payload["dimensions"]["trust"]["audit_completeness"]
    assert control["mean"] < full["mean"]
    assert control["mean"] == 0.0
    # Audit completeness is constant per seed; its discriminating flag is
    # driven by the negative control, not by seed variance.
    assert full["discriminating"] is True
    assert full["discriminating_basis"] == "negative_control"
    basis = seed0_payload["protocol"]["audit_completeness_basis"]
    assert "negative_control" in basis
    assert "seed variance" in basis.lower()


def test_no_memory_control_loses_entity_linked_facts(seed0_payload):
    full = seed0_payload["per_seed"]["0"]["memory"]
    control = seed0_payload["per_seed"]["0"]["memory_no_memory"]
    # Full keeps the track through occlusion; no_memory drops it, so facts
    # attached to the pre-occlusion entity no longer resolve after re-entry.
    assert full["fact_retention"] == 1.0
    assert control["fact_retention"] < full["fact_retention"]
    assert control["edited_accuracy"] < full["edited_accuracy"]
    assert control["old_accuracy"] < full["old_accuracy"]
    assert control["bad_fact_removed"] < full["bad_fact_removed"]

    memory = seed0_payload["dimensions"]["memory"]
    assert memory["fact_retention_gap"]["mean"] > 0.0
    assert memory["fact_retention_gap"]["discriminating"] is True
    assert memory["edited_accuracy_gap"]["discriminating"] is True
    # The gap itself is constant per seed, so the flag comes from the arm
    # contrast and the entry says so rather than pretending seed variance.
    assert memory["fact_retention_gap"]["seed_variance"] is False
    assert memory["fact_retention_gap"]["arms_differ"] is True
    assert memory["fact_retention_gap"]["discriminating_basis"] == (
        "negative_control"
    )

    assert "no_memory" in seed0_payload["protocol"]["negative_controls"]
    negative = seed0_payload["negative_controls"]["no_memory"]
    assert negative["memory"]["fact_retention"]["mean"] < 1.0
    assert negative["delta_vs_full"]["fact_retention"] > 0.0
    assert negative["paired_gap_names"]["fact_retention"] == (
        "fact_retention_gap"
    )


def test_probe_does_not_import_frozen_eval_metrics():
    source_path = REPO_ROOT / "pss" / "eval" / "system_probe.py"
    source = source_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    assert not any(
        name == "pss.eval.metrics" or name.startswith("pss.eval.metrics.")
        for name in imported
    ), imported
    assert "from pss.eval import metrics" not in source
    assert "pss.eval.metrics" not in source


def test_write_probe_emits_json_md_and_manifest(tmp_path):
    payload = write_probe(tmp_path / "probe", [0])
    assert (tmp_path / "probe" / PROBE_NAME).is_file()
    assert (tmp_path / "probe" / "probe.md").is_file()

    stored = json.loads(
        (tmp_path / "probe" / PROBE_NAME).read_text(encoding="utf-8")
    )
    assert stored["protocol"] == payload["protocol"]
    assert "0" in stored["per_seed"]

    manifest = json.loads(
        (tmp_path / "probe" / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["seeds"] == [0]
    assert manifest["extra"]["schema"] == payload["schema"]
    assert manifest["extra"]["claim_scope"] == CLAIM_SCOPE


def test_multi_seed_aggregates_mean_and_std():
    payload = run_probe([0, 1])
    entity = payload["dimensions"]["entity"]["idf1"]
    assert entity["n"] == 2
    assert len(entity["per_seed"]) == 2
    mean = sum(entity["per_seed"]) / 2.0
    assert entity["mean"] == pytest.approx(mean)
