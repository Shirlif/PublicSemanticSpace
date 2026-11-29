from __future__ import annotations

import json

import pytest

import pss
from pss.eval.system_scorecard import (
    DIMENSIONS,
    ENTRY_KEYS,
    REPO_ROOT,
    build_scorecard,
    build_scorecard_from_probe,
    dimensions_without_discriminating,
    main,
    render_markdown,
    write_scorecard,
)
from pss.eval.system_probe import write_probe
from pss.runtime import PSSRuntime
from pss.system import (
    DEFAULT_EXTENSIONS,
    DEFAULT_RUNTIME_OPTIONS,
    EXTENSION_REASONS,
    build_default_runtime,
    describe_default,
)


def _all_metrics(payload):
    return [m for dim in DIMENSIONS for m in payload["dimensions"][dim]]


def test_describe_default_reports_components_extensions_and_version():
    info = describe_default()
    assert info["version"] == pss.__version__
    assert info["components"]
    assert info["default_options"] == DEFAULT_RUNTIME_OPTIONS

    modules = [e["module"] for e in info["extensions"]]
    assert modules == list(DEFAULT_EXTENSIONS)
    for required in (
        "contact_event",
        "task_routing_authority_gate",
        "scene_3d",
        "boundary_prior",
    ):
        assert required in DEFAULT_EXTENSIONS
        assert required in EXTENSION_REASONS
        assert EXTENSION_REASONS[required].strip()


def test_build_default_runtime_uses_runtime_defaults(monkeypatch):
    # A fresh checkout has no learned checkpoints; allow the documented
    # fallback so the constructor still exercises the default wiring.
    monkeypatch.setenv("PSS_ALLOW_FALLBACK", "1")
    runtime = build_default_runtime()
    assert isinstance(runtime, PSSRuntime)
    assert runtime.audit_enabled is True
    assert runtime.uncertainty_enabled is True
    assert runtime.entities is not None
    assert runtime.relations is not None


def test_scorecard_has_five_dimensions_and_exact_entry_schema():
    payload, inputs = build_scorecard()
    assert set(payload["dimensions"]) == set(DIMENSIONS)

    for metric in _all_metrics(payload):
        assert tuple(metric) == ENTRY_KEYS
        assert metric["unit"]
        assert metric["source"]
        if metric["value"] is None:
            assert metric["status"].startswith("TBD(blocked: ")
            assert len(metric["status"]) > len("TBD(blocked: ")
        else:
            assert metric["status"] == "ok"

    # The scorecard must have read at least the tracked scorecards.
    names = {p.name for p in inputs}
    assert "S2_real.json" in names
    assert "S6.json" in names


def test_filled_values_point_at_existing_files():
    payload, _ = build_scorecard()
    for metric in _all_metrics(payload):
        if metric["value"] is not None:
            assert (REPO_ROOT / metric["source"]).is_file(), metric["source"]


def test_missing_metrics_are_tbd_not_placeholders():
    payload, _ = build_scorecard()
    tbd_names = {item["name"] for item in payload["tbd"]}
    # These three are blocked by construction in the current repo state.
    assert {"recovery_rate", "safety_violation_rate", "conflict_f1"} <= tbd_names

    for dim in DIMENSIONS:
        metrics = payload["dimensions"][dim]
        filled = sum(m["value"] is not None for m in metrics)
        assert payload["counts"][dim]["filled"] == filled


def test_write_scorecard_emits_json_md_and_manifest(tmp_path):
    out = write_scorecard(tmp_path / "scorecard")

    scorecard = json.loads((out / "scorecard.json").read_text(encoding="utf-8"))
    assert scorecard["schema"]
    markdown = (out / "scorecard.md").read_text(encoding="utf-8")
    assert "# PSS 默认系统记分卡" in markdown
    assert "TBD：缺什么、要跑什么命令" in markdown

    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["extra"]["schema"] == scorecard["schema"]
    assert manifest["inputs"]
    assert all(entry["exists"] for entry in manifest["inputs"])
    assert any(
        entry["path"].replace("\\", "/").endswith("scorecards/S2_real.json")
        for entry in manifest["inputs"]
    )


def test_render_markdown_lists_every_dimension():
    payload, _ = build_scorecard()
    markdown = render_markdown(payload)
    for dim in DIMENSIONS:
        assert f"## {dim}" in markdown


def test_cli_writes_scorecard(tmp_path):
    assert main(["--out", str(tmp_path / "cli")]) == 0
    assert (tmp_path / "cli" / "scorecard.json").is_file()
    assert (tmp_path / "cli" / "scorecard.md").is_file()
    assert (tmp_path / "cli" / "manifest.json").is_file()


# ── probe mode ─────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def probe_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("probe")
    write_probe(path, [0, 1, 2])
    return path


def test_probe_scorecard_fills_all_five_dimensions(probe_dir):
    payload, inputs = build_scorecard_from_probe(probe_dir)
    assert payload["mode"] == "probe"
    assert payload["claim_scope"] == (
        "mechanism measurement on a controlled probe; not a SOTA claim"
    )
    assert set(payload["dimensions"]) == set(DIMENSIONS)
    assert payload["tbd"] == []
    assert payload["arm"] == "realistic"
    assert payload["non_discriminating"]
    for dim in DIMENSIONS:
        assert payload["counts"][dim]["tbd"] == 0
        for metric in payload["dimensions"][dim]:
            assert tuple(metric) == ENTRY_KEYS
            assert metric["value"] is not None
            assert metric["status"] in {"ok", "non-discriminating"}
            assert isinstance(metric["discriminating"], bool)
            assert "probe.json#dimensions/" in metric["source"]
    statuses = {
        metric["status"]
        for dim in DIMENSIONS
        for metric in payload["dimensions"][dim]
    }
    # Seed 0 alone leaves several metrics deterministic, so both statuses must
    # be possible; saturation must not be reported as "ok".
    assert statuses == {"ok", "non-discriminating"}
    assert inputs and inputs[0].name == "probe.json"


def test_probe_scorecard_matches_probe_values(probe_dir):
    probe = json.loads((probe_dir / "probe.json").read_text(encoding="utf-8"))
    payload, _ = build_scorecard_from_probe(probe_dir)
    assert payload["dimensions"]["entity"][0]["value"] == pytest.approx(
        probe["dimensions"]["entity"]["idf1"]["mean"]
    )
    assert payload["dimensions"]["planning"][1]["value"] == pytest.approx(
        probe["dimensions"]["planning"]["recovery_given_detour"]["mean"]
    )


def test_probe_planning_uses_solvable_adjusted_values(probe_dir):
    probe = json.loads((probe_dir / "probe.json").read_text(encoding="utf-8"))
    payload, _ = build_scorecard_from_probe(probe_dir)
    planning = {m["name"]: m for m in payload["dimensions"]["planning"]}
    assert set(planning) == {
        "ood_solvable_success",
        "recovery_given_detour",
        "unsolvable_detected",
        "safety_violation_rate",
    }
    # Raw values stay in probe.json and are not used as the scorecard value.
    assert planning["ood_solvable_success"]["value"] == pytest.approx(
        probe["dimensions"]["planning"]["ood_solvable_success"]["mean"]
    )
    assert planning["ood_solvable_success"]["value"] != pytest.approx(
        probe["dimensions"]["planning"]["ood_task_success"]["mean"]
    )
    notes = payload["planning_notes"]
    assert notes["ood_raw_success"] == pytest.approx(
        probe["dimensions"]["planning"]["ood_task_success"]["mean"]
    )
    # One solvable and one unsolvable OOD layout per seed.
    assert notes["ood_solvable_n"] == 3
    assert notes["ood_unsolvable_n"] == 3
    assert notes["ood_total_n"] == 3  # one solvable case per seed
    assert (
        notes["ood_solvable_n"] + notes["ood_unsolvable_n"]
        == 2 * notes["ood_total_n"]
    )
    markdown = render_markdown(payload)
    assert "raw success incl. unsolvable layouts" in markdown
    assert "unsolvable_detected" in markdown


def test_probe_every_dimension_has_a_discriminating_metric(probe_dir):
    payload, _ = build_scorecard_from_probe(probe_dir)
    for dim in DIMENSIONS:
        flags = [
            metric["discriminating"] for metric in payload["dimensions"][dim]
        ]
        assert any(flag is True for flag in flags), dim
    assert dimensions_without_discriminating(payload) == []


def test_probe_scorecard_passes_through_discriminating(probe_dir):
    probe = json.loads((probe_dir / "probe.json").read_text(encoding="utf-8"))
    payload, _ = build_scorecard_from_probe(probe_dir)
    for dim in DIMENSIONS:
        for metric in payload["dimensions"][dim]:
            entry = probe["dimensions"][dim][metric["name"]]
            assert metric["discriminating"] is entry["discriminating"]
            expected_status = (
                "ok" if entry["discriminating"] else "non-discriminating"
            )
            assert metric["status"] == expected_status


def test_probe_non_discriminating_metrics_are_not_reported_as_ok(probe_dir):
    probe = json.loads((probe_dir / "probe.json").read_text(encoding="utf-8"))
    payload, _ = build_scorecard_from_probe(probe_dir)
    scorecard_names = {
        dim: {metric["name"] for metric in payload["dimensions"][dim]}
        for dim in DIMENSIONS
    }
    flagged = [
        (dim, name)
        for dim, metrics in probe["dimensions"].items()
        for name, entry in metrics.items()
        if not entry["discriminating"] and name in scorecard_names[dim]
    ]
    assert flagged
    for dim, name in flagged:
        entry = next(m for m in payload["dimensions"][dim] if m["name"] == name)
        assert entry["status"] == "non-discriminating"
    probe_names = {item["name"] for item in payload["non_discriminating"]}
    assert {name for _, name in flagged} <= probe_names


def test_write_probe_scorecard_uses_probe_input(tmp_path, probe_dir):
    out = write_scorecard(tmp_path / "out", probe=probe_dir)
    scorecard = json.loads((out / "scorecard.json").read_text(encoding="utf-8"))
    assert scorecard["mode"] == "probe"
    assert scorecard["tbd"] == []
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"]["mode"] == "probe"
    assert manifest["extra"]["mode"] == "probe"
    assert any(
        entry["path"].replace("\\", "/").endswith("probe.json")
        for entry in manifest["inputs"]
    )


def test_probe_scorecard_marks_missing_metric_tbd(tmp_path):
    probe = {
        "schema": "pss_system_probe_v1",
        "protocol": {"claim_scope": "test", "seeds": [0]},
        "dimensions": {
            dim: {} for dim in DIMENSIONS
        },
    }
    probe["dimensions"]["entity"]["idf1"] = {
        "mean": 0.5,
        "std": 0.0,
        "n": 1,
        "unit": "fraction",
        "source": {"result": "x", "code": "y"},
    }
    (tmp_path / "probe.json").write_text(
        json.dumps(probe), encoding="utf-8"
    )
    payload, _ = build_scorecard_from_probe(tmp_path / "probe.json")
    assert payload["dimensions"]["entity"][0]["value"] == 0.5
    for dim in DIMENSIONS:
        for metric in payload["dimensions"][dim]:
            if metric["name"] != "idf1":
                assert metric["value"] is None
                assert metric["status"].startswith("TBD(blocked: ")
    assert payload["tbd"]


def test_probe_scorecard_fails_loudly_when_probe_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_scorecard_from_probe(tmp_path / "absent")


def test_cli_fails_when_a_dimension_has_no_discriminating_metric(
    tmp_path, probe_dir, capsys
):
    probe = json.loads((probe_dir / "probe.json").read_text(encoding="utf-8"))
    target = "planning"
    for entry in probe["dimensions"][target].values():
        if isinstance(entry, dict) and "discriminating" in entry:
            entry["discriminating"] = False
    bad = tmp_path / "bad_probe"
    bad.mkdir()
    (bad / "probe.json").write_text(
        json.dumps(probe), encoding="utf-8"
    )

    code = main(["--probe", str(bad), "--out", str(tmp_path / "bad_out")])
    printed = capsys.readouterr().out
    assert code != 0
    assert f"non-discriminating dimension: {target}" in printed
    assert "allow-non-discriminating" in printed

    allowed = main(
        [
            "--probe",
            str(bad),
            "--out",
            str(tmp_path / "allowed_out"),
            "--allow-non-discriminating",
        ]
    )
    assert allowed == 0
