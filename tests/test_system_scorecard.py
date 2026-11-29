from __future__ import annotations

import json

import pss
from pss.eval.system_scorecard import (
    DIMENSIONS,
    ENTRY_KEYS,
    REPO_ROOT,
    build_scorecard,
    main,
    render_markdown,
    write_scorecard,
)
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
