"""Tests for the P1 evidence tools (channel provenance, headroom, metadata)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    path = REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"p1_{name}", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


independence = _load_script("check_channel_independence")
headroom = _load_script("report_headroom")
metadata = _load_script("check_report_metadata")


def _write_provenance(tmp_path: Path, statuses: dict[str, bool]) -> Path:
    channels = {}
    for channel, capability in statuses.items():
        channels[channel] = {"kind": "gt" if capability else "independent_sensor"}
    provenance = {
        "contact": {
            "gt_source": "MuJoCo contact force >= 1 N",
            "gt_quantity_terms": ["contact force"],
            "used_for_capability_conclusion": True,
            "channels": channels,
        }
    }
    path = tmp_path / "provenance.json"
    path.write_text(json.dumps(provenance), encoding="utf-8")
    return path


def _write_results(tmp_path: Path, best_single: float) -> Path:
    results = {
        "r1": {"tasks": {"contact": {"best_single_f1": best_single}}},
        "r3": {"tasks": {"contact": {"arms": {"task_gate": {"f1": best_single}}}}},
        "r4b": {"tasks": {"contact": {"default": {"in_task": best_single}}}},
    }
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(results), encoding="utf-8")
    return path


def test_gt_channel_reports_not_independent_and_exits_one(tmp_path, capsys):
    provenance = _write_provenance(tmp_path, {"force": True})
    results = _write_results(tmp_path, 0.76)

    code = independence.main(
        ["--provenance", str(provenance), "--results", str(results)]
    )
    out = capsys.readouterr().out

    assert code == 1
    assert "NOT_INDEPENDENT" in out
    assert "force" in out
    assert "FAIL" in out


def test_all_independent_with_headroom_is_capability_candidate(tmp_path, capsys):
    provenance = _write_provenance(tmp_path, {"force": False, "tactile": False})
    results = _write_results(tmp_path, 0.76)

    code = independence.main(
        ["--provenance", str(provenance), "--results", str(results)]
    )
    out = capsys.readouterr().out

    assert code == 0
    assert "NOT_INDEPENDENT" not in out
    assert "CAPABILITY-CANDIDATE" in out
    assert "0.2400" in out


def test_saturated_task_is_mechanism_only(tmp_path, capsys):
    provenance = _write_provenance(tmp_path, {"force": False})
    results = _write_results(tmp_path, 1.0)

    code = independence.main(
        ["--provenance", str(provenance), "--results", str(results)]
    )
    out = capsys.readouterr().out

    assert code == 0
    assert "SATURATED" in out
    assert "mechanism-only" in out


def test_derived_from_gt_quantity_is_not_independent(tmp_path, capsys):
    provenance = {
        "contact": {
            "gt_source": "MuJoCo contact force >= 1 N",
            "gt_quantity_terms": ["contact force"],
            "used_for_capability_conclusion": False,
            "channels": {
                "audio": {
                    "kind": "derived",
                    "derived_from": "contact force through an impact proxy",
                }
            },
        }
    }
    path = tmp_path / "provenance.json"
    path.write_text(json.dumps(provenance), encoding="utf-8")
    results = _write_results(tmp_path, 0.76)

    code = independence.main(["--provenance", str(path), "--results", str(results)])
    out = capsys.readouterr().out

    assert code == 0  # not designated for a capability conclusion
    assert "NOT_INDEPENDENT" in out
    assert "contact force" in out
    assert "mechanism-only" in out


def test_report_headroom_writes_markdown_and_does_not_touch_results(tmp_path):
    results = {
        "r1": {
            "tasks": {
                "contact": {
                    "best_single_f1": 0.76,
                    "fixed_fusion": {"test": {"f1": 0.78}},
                    "fixed_fusion_logistic": {"test": {"f1": 0.79}},
                },
                "material": {
                    "best_single_f1": 1.0,
                    "fixed_fusion": {"test": {"f1": 1.0}},
                    "fixed_fusion_logistic": {"test": {"f1": 1.0}},
                },
            }
        },
        "r3": {
            "tasks": {
                "contact": {"arms": {"task_gate": {"f1": 0.77}}},
                "material": {"arms": {"task_gate": {"f1": 1.0}}},
            }
        },
        "r4b": {
            "tasks": {
                "contact": {"default": {"in_task": 0.7625}},
                "material": {"default": {"in_task": 1.0}},
            }
        },
    }
    results_path = tmp_path / "summary.json"
    results_path.write_text(json.dumps(results), encoding="utf-8")
    before = results_path.read_bytes()
    out_path = tmp_path / "headroom.md"

    code = headroom.main(["--results", str(results_path), "--out", str(out_path)])
    text = out_path.read_text(encoding="utf-8")

    assert code == 0
    assert results_path.read_bytes() == before, "headroom must not modify results"
    assert "| task |" in text
    assert "0.2400" in text
    assert "capability-evidence" in text
    assert "mechanism-only" in text
    assert "material" in text


def test_metadata_flags_missing_seeds_in_temp_reports(tmp_path, capsys):
    (tmp_path / "complete.md").write_text(
        "seeds: 0-4; n=120; 95% CI by paired bootstrap.\n", encoding="utf-8"
    )
    (tmp_path / "no_seeds.md").write_text(
        "n=240; 95% CI by bootstrap.\n", encoding="utf-8"
    )

    code = metadata.main(["--glob", str(tmp_path / "*.md")])
    out = capsys.readouterr().out

    assert code == 0
    assert "no_seeds.md" in out
    assert "MISSING" in out
    assert "missing seeds=1" in out

    strict_code = metadata.main(["--glob", str(tmp_path / "*.md"), "--strict"])
    assert strict_code == 1


def test_metadata_strict_passes_when_all_fields_present(tmp_path):
    (tmp_path / "report.md").write_text(
        "seeds: 0,1,2; n=50; paired bootstrap CI.\n", encoding="utf-8"
    )
    assert metadata.main(["--glob", str(tmp_path / "*.md"), "--strict"]) == 0


def test_repository_provenance_covers_all_four_tasks():
    data = independence.load_provenance(independence.DEFAULT_PROVENANCE)
    assert set(data) == {"contact", "distance", "material", "occlusion"}
    for task, spec in data.items():
        assert spec["gt_source"]
        assert spec["channels"]
        for channel, decl in spec["channels"].items():
            assert decl["kind"] in independence.KINDS, (task, channel)
