from __future__ import annotations

import json

from pss.eval.scripts import check_claims as cc


def write_registry(tmp_path, claims):
    path = tmp_path / "claims.json"
    path.write_text(json.dumps({"schema": 1, "claims": claims}), encoding="utf-8")
    return path


def test_registry_has_at_least_twelve_unique_active_claims():
    data = cc.load_registry(cc.DEFAULT_REGISTRY)
    claims = data["claims"]

    assert data["schema"] == 1
    assert len(claims) >= 12

    ids = [claim["id"] for claim in claims]
    assert len(ids) == len(set(ids)), "claim ids must be unique"

    for claim in claims:
        assert claim["status"] in {"active", "retired", "draft"}
        assert claim["extract"].startswith(("regex:", "json:"))
        assert claim["source"]
        assert claim["value"]


def test_registry_covers_the_required_high_risk_areas():
    claims = cc.load_registry(cc.DEFAULT_REGISTRY)["claims"]
    sources = {claim["source"] for claim in claims}
    statements = " ".join(claim["statement"] for claim in claims).lower()

    required_sources = {
        "reports/claim_gaps/entity_audit/REPORT.md",
        "reports/claim_gaps/tactile_binding/REPORT.md",
        "reports/claim_gaps/openset/p2_openset.md",
        "eval/results/pss_vs_transformer/p15_relational.md",
        "eval/results/pss_vs_transformer_v2/p13_planning.md",
        "reports/claim_gaps/l2_memory_all/REPORT.md",
        "reports/claim_gaps/detect_noise/REPORT.md",
        "reports/claim_gaps/nonpss/metrics.json",
        "reports/claim_gaps/tms/REPORT.md",
        "docs/phases/PHASE13_ACTIVE_WRITE_POLICY_REPORT.md",
        "docs/experiments/PSS_VS_TRANSFORMER_EXPERIMENT.md",
        "reports/claim_gaps/retrain_all/REPORT.md",
    }
    assert required_sources <= sources

    for topic in ("tactile", "open-set", "planning", "contract", "retrain"):
        assert topic in statements


def test_every_active_claim_still_matches_its_evidence():
    results = cc.check_registry(cc.DEFAULT_REGISTRY)
    summary = cc.summarise(results)

    failures = [
        f"{result.id}: {result.status} ({result.detail or result.source})"
        for result in results
        if result.status in (cc.MISSING, cc.ERROR)
    ]
    assert not failures, "claims drifted from their evidence:\n" + "\n".join(failures)
    assert summary["passed"] >= 12


def test_cli_json_output_passes_and_exits_zero(capsys):
    assert cc.main(["--json"]) == 0
    payload = json.loads(capsys.readouterr().out)

    assert payload["schema"] == 1
    assert payload["ok"] is True
    assert payload["summary"]["missing"] == 0
    assert payload["summary"]["errors"] == 0
    assert payload["summary"]["passed"] >= 12


def test_regex_capture_group_extracts_value(tmp_path):
    evidence = tmp_path / "evidence.md"
    evidence.write_text("| graph_tactile | 0.989 | 0.02 |\n", encoding="utf-8")
    registry = write_registry(
        tmp_path,
        [
            {
                "id": "R1",
                "statement": "retention",
                "value": "0.989",
                "source": str(evidence),
                "extract": "regex:\\| graph_tactile \\| (0\\.989)",
                "status": "active",
            }
        ],
    )

    results = cc.check_registry(registry)
    assert results[0].status == cc.PASS
    assert results[0].extracted == "0.989"


def test_json_path_extraction_and_numeric_tolerance(tmp_path):
    evidence = tmp_path / "metrics.json"
    evidence.write_text(
        json.dumps({"summary": {"flat": {"INT": {"mean": 0.6666666666666666}}}}),
        encoding="utf-8",
    )
    registry = write_registry(
        tmp_path,
        [
            {
                "id": "J1",
                "statement": "rounded claim",
                "value": "0.667",
                "source": str(evidence),
                "extract": "json:summary.flat.INT.mean",
                "status": "active",
            }
        ],
    )

    results = cc.check_registry(registry)
    assert results[0].status == cc.PASS
    assert results[0].extracted.startswith("0.666")


def test_present_but_wrong_value_is_missing_and_exits_nonzero(tmp_path, capsys):
    evidence = tmp_path / "evidence.md"
    evidence.write_text("retention 0.989\n", encoding="utf-8")
    registry = write_registry(
        tmp_path,
        [
            {
                "id": "M1",
                "statement": "stale value",
                "value": "0.999",
                "source": str(evidence),
                "extract": "regex:retention (0\\.989)",
                "status": "active",
            }
        ],
    )

    results = cc.check_registry(registry)
    assert results[0].status == cc.MISSING
    assert "0.989" in results[0].detail

    assert cc.main(["--registry", str(registry), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["summary"]["missing"] == 1


def test_missing_source_is_reported_as_error(tmp_path, capsys):
    registry = write_registry(
        tmp_path,
        [
            {
                "id": "E1",
                "statement": "missing evidence",
                "value": "1.000",
                "source": str(tmp_path / "does-not-exist.md"),
                "extract": "regex:1\\.000",
                "status": "active",
            }
        ],
    )

    results = cc.check_registry(registry)
    assert results[0].status == cc.ERROR
    assert "not found" in results[0].detail

    assert cc.main(["--registry", str(registry), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"]["errors"] == 1


def test_non_active_claim_is_skipped(tmp_path):
    registry = write_registry(
        tmp_path,
        [
            {
                "id": "S1",
                "statement": "retired",
                "value": "0.000",
                "source": str(tmp_path / "missing.md"),
                "extract": "regex:0\\.000",
                "status": "retired",
            }
        ],
    )

    results = cc.check_registry(registry)
    assert results[0].status == cc.SKIP
    assert cc.main(["--registry", str(registry), "--json"]) == 0


def test_unknown_extract_prefix_is_an_error(tmp_path):
    evidence = tmp_path / "evidence.md"
    evidence.write_text("0.989\n", encoding="utf-8")
    claim = {
        "id": "U1",
        "statement": "bad extract",
        "value": "0.989",
        "source": str(evidence),
        "extract": "beancount:0.989",
        "status": "active",
    }
    registry = write_registry(tmp_path, [claim])

    results = cc.check_registry(registry)
    assert results[0].status == cc.ERROR
