from __future__ import annotations

from pathlib import Path

import pytest

from scripts import evidence_status as es

EXPECTED_FAMILIES = {
    "routing:contact",
    "routing:distance",
    "routing:material",
    "routing:occlusion",
    "contact-event",
    "boundary",
    "scene",
    "U6",
    "calibration-transfer",
    "reid",
}


def test_default_table_has_zero_capability_and_all_families():
    rows = es.build_rows()

    assert len(rows) == 10
    assert {row["name"] for row in rows} == EXPECTED_FAMILIES
    assert all(row["capability"] is False for row in rows)
    assert all(row["conclusion"] == "mechanism-only" for row in rows)


def test_contact_has_headroom_but_no_independent_channel():
    rows = {row["name"]: row for row in es.build_rows()}
    contact = rows["routing:contact"]

    assert contact["headroom"] == pytest.approx(0.2400)
    assert contact["independent"] is False
    assert contact["capability"] is False


def test_occlusion_is_independent_but_saturated():
    rows = {row["name"]: row for row in es.build_rows()}
    occlusion = rows["routing:occlusion"]

    assert occlusion["independent"] is True
    assert occlusion["headroom"] == pytest.approx(0.0000)
    assert occlusion["capability"] is False


def test_metadata_reads_seeds_and_paired_ci_from_reports():
    metadata = {family["name"]: es.family_metadata(family) for family in es.FAMILIES}

    assert metadata["calibration-transfer"]["seeds"] >= 3
    assert metadata["calibration-transfer"]["paired_or_ci"] is True
    assert metadata["contact-event"]["seeds"] == 3
    assert metadata["U6"]["seeds"] == 3
    # U6 explicitly says it is not a confidence interval.
    assert metadata["U6"]["paired_or_ci"] is False


def test_render_puts_the_zero_capability_conclusion_above_the_table():
    rows = es.build_rows()
    metadata = {family["name"]: es.family_metadata(family) for family in es.FAMILIES}
    markdown = es.render_markdown(rows, metadata, Path("reports/evidence_status.md"))

    conclusion_index = markdown.index("capability = 0")
    table_index = markdown.index("| 实验族 | capability? |")
    assert conclusion_index < table_index
    for name in EXPECTED_FAMILIES:
        assert name in markdown


def test_capability_failures_detects_non_independent_channel():
    failures = es.capability_failures(
        [
            {
                "name": "fake",
                "capability": True,
                "independent": False,
                "headroom": 0.20,
                "best_single": 0.80,
            }
        ]
    )
    assert any("NOT_INDEPENDENT" in failure for failure in failures)


def test_capability_failures_detects_low_headroom():
    failures = es.capability_failures(
        [
            {
                "name": "fake",
                "capability": True,
                "independent": True,
                "headroom": 0.01,
                "best_single": 0.99,
            }
        ]
    )
    assert any("headroom" in failure for failure in failures)


def test_capability_failures_accepts_a_fully_qualified_row():
    assert (
        es.capability_failures(
            [
                {
                    "name": "fake",
                    "capability": True,
                    "independent": True,
                    "headroom": 0.20,
                    "best_single": 0.80,
                }
            ]
        )
        == []
    )


def test_check_mode_passes_on_freshly_generated_report(tmp_path):
    out = tmp_path / "evidence_status.md"

    assert es.main(["--out", str(out)]) == 0
    assert es.main(["--out", str(out), "--check"]) == 0


def test_check_mode_fails_on_missing_report(tmp_path):
    out = tmp_path / "missing.md"

    assert es.main(["--out", str(out), "--check"]) == 1


def test_check_mode_fails_on_stale_report(tmp_path):
    out = tmp_path / "evidence_status.md"
    out.write_text("stale\n", encoding="utf-8")

    assert es.main(["--out", str(out), "--check"]) == 1
