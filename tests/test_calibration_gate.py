from __future__ import annotations

from pathlib import Path

import pytest

from pss.sensors.calibration import (
    CalibrationError,
    CalibrationGate,
    CalibrationRecord,
    check_manifest,
)
from pss.sensors.manifest import SensorManifest, load_manifest

ROOT = Path(__file__).resolve().parents[1] / "contracts" / "sensor_manifests"


def _real_manifest(calibration_ref: str | None):
    return SensorManifest.from_dict(
        {
            "source": "real_test",
            "platform": "test",
            "robot": "test",
            "version": "1",
            "fields": [
                {
                    "modality": "force.wrench",
                    "native_key": "wrench",
                    "provenance": "real",
                    "fidelity": "real-anchor",
                    "available": True,
                    "calibration_ref": calibration_ref,
                }
            ],
        }
    )


def test_sim_manifest_passes_without_calibration():
    manifest = load_manifest(ROOT / "pss_native_isaac.yaml")
    report = check_manifest(manifest)
    assert report.rejected_modalities() == ()
    gate = CalibrationGate(report)
    assert gate.allow("vision.rgb") is True
    assert gate.allow("tactile") is False


def test_real_field_without_ref_is_rejected():
    report = check_manifest(_real_manifest(None))
    assert report.rejected_modalities() == ("force.wrench",)
    with pytest.raises(CalibrationError):
        CalibrationGate(report).assert_allowed("force.wrench")


def test_real_field_with_missing_record_is_rejected():
    report = check_manifest(_real_manifest("cal1"))
    assert report.rejected_modalities() == ("force.wrench",)


def test_real_field_with_valid_record_is_allowed():
    record = CalibrationRecord(ref="cal1", modality="force.wrench", ece=0.05)
    report = check_manifest(_real_manifest("cal1"), [record])
    assert report.rejected_modalities() == ()
    assert CalibrationGate(report).allow("force.wrench") is True


def test_high_ece_is_rejected():
    record = CalibrationRecord(ref="cal1", modality="force.wrench", ece=0.25)
    report = check_manifest(_real_manifest("cal1"), [record], max_ece=0.10)
    assert report.rejected_modalities() == ("force.wrench",)
