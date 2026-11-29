from __future__ import annotations

from pathlib import Path

import pytest

from pss.sensors.manifest import (
    SensorManifest,
    SensorManifestError,
    load_manifest,
    load_manifests,
)

ROOT = Path(__file__).resolve().parents[1] / "contracts" / "sensor_manifests"


def test_catalogs_load_and_validate():
    manifests = load_manifests(ROOT)
    assert {m.source for m in manifests} == {
        "pss_native_isaac",
        "genie_sim_g2",
        "real_robot_template",
        "generic_multimodal",
        "demo_platform",
    }
    for manifest in manifests:
        manifest.validate()
        assert manifest.modalities()


def test_pss_native_manifest_availability():
    manifest = load_manifest(ROOT / "pss_native_isaac.yaml")
    assert manifest.field("vision.rgb").available is True
    assert manifest.field("contact").available is True
    assert manifest.field("tactile").available is False
    assert manifest.field("lidar.pointcloud").available is False


def test_genie_g2_manifest_availability():
    manifest = load_manifest(ROOT / "genie_sim_g2.yaml")
    assert manifest.field("vision.rgb").available is True
    assert manifest.field("contact").available is True
    assert manifest.field("proprio.imu").available is False
    assert manifest.field("tactile").available is False
    assert manifest.field("audio").available is False


def test_real_robot_template_is_all_unavailable():
    manifest = load_manifest(ROOT / "real_robot_template.yaml")
    assert all(not field.available for field in manifest.fields)


def test_invalid_fidelity_rejected():
    with pytest.raises(SensorManifestError):
        SensorManifest.from_dict(
            {
                "source": "x",
                "platform": "y",
                "robot": "z",
                "version": "1",
                "fields": [
                    {
                        "modality": "vision.rgb",
                        "native_key": "image",
                        "fidelity": "perfect",
                        "provenance": "sim",
                    }
                ],
            }
        )


def test_duplicate_modality_and_key_rejected():
    field = {"modality": "vision.rgb", "native_key": "image"}
    with pytest.raises(SensorManifestError):
        SensorManifest.from_dict(
            {
                "source": "x",
                "platform": "y",
                "robot": "z",
                "version": "1",
                "fields": [field, dict(field)],
            }
        )


def test_round_trip():
    manifest = load_manifest(ROOT / "genie_sim_g2.yaml")
    again = SensorManifest.from_dict(manifest.to_dict())
    assert again.to_dict() == manifest.to_dict()
