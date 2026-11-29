from __future__ import annotations

from pathlib import Path

import pytest

from pss.sensors.manifest import SensorManifest
from pss.sensors.registry import (
    SensorFrame,
    clear_adapters,
    get_adapter,
    list_adapters,
    register_adapter,
)

ROOT = Path(__file__).resolve().parents[1] / "contracts" / "sensor_manifests"


def _manifest() -> SensorManifest:
    from pss.sensors.manifest import load_manifest

    return load_manifest(ROOT / "pss_native_isaac.yaml")


class DummyAdapter:
    name = "dummy"
    manifest = _manifest()

    def read(self, bundle):
        return [SensorFrame(step=0, t_s=0.0, modality="vision.rgb", payload={"image_ref": "x"})]


def test_register_get_list():
    clear_adapters()
    register_adapter("dummy", DummyAdapter)
    assert get_adapter("dummy") is DummyAdapter
    assert list_adapters() == ["dummy"]


def test_duplicate_registration_rejected():
    clear_adapters()
    register_adapter("dummy", DummyAdapter)
    with pytest.raises(ValueError):
        register_adapter("dummy", DummyAdapter)
    register_adapter("dummy", DummyAdapter, replace=True)


def test_unknown_adapter_rejected():
    clear_adapters()
    with pytest.raises(KeyError):
        get_adapter("missing")


def test_adapter_reads_frames():
    adapter = DummyAdapter()
    frames = list(adapter.read("bundle"))
    assert frames[0].modality == "vision.rgb"
    assert frames[0].step == 0
