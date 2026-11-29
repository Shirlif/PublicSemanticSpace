from __future__ import annotations

import json

import pandas as pd
import pytest

from pss.sensors.adapters.contact import BundleContactAdapter
from pss.sensors.adapters.proprio import BundleProprioAdapter
from pss.sensors.adapters.vision import BundleVisionAdapter
from pss.sensors.calibration import CalibrationError, CalibrationRecord
from pss.sensors.conformance import run_conformance
from pss.sensors.manifest import SensorManifest
from pss.sensors.registry import clear_adapters, get_adapter, register_adapter


def _bundle(root):
    pd.DataFrame(
        [
            {
                "step": step,
                "t_s": step / 10.0,
                "camera": "overhead",
                "image_ref": f"images/{step:06d}.jpg",
                "depth_ref": f"images/{step:06d}_depth.png",
                "robot_q": [0.1, 0.2],
                "ee_pose": [0.0, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0],
                "camera_pose": [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            }
            for step in range(3)
        ]
    ).to_parquet(root / "obs_frames.parquet", index=False)
    pd.DataFrame(
        [
            {
                "step": step,
                "t_s": step / 10.0,
                "camera": "overhead",
                "det_id": f"{step}_{j}",
                "bbox_xyxy": [0.0, 0.0, 1.0, 1.0],
                "score": 0.9,
                "class_pred": "cube",
                "pose_xyz": pos,
                "pose_quat": [1.0, 0.0, 0.0, 0.0],
                "emb": [1.0, 0.0] if j == 0 else [0.0, 1.0],
                "emb_ref": identity,
            }
            for step in range(3)
            for j, (identity, pos) in enumerate(
                (("a", [0.0, 0.0, 0.0]), ("b", [1.0, 0.0, 0.0]))
            )
        ]
    ).to_parquet(root / "obs_detections.parquet", index=False)
    pd.DataFrame(
        [
            {
                "physics_step": step,
                "t_s": step / 10.0,
                "instance_id": identity,
                "pose_xyz": pos,
                "contact_points": [],
                "net_force_n": 0.0,
                "in_contact_with": [],
                "grasped_by": "",
            }
            for step in range(3)
            for identity, pos in (("a", [0.0, 0.0, 0.0]), ("b", [1.0, 0.0, 0.0]))
        ]
    ).to_parquet(root / "gt.parquet", index=False)
    (root / "manifest.json").write_text(
        json.dumps({"spec": {"id": "test", "hash": "sha256:test"}}),
        encoding="utf-8",
    )
    return root


def test_vision_conformance_passes(tmp_path):
    bundle = _bundle(tmp_path)
    result = run_conformance(bundle, BundleVisionAdapter)
    assert result.passed is True
    assert result.frames > 0
    assert result.metric == "id_retention"
    assert result.metric_diff is not None and result.metric_diff <= 0.01


def test_proprio_conformance_passes(tmp_path):
    bundle = _bundle(tmp_path)
    result = run_conformance(bundle, BundleProprioAdapter)
    assert result.passed is True
    assert result.frames > 0


def test_contact_conformance_passes(tmp_path):
    bundle = _bundle(tmp_path)
    result = run_conformance(bundle, BundleContactAdapter)
    assert result.passed is True
    assert result.frames == len(pd.read_parquet(bundle / "gt.parquet"))


def _real_manifest() -> SensorManifest:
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
                    "calibration_ref": "cal1",
                }
            ],
        }
    )


class _RealAdapter:
    name = "real_test"
    manifest = _real_manifest()

    def read(self, bundle):
        return []


def test_uncalibrated_real_adapter_is_rejected():
    clear_adapters()
    with pytest.raises(CalibrationError):
        register_adapter("real_test", _RealAdapter)


def test_calibrated_real_adapter_registers():
    clear_adapters()
    record = CalibrationRecord(ref="cal1", modality="force.wrench", ece=0.05)
    register_adapter("real_test", _RealAdapter, calibration_records=[record])
    assert get_adapter("real_test") is _RealAdapter
