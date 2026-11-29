from __future__ import annotations

import json

import pandas as pd

from pss.sensors.adapters.demo_platform import DemoPlatformVisionAdapter
from pss.sensors.conformance import run_conformance
from scripts.make_demo_platform_bundle import convert_bundle


def _pss_bundle(root):
    root.mkdir(parents=True, exist_ok=True)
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
            for step in range(5)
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
            for step in range(5)
            for j, (identity, pos) in enumerate(
                (("a", [0.0, 0.0, 0.0]), ("b", [1.0, 0.0, 0.0]))
            )
        ]
    ).to_parquet(root / "obs_detections.parquet", index=False)
    pd.DataFrame(
        [
            {"physics_step": step, "instance_id": identity, "pose_xyz": pos}
            for step in range(5)
            for identity, pos in (("a", [0.0, 0.0, 0.0]), ("b", [1.0, 0.0, 0.0]))
        ]
    ).to_parquet(root / "gt.parquet", index=False)
    (root / "manifest.json").write_text(
        json.dumps({"spec": {"id": "test", "hash": "sha256:test"}}),
        encoding="utf-8",
    )
    return root


def test_demo_platform_onboarding(tmp_path):
    pss_bundle = _pss_bundle(tmp_path / "pss")
    external = convert_bundle(pss_bundle, tmp_path / "external")
    result = run_conformance(external, DemoPlatformVisionAdapter)
    assert result.passed is True
    assert result.frames > 0
    assert result.metric == "id_retention"
    assert result.metric_diff is not None and result.metric_diff <= 0.01
    assert DemoPlatformVisionAdapter.manifest.source == "demo_platform"
