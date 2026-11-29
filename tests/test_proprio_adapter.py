from __future__ import annotations

import json

import pandas as pd

from pss.sensors.adapters.proprio import BundleProprioAdapter


def _frames(root, *, with_robot_state: bool):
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
            for step in range(2)
        ]
    ).to_parquet(root / "obs_frames.parquet", index=False)
    if with_robot_state:
        pd.DataFrame(
            [
                {
                    "physics_step": step,
                    "t_s": step / 10.0,
                    "base_pose": [0.0] * 7,
                    "q": [0.1, 0.2],
                    "qd": [0.0, 0.0],
                    "tau": [0.3, 0.4],
                }
                for step in range(2)
            ]
        ).to_parquet(root / "robot_state.parquet", index=False)
    (root / "manifest.json").write_text(
        json.dumps({"spec": {"id": "test", "hash": "sha256:test"}}),
        encoding="utf-8",
    )
    return root


def test_proprio_reads_obs_frames_without_robot_state(tmp_path):
    bundle = _frames(tmp_path, with_robot_state=False)
    frames = list(BundleProprioAdapter(bundle).read())
    modalities = {f.modality for f in frames}
    assert "proprio.joint" in modalities
    assert "proprio.ee_pose" in modalities
    joint = next(f for f in frames if f.modality == "proprio.joint")
    assert joint.payload["q"] == [0.1, 0.2]


def test_proprio_prefers_robot_state(tmp_path):
    bundle = _frames(tmp_path, with_robot_state=True)
    frames = list(BundleProprioAdapter(bundle).read())
    joints = [f for f in frames if f.modality == "proprio.joint"]
    assert len(joints) == 2
    assert joints[0].payload["tau"] == [0.3, 0.4]


def test_native_manifest_marks_imu_unavailable():
    manifest = BundleProprioAdapter.manifest
    assert manifest.field("proprio.joint").available is True
    assert manifest.field("proprio.imu").available is False
