from __future__ import annotations

import json

import pandas as pd

from pss.sensors.adapters.vision import BundleVisionAdapter


def _tiny_bundle(root):
    pd.DataFrame(
        [
            {
                "step": step,
                "t_s": step / 10.0,
                "camera": "overhead",
                "image_ref": f"images/{step:06d}.jpg",
                "depth_ref": f"images/{step:06d}_depth.png",
                "robot_q": [],
                "ee_pose": [],
                "camera_pose": [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            }
            for step in range(2)
        ]
    ).to_parquet(root / "obs_frames.parquet", index=False)
    pd.DataFrame(
        [
            {
                "step": 0,
                "t_s": 0.0,
                "camera": "overhead",
                "det_id": "d0",
                "bbox_xyxy": [0, 0, 1, 1],
                "score": 0.9,
                "class_pred": "cube",
                "pose_xyz": [0.0, 0.0, 0.0],
                "pose_quat": [1.0, 0.0, 0.0, 0.0],
                "emb": [],
                "emb_ref": "a",
            }
        ]
    ).to_parquet(root / "obs_detections.parquet", index=False)
    (root / "manifest.json").write_text(
        json.dumps({"spec": {"id": "test", "hash": "sha256:test"}}),
        encoding="utf-8",
    )
    return root


def test_vision_adapter_reads_rgb_depth_and_detections(tmp_path):
    bundle = _tiny_bundle(tmp_path)
    frames = list(BundleVisionAdapter(bundle).read())
    modalities = [f.modality for f in frames]
    assert "vision.rgb" in modalities
    assert "vision.depth" in modalities
    assert "vision.detections" in modalities
    rgb = next(f for f in frames if f.modality == "vision.rgb")
    assert rgb.payload["image_ref"].endswith("000000.jpg")
    assert rgb.provenance == "sim"
