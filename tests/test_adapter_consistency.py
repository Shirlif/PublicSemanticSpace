from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from pss.detect.replay import replay_bundle
from pss.metrics.entity import compute_entity_metrics
from pss.sensors.consistency import replay_with_adapters

REAL_BUNDLE = Path("bundles/dev/s1_occlusion_20/18c18c5e/seed0")


def _tiny_bundle(root):
    frames = []
    detections = []
    for step in range(5):
        frames.append(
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
        )
        for j, (identity, pos) in enumerate(
            (("a", [0.0, 0.0, 0.0]), ("b", [1.0, 0.0, 0.0]))
        ):
            detections.append(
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
            )
    pd.DataFrame(frames).to_parquet(root / "obs_frames.parquet", index=False)
    pd.DataFrame(detections).to_parquet(root / "obs_detections.parquet", index=False)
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


def _retention(trace, gt):
    tr = trace.rename(columns={"step": "frame"})[["frame", "gt_id", "pred_id"]]
    g = gt.rename(columns={"physics_step": "frame"})[["frame", "instance_id"]]
    return compute_entity_metrics(g, tr)["id_retention"]


def test_adapter_matches_native_on_tiny_bundle(tmp_path):
    bundle = _tiny_bundle(tmp_path)
    native_trace, _ = replay_bundle(bundle, write=False, variant="full")
    adapter_trace = replay_with_adapters(bundle, variant="full")
    native = _retention(native_trace, pd.read_parquet(bundle / "gt.parquet"))
    adapter = _retention(adapter_trace, pd.read_parquet(bundle / "gt.parquet"))
    assert abs(native - adapter) <= 0.01


@pytest.mark.skipif(not REAL_BUNDLE.exists(), reason="real bundle not present")
def test_adapter_matches_native_on_real_bundle():
    native_trace, _ = replay_bundle(REAL_BUNDLE, write=False, variant="full")
    adapter_trace = replay_with_adapters(REAL_BUNDLE, variant="full")
    gt = pd.read_parquet(REAL_BUNDLE / "gt.parquet")
    native = _retention(native_trace, gt)
    adapter = _retention(adapter_trace, gt)
    assert abs(native - adapter) <= 0.01
