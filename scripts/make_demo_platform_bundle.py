"""Convert a PSS bundle into the mock external platform layout (P3 onboarding).

The output keeps PSS reference files (obs_frames/obs_detections/gt/manifest)
for the native baseline, and adds ``platform_*.parquet`` with renamed columns.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd


def convert_bundle(source: str | Path, out: str | Path, *, force: bool = False) -> Path:
    src = Path(source)
    dst = Path(out)
    if dst.exists() and force:
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    frames = pd.read_parquet(src / "obs_frames.parquet")
    frames.rename(
        columns={
            "step": "frame_id",
            "t_s": "time_s",
            "image_ref": "rgb_path",
            "depth_ref": "depth_path",
            "camera_pose": "cam_pose",
            "robot_q": "joint_q",
            "ee_pose": "ee_pose",
        }
    ).to_parquet(dst / "platform_frames.parquet", index=False)

    det = pd.read_parquet(src / "obs_detections.parquet")
    det.rename(
        columns={
            "step": "frame_id",
            "t_s": "time_s",
            "emb_ref": "object_ref",
            "bbox_xyxy": "bbox",
            "score": "confidence",
            "class_pred": "category",
            "pose_xyz": "position",
            "pose_quat": "orientation",
            "emb": "embedding",
        }
    ).to_parquet(dst / "platform_detections.parquet", index=False)

    for name in ("obs_frames.parquet", "obs_detections.parquet", "gt.parquet", "manifest.json"):
        if (src / name).exists():
            shutil.copy2(src / name, dst / name)
    return dst


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out = convert_bundle(args.source, args.out, force=args.force)
    print(f"converted: {out}")


if __name__ == "__main__":
    main()
