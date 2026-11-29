"""Mock external-platform adapter (P3 onboarding demo).

The platform stores vision data under different names:

``platform_frames.parquet``      frame_id, time_s, rgb_path, depth_path, ...
``platform_detections.parquet``  frame_id, time_s, object_ref, bbox, confidence,
                                  category, position, orientation, embedding

The adapter maps those into ``SensorFrame`` objects; PSS itself is unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from ..manifest import SensorManifest, load_manifest
from ..registry import SensorFrame, register_adapter

_MANIFEST_PATH = (
    Path(__file__).resolve().parents[3]
    / "contracts"
    / "sensor_manifests"
    / "demo_platform.yaml"
)


class DemoPlatformVisionAdapter:
    name = "demo_platform.vision"
    manifest: SensorManifest = load_manifest(_MANIFEST_PATH)

    def __init__(self, bundle: str | Path | None = None) -> None:
        self.bundle = None if bundle is None else Path(bundle)

    def read(self, bundle: str | Path | None = None) -> Iterable[SensorFrame]:
        root = Path(bundle) if bundle is not None else self.bundle
        if root is None:
            raise ValueError("bundle path is required")

        frames_path = root / "platform_frames.parquet"
        if frames_path.exists():
            frames = pd.read_parquet(frames_path)
            for _, row in frames.iterrows():
                step = int(row["frame_id"])
                t_s = float(row["time_s"])
                yield SensorFrame(
                    step=step,
                    t_s=t_s,
                    modality="vision.rgb",
                    payload={"image_ref": row.get("rgb_path"), "depth_ref": row.get("depth_path")},
                    provenance="sim",
                )
                if row.get("depth_path") is not None:
                    yield SensorFrame(
                        step=step,
                        t_s=t_s,
                        modality="vision.depth",
                        payload={"depth_ref": row.get("depth_path")},
                        provenance="sim",
                    )

        det_path = root / "platform_detections.parquet"
        if det_path.exists():
            det = pd.read_parquet(det_path)
            for step, group in det.groupby("frame_id", sort=True):
                payload = [
                    {
                        "emb_ref": row.get("object_ref"),
                        "pose_xyz": row.get("position"),
                        "pose_quat": row.get("orientation"),
                        "score": row.get("confidence"),
                        "class_pred": row.get("category"),
                        "emb": row.get("embedding"),
                    }
                    for _, row in group.iterrows()
                ]
                yield SensorFrame(
                    step=int(step),
                    t_s=float(group.iloc[0]["time_s"]),
                    modality="vision.detections",
                    payload=payload,
                    provenance="sim",
                )


def register_demo_platform_adapter() -> None:
    register_adapter(DemoPlatformVisionAdapter.name, DemoPlatformVisionAdapter, replace=True)
