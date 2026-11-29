"""Bundle-backed vision adapter (P3-2 scaffold).

Reads a PSS bundle's ``obs_frames.parquet`` and exposes RGB-D frame references
as ``SensorFrame`` objects. Detection rows are exposed as a separate
``vision.detections`` frame stream.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from ..manifest import SensorManifest, load_manifest
from ..registry import SensorFrame, register_adapter

_MANIFEST_PATH = (
    Path(__file__).resolve().parents[3] / "contracts" / "sensor_manifests" / "pss_native_isaac.yaml"
)


class BundleVisionAdapter:
    name = "pss_native_isaac.vision"
    manifest: SensorManifest = load_manifest(_MANIFEST_PATH)

    def __init__(self, bundle: str | Path | None = None) -> None:
        self.bundle = None if bundle is None else Path(bundle)

    def read(self, bundle: str | Path | None = None) -> Iterable[SensorFrame]:
        root = Path(bundle) if bundle is not None else self.bundle
        if root is None:
            raise ValueError("bundle path is required")
        frames = pd.read_parquet(root / "obs_frames.parquet")
        for _, row in frames.iterrows():
            yield SensorFrame(
                step=int(row["step"]),
                t_s=float(row["t_s"]),
                modality="vision.rgb",
                payload={
                    "camera": row.get("camera"),
                    "image_ref": row.get("image_ref"),
                    "depth_ref": row.get("depth_ref"),
                    "camera_pose": row.get("camera_pose"),
                },
                provenance="sim",
            )
            if row.get("depth_ref") is not None:
                yield SensorFrame(
                    step=int(row["step"]),
                    t_s=float(row["t_s"]),
                    modality="vision.depth",
                    payload={"depth_ref": row.get("depth_ref")},
                    provenance="sim",
                )
        det_path = root / "obs_detections.parquet"
        if det_path.exists():
            det = pd.read_parquet(det_path)
            for step, group in det.groupby("step", sort=True):
                yield SensorFrame(
                    step=int(step),
                    t_s=float(group.iloc[0]["t_s"]),
                    modality="vision.detections",
                    payload=group.to_dict(orient="records"),
                    provenance="oracle",
                )


def register_bundle_vision_adapter() -> None:
    register_adapter(BundleVisionAdapter.name, BundleVisionAdapter, replace=True)
