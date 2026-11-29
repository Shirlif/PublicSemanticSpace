"""Bundle-backed LiDAR adapter interface (P3-5)."""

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
    / "generic_multimodal.yaml"
)


class BundleLidarAdapter:
    name = "generic_multimodal.lidar"
    manifest: SensorManifest = load_manifest(_MANIFEST_PATH)

    def __init__(self, bundle: str | Path | None = None) -> None:
        self.bundle = None if bundle is None else Path(bundle)

    def read(self, bundle: str | Path | None = None) -> Iterable[SensorFrame]:
        root = Path(bundle) if bundle is not None else self.bundle
        if root is None:
            raise ValueError("bundle path is required")
        path = root / "lidar.parquet"
        if not path.exists():
            return
        frame = pd.read_parquet(path)
        for _, row in frame.iterrows():
            if "points" in frame.columns:
                points = row["points"]
            else:
                points = [
                    [float(row.get("x", 0.0)), float(row.get("y", 0.0)), float(row.get("z", 0.0))]
                ]
            yield SensorFrame(
                step=int(row.get("step", 0)),
                t_s=float(row.get("t_s", 0.0)),
                modality="lidar.pointcloud",
                payload={"points": points},
                provenance="sim",
            )


def register_bundle_lidar_adapter() -> None:
    register_adapter(BundleLidarAdapter.name, BundleLidarAdapter, replace=True)
