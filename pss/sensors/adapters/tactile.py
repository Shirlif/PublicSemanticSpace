"""Bundle-backed tactile adapter interface (P3-6)."""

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


class BundleTactileAdapter:
    name = "generic_multimodal.tactile"
    manifest: SensorManifest = load_manifest(_MANIFEST_PATH)

    def __init__(self, bundle: str | Path | None = None) -> None:
        self.bundle = None if bundle is None else Path(bundle)

    def read(self, bundle: str | Path | None = None) -> Iterable[SensorFrame]:
        root = Path(bundle) if bundle is not None else self.bundle
        if root is None:
            raise ValueError("bundle path is required")
        path = root / "tactile.parquet"
        if not path.exists():
            return
        frame = pd.read_parquet(path)
        for _, row in frame.iterrows():
            payload = {
                "pressure": row.get("pressure"),
                "image_ref": row.get("image_ref"),
                "sensor": row.get("sensor"),
            }
            yield SensorFrame(
                step=int(row.get("step", 0)),
                t_s=float(row.get("t_s", 0.0)),
                modality="tactile",
                payload=payload,
                provenance="sim",
            )


def register_bundle_tactile_adapter() -> None:
    register_adapter(BundleTactileAdapter.name, BundleTactileAdapter, replace=True)
