"""Bundle-backed audio adapter interface (P3-6)."""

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


class BundleAudioAdapter:
    name = "generic_multimodal.audio"
    manifest: SensorManifest = load_manifest(_MANIFEST_PATH)

    def __init__(self, bundle: str | Path | None = None) -> None:
        self.bundle = None if bundle is None else Path(bundle)

    def read(self, bundle: str | Path | None = None) -> Iterable[SensorFrame]:
        root = Path(bundle) if bundle is not None else self.bundle
        if root is None:
            raise ValueError("bundle path is required")
        path = root / "audio_meta.parquet"
        if not path.exists():
            return
        frame = pd.read_parquet(path)
        for _, row in frame.iterrows():
            yield SensorFrame(
                step=int(row.get("step", 0)),
                t_s=float(row.get("t_s", 0.0)),
                modality="audio",
                payload={
                    "path": row.get("path"),
                    "waveform": row.get("waveform"),
                    "sample_rate": row.get("sample_rate"),
                },
                provenance="sim",
            )


def register_bundle_audio_adapter() -> None:
    register_adapter(BundleAudioAdapter.name, BundleAudioAdapter, replace=True)
