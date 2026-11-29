"""Conformance kit for sensor adapters (P3-8).

A new platform is admissible when it has:

1. a descriptive ``SensorManifest`` that passes the calibration gate;
2. an adapter that reads the bundle into ``SensorFrame`` objects;
3. for the vision/entity path, the same ``id_retention`` as the native replay
   within ``max_diff``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from pss.detect.replay import replay_bundle
from pss.metrics.entity import compute_entity_metrics

from .calibration import check_manifest
from .consistency import replay_with_adapters
from .manifest import SensorManifest


def _retention(trace: pd.DataFrame, gt: pd.DataFrame) -> float:
    tr = trace.rename(columns={"step": "frame"})[["frame", "gt_id", "pred_id"]]
    g = gt.rename(columns={"physics_step": "frame"})[["frame", "instance_id"]]
    return float(compute_entity_metrics(g, tr)["id_retention"])


@dataclass(frozen=True)
class ConformanceResult:
    adapter: str
    bundle: str
    frames: int
    modalities: tuple[str, ...]
    available_seen: tuple[str, ...]
    unavailable_emitted: tuple[str, ...]
    missing_available: tuple[str, ...]
    manifest_rejected: tuple[str, ...]
    metric: str | None
    native: float | None
    adapter_value: float | None
    metric_diff: float | None
    passed: bool
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter": self.adapter,
            "bundle": self.bundle,
            "frames": self.frames,
            "modalities": list(self.modalities),
            "available_seen": list(self.available_seen),
            "unavailable_emitted": list(self.unavailable_emitted),
            "missing_available": list(self.missing_available),
            "manifest_rejected": list(self.manifest_rejected),
            "metric": self.metric,
            "native": self.native,
            "adapter_value": self.adapter_value,
            "metric_diff": self.metric_diff,
            "passed": self.passed,
            "notes": list(self.notes),
        }


def run_conformance(
    bundle: str | Path,
    adapter_cls: type,
    *,
    variant: str = "full",
    max_diff: float = 0.01,
) -> ConformanceResult:
    root = Path(bundle)
    manifest: SensorManifest = adapter_cls.manifest
    report = check_manifest(manifest)
    frames = list(adapter_cls(root).read(root))
    modalities = tuple(sorted({f.modality for f in frames}))
    unavailable = tuple(
        m for m in modalities
        if manifest.field(m) is None or not manifest.field(m).available
    )
    available_seen = tuple(
        m for m in modalities
        if manifest.field(m) is not None and manifest.field(m).available
    )
    missing_available = tuple(
        m for m in manifest.available_modalities() if m not in modalities
    )
    notes: list[str] = []
    metric = None
    native = None
    adapter_value = None
    diff = None
    vision_path = "vision.detections" in modalities or "vision" in adapter_cls.name
    if vision_path and frames:
        native_trace, _ = replay_bundle(root, write=False, variant=variant)
        adapter_trace = replay_with_adapters(root, variant=variant, adapter_cls=adapter_cls)
        gt = pd.read_parquet(root / "gt.parquet")
        native = _retention(native_trace, gt)
        adapter_value = _retention(adapter_trace, gt)
        diff = abs(native - adapter_value)
        metric = "id_retention"
        notes.append(f"vision path: native={native:.3f}, adapter={adapter_value:.3f}")
    if missing_available:
        notes.append(f"available modalities not emitted by this adapter: {missing_available}")
    if unavailable:
        notes.append(f"adapter emitted unavailable modalities: {unavailable}")
    passed = (
        not report.rejected_modalities()
        and bool(frames)
        and not unavailable
        and (diff is None or diff <= max_diff)
    )
    return ConformanceResult(
        adapter=adapter_cls.name,
        bundle=str(root).replace("\\", "/"),
        frames=len(frames),
        modalities=modalities,
        available_seen=available_seen,
        unavailable_emitted=unavailable,
        missing_available=missing_available,
        manifest_rejected=report.rejected_modalities(),
        metric=metric,
        native=native,
        adapter_value=adapter_value,
        metric_diff=diff,
        passed=passed,
        notes=tuple(notes),
    )
