"""Bundle-backed contact adapter (P3-4).

The native PSS Isaac bundle carries per-object contact annotations in
``gt.parquet``: ``contact_points``, ``net_force_n``, ``in_contact_with`` and
``grasped_by``. They are exposed as ``contact`` frames, one per object per
physics step.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from pss.reasoning.relations import RelationRecord

from ..manifest import SensorManifest, load_manifest
from ..registry import SensorFrame, register_adapter

_MANIFEST_PATH = (
    Path(__file__).resolve().parents[3] / "contracts" / "sensor_manifests" / "pss_native_isaac.yaml"
)


def _as_list(value):
    if value is None:
        return []
    try:
        return list(value)
    except TypeError:
        return []


class BundleContactAdapter:
    name = "pss_native_isaac.contact"
    manifest: SensorManifest = load_manifest(_MANIFEST_PATH)

    def __init__(self, bundle: str | Path | None = None) -> None:
        self.bundle = None if bundle is None else Path(bundle)

    def read(self, bundle: str | Path | None = None) -> Iterable[SensorFrame]:
        root = Path(bundle) if bundle is not None else self.bundle
        if root is None:
            raise ValueError("bundle path is required")
        gt = pd.read_parquet(root / "gt.parquet")
        required = {"physics_step", "t_s", "instance_id"}
        missing = required - set(gt.columns)
        if missing:
            raise ValueError(f"contact adapter: gt.parquet missing columns {sorted(missing)}")
        for _, row in gt.iterrows():
            yield SensorFrame(
                step=int(row["physics_step"]),
                t_s=float(row["t_s"]),
                modality="contact",
                payload={
                    "instance_id": str(row["instance_id"]),
                    "contact_points": _as_list(row.get("contact_points")),
                    "net_force_n": float(row.get("net_force_n", 0.0)),
                    "in_contact_with": _as_list(row.get("in_contact_with")),
                    "grasped_by": row.get("grasped_by"),
                },
                provenance="sim",
            )


def contact_records(frames: Iterable[SensorFrame]) -> list[RelationRecord]:
    """Convert contact frames into symbolic relations for the runtime."""
    records: list[RelationRecord] = []
    for frame in frames:
        payload = frame.payload
        subject = str(payload["instance_id"])
        for other in payload.get("in_contact_with") or []:
            records.append(
                RelationRecord(
                    subject=subject,
                    predicate="in_contact_with",
                    object=str(other),
                    confidence=1.0,
                    source="contact",
                )
            )
        grasped_by = payload.get("grasped_by")
        if grasped_by:
            records.append(
                RelationRecord(
                    subject=subject,
                    predicate="grasped_by",
                    object=str(grasped_by),
                    confidence=1.0,
                    source="contact",
                )
            )
    return records


def ingest_contact(runtime, frames: Iterable[SensorFrame]) -> int:
    """Write contact relations into a runtime, grouped by frame step."""
    by_step: dict[int, list[SensorFrame]] = {}
    for frame in frames:
        by_step.setdefault(int(frame.step), []).append(frame)
    added = 0
    for step in sorted(by_step):
        records = contact_records(by_step[step])
        if records:
            added += int(runtime.relations.add_symbolic(records, runtime.state) or 0)
    return added


def contact_event_count(frames: Iterable[SensorFrame]) -> int:
    return len(contact_records(frames))


def register_bundle_contact_adapter() -> None:
    register_adapter(BundleContactAdapter.name, BundleContactAdapter, replace=True)
