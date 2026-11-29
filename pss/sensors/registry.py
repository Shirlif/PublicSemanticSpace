"""Adapter registry for sensor manifests.

Adapters translate one platform's native bundle/stream into ``SensorFrame``
objects. Registration is name-based so a new platform can be onboarded by
adding a manifest + an adapter, without touching the PSS runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol, runtime_checkable

from .calibration import CalibrationError, CalibrationRecord, check_manifest
from .manifest import SensorManifest


@dataclass(frozen=True)
class SensorFrame:
    step: int
    t_s: float
    modality: str
    payload: dict[str, Any]
    provenance: str = "unknown"


@runtime_checkable
class SensorAdapter(Protocol):
    name: str
    manifest: SensorManifest

    def read(self, bundle: str | Path) -> Iterable[SensorFrame]:
        ...


_REGISTRY: dict[str, type] = {}


def register_adapter(
    name: str,
    adapter_cls: type,
    *,
    replace: bool = False,
    calibration_records: Iterable[CalibrationRecord] = (),
    max_ece: float = 0.10,
) -> None:
    if not name:
        raise ValueError("adapter name must be non-empty")
    manifest = getattr(adapter_cls, "manifest", None)
    if not isinstance(manifest, SensorManifest):
        raise ValueError(f"adapter {name!r} must expose a SensorManifest as .manifest")
    report = check_manifest(manifest, calibration_records, max_ece=max_ece)
    rejected = report.rejected_modalities()
    if rejected:
        reasons = "; ".join(f"{m}: {report.reason(m)}" for m in rejected)
        raise CalibrationError(f"adapter {name!r} not admitted: {reasons}")
    if name in _REGISTRY and not replace:
        raise ValueError(f"adapter {name!r} is already registered")
    _REGISTRY[name] = adapter_cls


def get_adapter(name: str) -> type:
    try:
        return _REGISTRY[name]
    except KeyError as exc:
        raise KeyError(f"unknown adapter {name!r}; registered: {sorted(_REGISTRY)}") from exc


def list_adapters() -> list[str]:
    return sorted(_REGISTRY)


def clear_adapters() -> None:
    _REGISTRY.clear()
