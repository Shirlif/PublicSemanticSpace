"""Descriptive sensor manifests for platform adaptation.

A manifest records **what a source provides** — modality, native field, shape,
unit, frame, rate, calibration reference, provenance and fidelity. It is a
catalog, not a contract: adapters map the native fields into PSS, and missing
modalities are marked ``available: false`` instead of forcing the source to
change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

FIDELITIES = ("sim-high", "sim-mid", "real-anchor", "unavailable")
PROVENANCES = ("sim", "real", "derived", "oracle", "unknown")


class SensorManifestError(ValueError):
    """Raised when a sensor manifest is malformed."""


def _require(raw: Mapping[str, Any], key: str, where: str) -> Any:
    value = raw.get(key)
    if value is None or (isinstance(value, str) and not value.strip()):
        raise SensorManifestError(f"{where}: missing {key!r}")
    return value


@dataclass(frozen=True)
class SensorField:
    modality: str
    native_key: str | None = None
    shape: str | None = None
    dtype: str | None = None
    unit: str | None = None
    frame: str | None = None
    rate_hz: float | None = None
    calibration_ref: str | None = None
    provenance: str = "unknown"
    fidelity: str = "unavailable"
    available: bool = True
    notes: str = ""

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], where: str = "fields[]") -> "SensorField":
        if not isinstance(raw, Mapping):
            raise SensorManifestError(f"{where}: expected a mapping")
        modality = str(_require(raw, "modality", where))
        available = bool(raw.get("available", True))
        native_key_raw = raw.get("native_key")
        if native_key_raw is None or (isinstance(native_key_raw, str) and not native_key_raw.strip()):
            if available:
                raise SensorManifestError(f"{where}: missing 'native_key' for available field")
            native_key = None
        else:
            native_key = str(native_key_raw)
        fidelity = str(raw.get("fidelity", "unavailable"))
        if fidelity not in FIDELITIES:
            raise SensorManifestError(
                f"{where}: fidelity must be one of {FIDELITIES}, got {fidelity!r}"
            )
        provenance = str(raw.get("provenance", "unknown"))
        if provenance not in PROVENANCES:
            raise SensorManifestError(
                f"{where}: provenance must be one of {PROVENANCES}, got {provenance!r}"
            )
        rate = raw.get("rate_hz")
        return cls(
            modality=modality,
            native_key=native_key,
            shape=None if raw.get("shape") is None else str(raw["shape"]),
            dtype=None if raw.get("dtype") is None else str(raw["dtype"]),
            unit=None if raw.get("unit") is None else str(raw["unit"]),
            frame=None if raw.get("frame") is None else str(raw["frame"]),
            rate_hz=None if rate is None else float(rate),
            calibration_ref=(
                None if raw.get("calibration_ref") is None else str(raw["calibration_ref"])
            ),
            provenance=provenance,
            fidelity=fidelity,
            available=available,
            notes=str(raw.get("notes", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "modality": self.modality,
            "native_key": self.native_key,
            "shape": self.shape,
            "dtype": self.dtype,
            "unit": self.unit,
            "frame": self.frame,
            "rate_hz": self.rate_hz,
            "calibration_ref": self.calibration_ref,
            "provenance": self.provenance,
            "fidelity": self.fidelity,
            "available": self.available,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class SensorManifest:
    source: str
    platform: str
    robot: str
    version: str
    fields: tuple[SensorField, ...]
    notes: str = ""

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "SensorManifest":
        if not isinstance(raw, Mapping):
            raise SensorManifestError("manifest: expected a mapping")
        fields_raw = raw.get("fields")
        if not isinstance(fields_raw, list) or not fields_raw:
            raise SensorManifestError("manifest: 'fields' must be a non-empty list")
        fields = tuple(
            SensorField.from_dict(item, where=f"fields[{i}]")
            for i, item in enumerate(fields_raw)
        )
        manifest = cls(
            source=str(_require(raw, "source", "manifest")),
            platform=str(_require(raw, "platform", "manifest")),
            robot=str(_require(raw, "robot", "manifest")),
            version=str(_require(raw, "version", "manifest")),
            fields=fields,
            notes=str(raw.get("notes", "")),
        )
        manifest.validate()
        return manifest

    def validate(self) -> None:
        if not self.source or not self.platform or not self.robot or not self.version:
            raise SensorManifestError("manifest: source/platform/robot/version are required")
        if not self.fields:
            raise SensorManifestError("manifest: at least one field is required")
        keys = [(f.modality, f.native_key) for f in self.fields]
        if len(keys) != len(set(keys)):
            raise SensorManifestError("manifest: duplicate (modality, native_key) entry")

    def modalities(self) -> tuple[str, ...]:
        return tuple(sorted({f.modality for f in self.fields}))

    def available_modalities(self) -> tuple[str, ...]:
        return tuple(sorted({f.modality for f in self.fields if f.available}))

    def field(self, modality: str) -> SensorField | None:
        for item in self.fields:
            if item.modality == modality:
                return item
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "platform": self.platform,
            "robot": self.robot,
            "version": self.version,
            "notes": self.notes,
            "fields": [f.to_dict() for f in self.fields],
        }


def load_manifest(path: str | Path) -> SensorManifest:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return SensorManifest.from_dict(raw)


def load_manifests(root: str | Path) -> list[SensorManifest]:
    return [load_manifest(p) for p in sorted(Path(root).glob("*.yaml"))]
