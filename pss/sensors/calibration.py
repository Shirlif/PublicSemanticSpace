"""Calibration gate for sensor manifests (P3-7 / A6).

The gate is deliberately separate from ``SensorManifest`` validity: a manifest
can describe a simulator field without calibration, but an **available real**
field must carry a calibration reference and a matching, valid calibration
record before it can be admitted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .manifest import SensorField, SensorManifest

ALLOWED = "allowed"
REJECTED = "rejected"
NOT_APPLICABLE = "not_applicable"


class CalibrationError(RuntimeError):
    """Raised when an uncalibrated field is used while the gate is closed."""


@dataclass(frozen=True)
class CalibrationRecord:
    ref: str
    modality: str
    method: str = "unknown"
    samples: int = 0
    ece: float | None = None
    verified_utc: str | None = None
    valid: bool = True


@dataclass(frozen=True)
class CalibrationFinding:
    modality: str
    status: str
    reason: str


@dataclass(frozen=True)
class CalibrationReport:
    source: str
    findings: tuple[CalibrationFinding, ...]

    def _finding(self, modality: str) -> CalibrationFinding | None:
        for finding in self.findings:
            if finding.modality == modality:
                return finding
        return None

    def allowed(self, modality: str) -> bool:
        finding = self._finding(modality)
        return finding is not None and finding.status == ALLOWED

    def reason(self, modality: str) -> str:
        finding = self._finding(modality)
        return "" if finding is None else finding.reason

    def allowed_modalities(self) -> tuple[str, ...]:
        return tuple(f.modality for f in self.findings if f.status == ALLOWED)

    def rejected_modalities(self) -> tuple[str, ...]:
        return tuple(f.modality for f in self.findings if f.status == REJECTED)


def requires_calibration(field: SensorField) -> bool:
    """Real available fields need calibration; sim/oracle fields do not."""
    return bool(field.available) and (
        field.provenance == "real" or field.fidelity == "real-anchor"
    )


def check_manifest(
    manifest: SensorManifest,
    records: Iterable[CalibrationRecord] = (),
    *,
    max_ece: float = 0.10,
) -> CalibrationReport:
    by_ref = {record.ref: record for record in records}
    findings: list[CalibrationFinding] = []
    for field in manifest.fields:
        if not field.available:
            findings.append(
                CalibrationFinding(field.modality, NOT_APPLICABLE, "field unavailable")
            )
            continue
        if not requires_calibration(field):
            findings.append(
                CalibrationFinding(
                    field.modality,
                    ALLOWED,
                    "sim/oracle field; calibration not required",
                )
            )
            continue
        if not field.calibration_ref:
            findings.append(
                CalibrationFinding(field.modality, REJECTED, "missing calibration_ref")
            )
            continue
        record = by_ref.get(field.calibration_ref)
        if record is None:
            findings.append(
                CalibrationFinding(
                    field.modality,
                    REJECTED,
                    f"no calibration record for {field.calibration_ref!r}",
                )
            )
            continue
        if not record.valid:
            findings.append(
                CalibrationFinding(field.modality, REJECTED, "calibration record invalid")
            )
            continue
        if record.ece is not None and float(record.ece) > max_ece:
            findings.append(
                CalibrationFinding(
                    field.modality,
                    REJECTED,
                    f"ECE {float(record.ece):.3f} > {max_ece:.3f}",
                )
            )
            continue
        findings.append(
            CalibrationFinding(
                field.modality,
                ALLOWED,
                f"calibrated via {field.calibration_ref!r}",
            )
        )
    return CalibrationReport(source=manifest.source, findings=tuple(findings))


class CalibrationGate:
    """Admission gate backed by a ``CalibrationReport``."""

    def __init__(self, report: CalibrationReport) -> None:
        self.report = report

    def allow(self, modality: str) -> bool:
        return self.report.allowed(modality)

    def assert_allowed(self, modality: str) -> None:
        if not self.allow(modality):
            raise CalibrationError(
                f"{modality!r} not admitted: {self.report.reason(modality) or 'unknown'}"
            )
