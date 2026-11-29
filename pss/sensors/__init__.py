"""Sensor manifests and adapters (P3).

The manifest is descriptive; the adapter maps native fields into PSS. Missing
modalities are reported as unavailable, not treated as contract failures.
"""

from .calibration import (
    ALLOWED,
    NOT_APPLICABLE,
    REJECTED,
    CalibrationError,
    CalibrationFinding,
    CalibrationGate,
    CalibrationRecord,
    CalibrationReport,
    check_manifest,
    requires_calibration,
)
from .manifest import (
    FIDELITIES,
    PROVENANCES,
    SensorField,
    SensorManifest,
    SensorManifestError,
    load_manifest,
    load_manifests,
)
from .registry import (
    SensorAdapter,
    SensorFrame,
    clear_adapters,
    get_adapter,
    list_adapters,
    register_adapter,
)

__all__ = [
    "FIDELITIES",
    "PROVENANCES",
    "SensorField",
    "SensorManifest",
    "SensorManifestError",
    "load_manifest",
    "load_manifests",
    "ALLOWED",
    "REJECTED",
    "NOT_APPLICABLE",
    "CalibrationRecord",
    "CalibrationFinding",
    "CalibrationReport",
    "CalibrationGate",
    "CalibrationError",
    "check_manifest",
    "requires_calibration",
    "SensorAdapter",
    "SensorFrame",
    "register_adapter",
    "get_adapter",
    "list_adapters",
    "clear_adapters",
]
