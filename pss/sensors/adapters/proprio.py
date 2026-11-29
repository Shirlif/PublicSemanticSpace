"""Bundle-backed proprioception adapter (P3-3 scaffold).

Reads joint states from ``robot_state.parquet`` when present, otherwise from
``obs_frames.robot_q``; end-effector poses come from ``obs_frames.ee_pose``.
The native PSS Isaac bundle has no IMU stream, so IMU stays unavailable.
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


def _as_list(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return list(value)
    try:
        return list(value)
    except TypeError:
        return None


class BundleProprioAdapter:
    name = "pss_native_isaac.proprio"
    manifest: SensorManifest = load_manifest(_MANIFEST_PATH)

    def __init__(self, bundle: str | Path | None = None) -> None:
        self.bundle = None if bundle is None else Path(bundle)

    def read(self, bundle: str | Path | None = None) -> Iterable[SensorFrame]:
        root = Path(bundle) if bundle is not None else self.bundle
        if root is None:
            raise ValueError("bundle path is required")

        robot_state_path = root / "robot_state.parquet"
        has_robot_state = robot_state_path.exists() and len(pd.read_parquet(robot_state_path)) > 0

        if has_robot_state:
            state = pd.read_parquet(robot_state_path)
            for _, row in state.iterrows():
                yield SensorFrame(
                    step=int(row["physics_step"]),
                    t_s=float(row["t_s"]),
                    modality="proprio.joint",
                    payload={
                        "q": _as_list(row.get("q")),
                        "qd": _as_list(row.get("qd")),
                        "tau": _as_list(row.get("tau")),
                    },
                    provenance="sim",
                )

        frames = pd.read_parquet(root / "obs_frames.parquet")
        for _, row in frames.iterrows():
            step = int(row["step"])
            t_s = float(row["t_s"])
            if not has_robot_state:
                q = _as_list(row.get("robot_q"))
                if q:
                    yield SensorFrame(
                        step=step,
                        t_s=t_s,
                        modality="proprio.joint",
                        payload={"q": q},
                        provenance="sim",
                    )
            ee = _as_list(row.get("ee_pose"))
            if ee:
                yield SensorFrame(
                    step=step,
                    t_s=t_s,
                    modality="proprio.ee_pose",
                    payload={"ee_pose": ee},
                    provenance="sim",
                )


def register_bundle_proprio_adapter() -> None:
    register_adapter(BundleProprioAdapter.name, BundleProprioAdapter, replace=True)
