"""Adapter-path replay for consistency checks (P3-2).

Runs the same runtime as ``pss.detect.replay`` but builds observations through
the sensor adapters. The resulting entity trace is compared with the native
bundle replay; the acceptance bar is a retention difference <= 0.01.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pss.memory.perception import Observation
from pss.runtime.variants import build_runtime

from .adapters.vision import BundleVisionAdapter


def _one_hot(index: int, size: int) -> np.ndarray:
    vector = np.zeros(size, dtype=float)
    vector[index] = 1.0
    return vector


def _empty_embedding(value) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    try:
        return len(value) == 0
    except TypeError:
        return True


def replay_with_adapters(
    bundle: str | Path,
    *,
    variant: str = "full",
    adapter_cls=BundleVisionAdapter,
) -> pd.DataFrame:
    root = Path(bundle)
    adapter = adapter_cls(root)
    frames = [f for f in adapter.read(root) if f.modality == "vision.detections"]
    if not frames:
        return pd.DataFrame(columns=["step", "t_s", "gt_id", "pred_id"])

    identity_ids = sorted({str(row["emb_ref"]) for frame in frames for row in frame.payload})
    index = {identity: i for i, identity in enumerate(identity_ids)}
    tier = "frozen_real" if any(
        not _empty_embedding(row.get("emb")) for frame in frames for row in frame.payload
    ) else "oracle"
    runtime = build_runtime(variant, tier=tier)

    rows = []
    for frame_idx, frame in enumerate(frames):
        observations = []
        for row in frame.payload:
            identity = str(row["emb_ref"])
            emb = row.get("emb")
            appearance = (
                _one_hot(index[identity], len(identity_ids))
                if _empty_embedding(emb)
                else np.asarray(emb, dtype=float)
            )
            observations.append(
                Observation(
                    gt_id=identity,
                    pos=np.asarray(row["pose_xyz"], dtype=float),
                    quat=np.asarray(row["pose_quat"], dtype=float),
                    appearance=appearance,
                    raw={
                        "vision": np.zeros(4),
                        "geometry": np.zeros(4),
                        "tactile": np.zeros(4),
                    },
                    confidence=float(row["score"]),
                    category=str(row["class_pred"]),
                    frame=frame_idx,
                    gt_category=str(row["class_pred"]),
                )
            )
        result = runtime.ingest(observations, frame_idx)
        for kind in ("matched", "new", "reid"):
            for track_id, identity in result.get("events", {}).get(kind, []):
                if identity is not None:
                    rows.append(
                        {
                            "step": int(frame.step),
                            "t_s": float(frame.t_s),
                            "gt_id": str(identity),
                            "pred_id": str(track_id),
                        }
                    )
    return pd.DataFrame(rows, columns=["step", "t_s", "gt_id", "pred_id"])
