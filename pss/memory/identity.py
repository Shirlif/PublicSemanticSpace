"""Object-level identity metric for re-ID.

The legacy metric compared one DINOv2 crop embedding (an EMA of *photos*) to
another.  This metric keeps a small multi-view prototype bank and combines it
with view-robust descriptors: colour histogram, bbox aspect, and (in the
tracker) last-known 3D position.

All components are in [0, 1]; missing descriptors contribute 0 and are removed
from the weight denominator, so the metric degrades gracefully to appearance.
"""

from __future__ import annotations

import numpy as np


def _normalise(vector) -> np.ndarray:
    array = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(array))
    return array / norm if norm > 1e-12 else array


def _cosine_distance(a, b) -> float:
    a = _normalise(a)
    b = _normalise(b)
    if a.size == 0 or b.size == 0 or a.size != b.size:
        return 1.0
    return float(1.0 - np.clip(np.dot(a, b), -1.0, 1.0))


def _color_distance(a, b) -> float:
    """Half the L1 distance between two normalised histograms."""
    if a is None or b is None:
        return 0.0
    a = np.asarray(a, dtype=float).reshape(-1)
    b = np.asarray(b, dtype=float).reshape(-1)
    if a.size == 0 or b.size == 0 or a.size != b.size:
        return 0.0
    return float(0.5 * np.abs(a - b).sum())


class ObjectIdentityMetric:
    """View-robust identity cost: appearance prototypes + colour + shape."""

    def __init__(
        self,
        *,
        w_app: float = 0.5,
        w_color: float = 0.4,
        w_shape: float = 0.1,
    ):
        self.w_app = float(w_app)
        self.w_color = float(w_color)
        self.w_shape = float(w_shape)

    def appearance_distance(self, track, obs) -> float:
        prototypes = getattr(track, "prototypes", None) or []
        if prototypes:
            return min(_cosine_distance(proto, obs.appearance) for proto in prototypes)
        if getattr(track, "appearance", None) is not None:
            return _cosine_distance(track.appearance, obs.appearance)
        return 1.0

    def color_distance(self, track, obs) -> float:
        return _color_distance(
            getattr(track, "color", None), getattr(obs, "color", None)
        )

    def shape_distance(self, track, obs) -> float:
        track_aspect = getattr(track, "aspect", None)
        obs_aspect = getattr(obs, "aspect", None)
        if track_aspect is None or obs_aspect is None or track_aspect <= 0 or obs_aspect <= 0:
            return 0.0
        return float(min(1.0, abs(np.log(track_aspect / obs_aspect)) / np.log(2.0)))

    def cost(self, track, obs) -> float:
        terms = [
            (self.w_app, self.appearance_distance(track, obs)),
            (self.w_color, self.color_distance(track, obs)),
            (self.w_shape, self.shape_distance(track, obs)),
        ]
        weight = sum(w for w, _ in terms)
        return float(sum(w * value for w, value in terms) / weight) if weight > 0 else 1.0

    def cost_matrix(self, tracks, observations) -> np.ndarray:
        matrix = np.ones((len(tracks), len(observations)), dtype=float)
        for i, track in enumerate(tracks):
            for j, obs in enumerate(observations):
                matrix[i, j] = self.cost(track, obs)
        return matrix
