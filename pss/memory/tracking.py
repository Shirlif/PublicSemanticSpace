"""Multi-object tracker with pose + appearance + time association (Phase 6).

Association never uses GT ids. GT ids ride along in observations for
evaluation only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .perception import Observation
from .scene_graph import SceneGraph, Track


@dataclass
class TrackerConfig:
    gate_radius: float = 0.25
    max_cost: float = 1.0
    w_pose: float = 0.6
    w_app: float = 0.3
    w_time: float = 0.1
    w_category: float = 0.05
    appearance_alpha: float = 0.2
    velocity_alpha: float = 0.3
    dormancy_missed: int = 2
    missing_missed: int = 6
    historical_missed: int = 12
    reid_max_age: int = 150
    reid_pose_gate: float = 0.5
    reid_app_min: float = 0.5
    reid_w_pose: float = 0.0
    reid_w_app: float = 1.0
    # When a learned/appearance metric is supplied, the metric branch used to
    # ignore pose entirely.  Same-looking objects (twins) then swapped IDs on
    # re-ID.  Enable this to hard-gate candidates by last-known position and
    # optionally add a pose penalty to the metric cost.
    reid_pose_gate_enabled: bool = False
    # Object-level identity descriptors (opt-in; 0 keeps the legacy behaviour).
    w_color: float = 0.0
    w_shape: float = 0.0
    proto_capacity: int = 8
    proto_add_sim: float = 0.85
    # If the best and runner-up re-ID costs are this close, skip the assignment
    # and do not spawn a duplicate track; the next frame can resolve it.
    ambiguity_margin: float = 0.0
    # Recently dormant tracks use a tighter gate: a still-occluded object's
    # track must not be stolen by a neighbour during the first frames of
    # reappearance.  After ``reid_hold_frames`` misses the normal gate applies.
    reid_hold_frames: int = 0
    reid_hold_gate: float = 0.0
    # M1: a bbox much smaller than the track's history is a truncated object.
    partial_area_ratio: float = 0.3
    # M2: keep a re-ID match pending for N frames before committing it.
    pending_frames: int = 0
    pending_replace_margin: float = 0.05
    pending_commit_max_cost: float = 0.6
    metric: object | None = None
    metric_max_cost: float = 0.9


def _normalize(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def _category_distance(track_category: str | None, obs_category: str | None) -> float:
    """0 when compatible (unknown on either side, or equal), 1 on conflict."""
    if track_category is None or obs_category is None:
        return 0.0
    return 0.0 if track_category == obs_category else 1.0


class Tracker:
    def __init__(self, config: TrackerConfig | None = None, graph: SceneGraph | None = None):
        self.config = config or TrackerConfig()
        self.graph = graph or SceneGraph()
        self.pending: dict[str, dict] = {}

    def _is_partial(self, track, obs) -> bool:
        """A truncated bbox (much smaller / wrong aspect) has an unreliable pose."""
        if self.config.partial_area_ratio <= 0.0:
            return False
        if track.observations < 3:
            return False
        area = getattr(obs, "bbox_area", None)
        areas = getattr(track, "bbox_areas", None)
        base = (
            float(np.median(areas))
            if areas
            else getattr(track, "bbox_area", None)
        )
        if (
            area is not None
            and base is not None
            and base > 0
            and area < self.config.partial_area_ratio * base
        ):
            return True
        track_aspect = getattr(track, "aspect", None)
        obs_aspect = getattr(obs, "aspect", None)
        if track_aspect and obs_aspect and track_aspect > 0 and obs_aspect > 0:
            ratio = obs_aspect / track_aspect
            if ratio > 5.0 or ratio < 0.2:
                return True
        return False

    def _appearance_distance(self, track, obs) -> float:
        """Best view in the prototype bank, not an EMA of photos."""
        prototypes = getattr(track, "prototypes", None) or []
        if prototypes:
            observation = _normalize(obs.appearance)
            if observation.size == 0:
                return 1.0
            similarities = [
                float(np.dot(_normalize(proto), observation))
                for proto in prototypes
                if proto is not None
            ]
            return 1.0 - max(similarities) if similarities else 1.0
        if track.appearance is not None:
            return 1.0 - float(
                np.dot(_normalize(track.appearance), _normalize(obs.appearance))
            )
        return 0.5

    def _color_distance(self, track, obs) -> float:
        a = getattr(track, "color", None)
        b = getattr(obs, "color", None)
        if a is None or b is None:
            return 0.0
        a = np.asarray(a, dtype=float).reshape(-1)
        b = np.asarray(b, dtype=float).reshape(-1)
        if a.size == 0 or b.size != a.size:
            return 0.0
        return float(0.5 * np.abs(a - b).sum())

    def _shape_distance(self, track, obs) -> float:
        a = getattr(track, "aspect", None)
        b = getattr(obs, "aspect", None)
        if a is None or b is None or a <= 0 or b <= 0:
            return 0.0
        return float(min(1.0, abs(np.log(a / b)) / np.log(2.0)))

    def _add_prototype(self, track, obs) -> None:
        """Keep a small bank of distinct views instead of averaging photos."""
        vector = _normalize(obs.appearance)
        if vector.size == 0:
            return
        prototypes = track.prototypes
        if prototypes:
            similarity = max(
                float(np.dot(_normalize(proto), vector)) for proto in prototypes
            )
            if similarity >= self.config.proto_add_sim:
                return
        prototypes.append(vector.copy())
        capacity = max(1, int(self.config.proto_capacity))
        if len(prototypes) > capacity:
            del prototypes[: len(prototypes) - capacity]

    def step(self, observations: list[Observation], t: int) -> dict:
        cfg = self.config
        active = [tr for tr in self.graph.tracks.values() if tr.status == "active"]
        predicted = {tr.id: tr.pos + tr.velocity for tr in active}

        cost = np.full((len(active), len(observations)), 1e6, dtype=float)
        for i, track in enumerate(active):
            for j, obs in enumerate(observations):
                d_pos = float(np.linalg.norm(predicted[track.id] - obs.pos))
                if d_pos > cfg.gate_radius:
                    continue
                d_app = self._appearance_distance(track, obs)
                c = (
                    cfg.w_pose * (d_pos / cfg.gate_radius)
                    + cfg.w_app * max(0.0, d_app)
                    + cfg.w_color * self._color_distance(track, obs)
                    + cfg.w_shape * self._shape_distance(track, obs)
                    + cfg.w_time * min(1.0, track.missed / 5.0)
                    + cfg.w_category
                    * _category_distance(track.category, obs.category)
                )
                if c <= cfg.max_cost:
                    cost[i, j] = c

        events = {"matched": [], "new": [], "dormant": [], "reid": []}
        matched_tracks: set[str] = set()
        matched_obs: set[int] = set()

        if cost.size:
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if cost[r, c] <= cfg.max_cost:
                    track, obs = active[int(r)], observations[int(c)]
                    self._update(track, obs, t)
                    matched_tracks.add(track.id)
                    matched_obs.add(id(obs))
                    events["matched"].append((track.id, obs.gt_id))

        for track in active:
            if track.id in matched_tracks:
                continue
            track.missed += 1
            if track.missed >= cfg.historical_missed:
                track.status = "historical"
            elif track.missed >= cfg.missing_missed:
                track.status = "missing"
            elif track.missed >= cfg.dormancy_missed:
                track.status = "dormant"
            if track.status != "active":
                events["dormant"].append((track.id, track.status))

        unmatched = [obs for obs in observations if id(obs) not in matched_obs]
        if (
            cfg.metric is not None
            and hasattr(cfg.metric, "cost_matrix")
            and unmatched
        ):
            candidates = self.graph.reid_candidates(t, cfg.reid_max_age)
            if candidates:
                cost = cfg.metric.cost_matrix(candidates, unmatched)
                if cfg.reid_pose_gate_enabled:
                    # Re-ID after an occlusion is where same-appearance objects
                    # swap IDs.  Last-known position is the cheap signal that
                    # breaks the tie; the appearance metric only decides among
                    # candidates that are physically plausible.
                    for i, track in enumerate(candidates):
                        gate = cfg.reid_pose_gate
                        if (
                            cfg.reid_hold_frames > 0
                            and cfg.reid_hold_gate > 0.0
                            and track.missed <= cfg.reid_hold_frames
                        ):
                            gate = cfg.reid_hold_gate
                        for j, obs in enumerate(unmatched):
                            if self._is_partial(track, obs):
                                cost[i, j] = 1e6
                                continue
                            d_pos = float(np.linalg.norm(track.pos - obs.pos))
                            if d_pos > gate:
                                cost[i, j] = 1e6
                            elif cfg.reid_w_pose > 0.0:
                                cost[i, j] += cfg.reid_w_pose * (d_pos / gate)
                pending_tracks = [tr for tr in candidates if tr.id in self.pending]
                fresh_tracks = [tr for tr in candidates if tr.id not in self.pending]
                # A pending track may be reclaimed by a better observation
                # before its commitment expires.
                for track in pending_tracks:
                    i = candidates.index(track)
                    best_j: int | None = None
                    best_cost = float("inf")
                    for j, obs in enumerate(unmatched):
                        if id(obs) in matched_obs:
                            continue
                        value = float(cost[i, j])
                        if value < best_cost:
                            best_cost, best_j = value, j
                    if (
                        best_j is not None
                        and best_cost
                        <= min(cfg.metric_max_cost, cfg.pending_commit_max_cost)
                        and best_cost
                        <= float(self.pending[track.id]["cost"])
                        + cfg.pending_replace_margin
                    ):
                        # Refresh with the latest observation but keep the age,
                        # so the hold window still expires.
                        self._update(track, unmatched[best_j], t, activate=False)
                        self.pending[track.id]["obs"] = unmatched[best_j]
                        self.pending[track.id]["cost"] = best_cost
                        matched_obs.add(id(unmatched[best_j]))
                        events["reid"].append(
                            (track.id, unmatched[best_j].gt_id)
                        )
                if fresh_tracks:
                    fresh_cost = cost[
                        [candidates.index(track) for track in fresh_tracks]
                    ]
                    rows, cols = linear_sum_assignment(fresh_cost)
                    for r, c in zip(rows, cols):
                        if fresh_cost[r, c] <= cfg.metric_max_cost:
                            track = fresh_tracks[int(r)]
                            obs = unmatched[int(c)]
                            if (
                                cfg.pending_frames > 0
                                and float(fresh_cost[r, c])
                                <= cfg.pending_commit_max_cost
                            ):
                                self._update(track, obs, t, activate=False)
                                self.pending[track.id] = {
                                    "obs": obs,
                                    "cost": float(fresh_cost[r, c]),
                                    "age": 0,
                                }
                            else:
                                self._update(track, obs, t)
                            events["reid"].append((track.id, obs.gt_id))
                            matched_obs.add(id(obs))
                ambiguous: set[int] = set()
                if cfg.ambiguity_margin > 0.0 and len(candidates) > 1:
                    for j, obs in enumerate(unmatched):
                        if id(obs) in matched_obs:
                            continue
                        values = np.sort(cost[:, j])
                        if (
                            len(values) >= 2
                            and values[0] <= cfg.metric_max_cost
                            and values[1] - values[0] < cfg.ambiguity_margin
                        ):
                            ambiguous.add(id(obs))
                for obs in unmatched:
                    if id(obs) not in matched_obs and id(obs) not in ambiguous:
                        track = self._new_track(obs, t)
                        events["new"].append((track.id, obs.gt_id))
                self._age_pending(t, events)
                return events

        for obs in observations:
            if id(obs) in matched_obs:
                continue
            best: Track | None = None
            best_cost = 1e9
            for track in self.graph.reid_candidates(t, cfg.reid_max_age):
                d_pos = float(np.linalg.norm(track.pos - obs.pos))
                if cfg.metric is not None:
                    c = float(cfg.metric.cost(track, obs))
                    if cfg.reid_pose_gate_enabled:
                        d_pos = float(np.linalg.norm(track.pos - obs.pos))
                        if d_pos > cfg.reid_pose_gate:
                            continue
                        if cfg.reid_w_pose > 0.0:
                            c += cfg.reid_w_pose * (d_pos / cfg.reid_pose_gate)
                else:
                    if d_pos > cfg.reid_pose_gate:
                        continue
                    d_app = (
                        1.0 - float(np.dot(track.appearance, obs.appearance))
                        if track.appearance is not None
                        else 1.0
                    )
                    if d_app > (1.0 - cfg.reid_app_min):
                        continue
                    c = (
                        cfg.reid_w_pose * (d_pos / cfg.reid_pose_gate)
                        + cfg.reid_w_app * d_app
                        + 0.1 * _category_distance(track.category, obs.category)
                    )
                if c < best_cost:
                    best, best_cost = track, c
            if best is not None:
                self._update(best, obs, t)
                events["reid"].append((best.id, obs.gt_id))
            else:
                track = self._new_track(obs, t)
                events["new"].append((track.id, obs.gt_id))

        self._age_pending(t, events)
        return events

    def _age_pending(self, t: int, events: dict) -> None:
        """Commit pending re-ID matches once their hold window expires."""
        if not self.pending:
            return
        frames = max(1, int(self.config.pending_frames))
        for track_id in list(self.pending):
            entry = self.pending[track_id]
            entry["age"] = int(entry.get("age", 0)) + 1
            if entry["age"] < frames:
                continue
            track = self.graph.get(track_id)
            if (
                track is not None
                and float(entry["cost"]) <= self.config.pending_commit_max_cost
            ):
                track.status = "active"
                track.missed = 0
                events["reid"].append((track_id, entry["obs"].gt_id))
            del self.pending[track_id]

    def _update(
        self, track: Track, obs: Observation, t: int, *, activate: bool = True
    ) -> None:
        cfg = self.config
        old_pos = track.pos.copy()
        if track.appearance is not None:
            track.appearance = _normalize(
                (1.0 - cfg.appearance_alpha) * track.appearance
                + cfg.appearance_alpha * obs.appearance
            )
        if obs.color is not None:
            color = np.asarray(obs.color, dtype=float).reshape(-1)
            if color.size:
                if track.color is None:
                    track.color = color.copy()
                else:
                    blended = (
                        (1.0 - cfg.appearance_alpha) * track.color
                        + cfg.appearance_alpha * color
                    )
                    total = float(blended.sum())
                    track.color = blended / total if total > 0 else blended
        if obs.aspect is not None:
            track.aspect = (
                float(obs.aspect)
                if track.aspect is None
                else (1.0 - cfg.appearance_alpha) * track.aspect
                + cfg.appearance_alpha * float(obs.aspect)
            )
        if getattr(obs, "bbox_area", None) is not None:
            track.bbox_area = (
                float(obs.bbox_area)
                if track.bbox_area is None
                else (1.0 - cfg.appearance_alpha) * track.bbox_area
                + cfg.appearance_alpha * float(obs.bbox_area)
            )
            track.bbox_areas.append(float(obs.bbox_area))
            if len(track.bbox_areas) > 10:
                del track.bbox_areas[:-10]
        self._add_prototype(track, obs)
        track.velocity = (
            (1.0 - cfg.velocity_alpha) * track.velocity
            + cfg.velocity_alpha * (obs.pos - track.pos)
        )
        track.pos = obs.pos.copy()
        track.quat = obs.quat.copy()
        if obs.category is not None:
            track.category = obs.category
        raw = obs.valid_raw() if getattr(obs, "streams", None) else obs.raw
        track.raw = {k: np.asarray(v, dtype=float).copy() for k, v in raw.items()}
        track.confidence = obs.confidence
        track.last_seen = t
        track.missed = 0
        if activate:
            track.status = "active"
        track.observations += 1
        self.graph.index.update(track.id, old_pos, track.pos)

    def _new_track(self, obs: Observation, t: int) -> Track:
        raw = obs.valid_raw() if getattr(obs, "streams", None) else obs.raw
        appearance = _normalize(obs.appearance)
        color = (
            None
            if getattr(obs, "color", None) is None
            else np.asarray(obs.color, dtype=float).reshape(-1).copy()
        )
        track = Track(
            id=self.graph.new_id(),
            pos=obs.pos.copy(),
            quat=obs.quat.copy(),
            appearance=appearance,
            color=color,
            aspect=getattr(obs, "aspect", None),
            bbox_area=getattr(obs, "bbox_area", None),
            bbox_areas=(
                [float(obs.bbox_area)]
                if getattr(obs, "bbox_area", None) is not None
                else []
            ),
            prototypes=[appearance.copy()] if appearance.size else [],
            category=obs.category,
            confidence=obs.confidence,
            first_seen=t,
            last_seen=t,
            raw={k: np.asarray(v, dtype=float).copy() for k, v in raw.items()},
        )
        self.graph.add(track)
        return track
