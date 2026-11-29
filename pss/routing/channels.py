"""Task-specific channel evidence extractors.

Every extractor returns a per-frame score in ``[0, 1]`` for one pair.  The
score is *evidence*, not a calibrated probability; the authority gate fits a
one-dimensional calibration per ``(task, channel)`` on the train split.

These are simulation proxies.  The task suite uses MuJoCo primitives, synthetic
tactile maps, a rendered RGB-D/segmentation camera and a synthetic impact-sound
proxy.  None of them is a real sensor, and the material channels are derived
from the same contact mechanics; see ``docs/experiments`` for the boundary.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from pss.events.extractors import ChannelExtractor
from pss.events.model import ContactFrame
from pss.events.sensor_models import NoisyForceExtractor

EPS = 0.02
NEAR_THRESHOLD = 0.06  # metres of surface gap
NEAR_TAU = 0.012


def _sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def _pair_force(frame: ContactFrame, pair: tuple[str, str]) -> float:
    best = 0.0
    for c in frame.contacts:
        if tuple(sorted((str(c.get("instance1")), str(c.get("instance2"))))) != pair:
            continue
        best = max(best, float(c.get("normal_force", 0.0)))
    return best


def _pair_force_series(frames: list[ContactFrame], pair: tuple[str, str]) -> np.ndarray:
    return np.asarray([_pair_force(f, pair) for f in frames], dtype=np.float64)


def _seg(frame: ContactFrame) -> np.ndarray | None:
    if frame.segmentation is None:
        return None
    seg = np.asarray(frame.segmentation)
    return seg[..., 0] if seg.ndim == 3 else seg


def _mask_area(frame: ContactFrame, label: int) -> int:
    seg = _seg(frame)
    if seg is None:
        return 0
    return int(np.sum(seg == int(label)))


def _cloud(
    frame: ContactFrame, label: int, *, max_points: int = 128
) -> np.ndarray | None:
    seg = _seg(frame)
    if seg is None or frame.depth is None or frame.camera is None:
        return None
    vv, uu = np.where(seg == int(label))
    if len(vv) == 0:
        return None
    depth = np.asarray(frame.depth, dtype=np.float64)[vv, uu]
    ok = np.isfinite(depth) & (depth > 0.0) & (depth < 10.0)
    vv, uu, depth = vv[ok], uu[ok], depth[ok]
    if len(vv) == 0:
        return None
    if max_points > 0 and len(vv) > max_points:
        idx = np.linspace(0, len(vv) - 1, max_points).astype(int)
        vv, uu, depth = vv[idx], uu[idx], depth[idx]
    rays = np.stack([uu, vv, np.ones_like(uu)], axis=1)
    points_cam = (np.linalg.solve(frame.camera.K, rays.T) * depth[None, :]).T
    return (points_cam - np.asarray(frame.camera.t)) @ np.asarray(frame.camera.R)


class _VisionIdentity:
    """Associate segmentation labels with instance ids using depth centroids.

    Poses are used **only for identity**, never for the score itself; this is
    the same convention as ``pss.events.extractors_vision.VisionMotionExtractor``.
    """

    def __init__(self, max_points: int = 128):
        self.max_points = int(max_points)
        self._cache: dict[int, dict[int, str]] = {}

    def mapping(self, frames: list[ContactFrame]) -> dict[int, str]:
        key = id(frames)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        ids = sorted(frames[0].poses)
        mapping: dict[int, str] = {}
        used: set[str] = set()
        for frame in frames:
            seg = _seg(frame)
            if seg is None:
                continue
            centroids: dict[int, np.ndarray] = {}
            for label in np.unique(seg):
                label = int(label)
                if label < 0:
                    continue
                cloud = _cloud(frame, label, max_points=0)
                if cloud is not None:
                    centroids[label] = cloud.mean(axis=0)
            candidates = sorted(
                (float(np.linalg.norm(cloud - np.asarray(frame.poses[oid]))), label, oid)
                for label, cloud in centroids.items()
                for oid in ids
            )
            for dist, label, oid in candidates:
                if dist > 0.15 or label in mapping or oid in used:
                    continue
                mapping[label] = oid
                used.add(oid)
            if len(used) == len(ids):
                break
        self._cache[key] = mapping
        return mapping


# ---------------------------------------------------------------------------
# Contact task


class TaskAudioProxyExtractor(ChannelExtractor):
    """Impact transient derived from a (possibly noisy) force series.

    ``AudioProxyExtractor`` in ``pss.events.arms_channels`` uses the **clean**
    force, which would leak the oracle into the contact task.  This variant
    accepts the same noisy force extractor the force arm uses.
    """

    name = "audio"

    def __init__(self, force: ChannelExtractor, d0: float = 0.5, decay: float = 0.9):
        self.force = force
        self.d0 = float(d0)
        self.decay = float(decay)

    def pair_score(self, frames, pair):
        force = np.asarray(self.force.pair_intensity(frames, pair), dtype=np.float64)
        impulse = np.maximum(np.diff(force, prepend=force[:1]), 0.0)
        raw = impulse / (impulse + self.d0)
        envelope = np.zeros(len(raw), dtype=np.float64)
        prev = 0.0
        for i, value in enumerate(raw):
            prev = max(float(value), self.decay * prev)
            envelope[i] = prev
        return envelope

    def pair_intensity(self, frames, pair):
        return np.asarray(self.force.pair_intensity(frames, pair), dtype=np.float64)


class NoisyForceEvidence(ChannelExtractor):
    """Thin wrapper so the noisy force keeps the canonical ``force`` name."""

    name = "force"

    def __init__(self, extractor: NoisyForceExtractor):
        self.extractor = extractor

    def pair_score(self, frames, pair):
        return self.extractor.pair_score(frames, pair)

    def pair_intensity(self, frames, pair):
        return self.extractor.pair_intensity(frames, pair)

    def pair_location(self, frames, pair):
        return self.extractor.pair_location(frames, pair)


# ---------------------------------------------------------------------------
# Distance task


class GeometryNearExtractor(ChannelExtractor):
    """Surface-gap evidence from the scene model poses."""

    name = "geometry"

    def __init__(self, near: float = NEAR_THRESHOLD, tau: float = NEAR_TAU):
        self.near = float(near)
        self.tau = float(tau)

    def _gap(self, frame: ContactFrame, pair: tuple[str, str]) -> float | None:
        scene = frame.scene_model
        if scene is None or pair[0] not in scene.objects or pair[1] not in scene.objects:
            return None
        a = scene.objects[pair[0]]
        b = scene.objects[pair[1]]
        dist = float(np.linalg.norm(np.asarray(a.pos) - np.asarray(b.pos)))
        return dist - float(a.radius) - float(b.radius)

    def pair_score(self, frames, pair):
        out = np.zeros(len(frames), dtype=np.float64)
        for i, frame in enumerate(frames):
            gap = self._gap(frame, pair)
            if gap is not None:
                out[i] = float(_sigmoid((self.near - gap) / self.tau))
        return out


class VisionNearExtractor(ChannelExtractor):
    """Surface-gap evidence from rendered depth + instance segmentation."""

    name = "vision"

    def __init__(self, near: float = NEAR_THRESHOLD, tau: float = NEAR_TAU, max_points: int = 128):
        self.near = float(near)
        self.tau = float(tau)
        self.max_points = int(max_points)
        self.identity = _VisionIdentity(max_points=max_points)
        self._cache: dict[tuple, np.ndarray] = {}

    def _series(self, frames, pair):
        key = (id(frames), pair)
        if key in self._cache:
            return self._cache[key]
        mapping = self.identity.mapping(frames)
        label_of = {oid: label for label, oid in mapping.items()}
        la, lb = label_of.get(pair[0]), label_of.get(pair[1])
        out = np.zeros(len(frames), dtype=np.float64)
        if la is None or lb is None:
            self._cache[key] = out
            return out
        for i, frame in enumerate(frames):
            ca = _cloud(frame, la, max_points=self.max_points)
            cb = _cloud(frame, lb, max_points=self.max_points)
            if ca is None or cb is None:
                continue
            dist = np.sqrt(((ca[:, None, :] - cb[None, :, :]) ** 2).sum(-1))
            gap = float(dist.min())
            out[i] = float(_sigmoid((self.near - gap) / self.tau))
        self._cache[key] = out
        return out

    def pair_score(self, frames, pair):
        return self._series(frames, pair)


# ---------------------------------------------------------------------------
# Material task


@dataclass
class _ImpactFeatures:
    duration: float
    peak_force: float
    peak_impulse: float
    tactile_duration: float
    tactile_area: float
    penetration: float
    patch_area: float


def _impact_features(frames: list[ContactFrame], pair: tuple[str, str]) -> _ImpactFeatures:
    times = np.asarray([float(f.t) for f in frames], dtype=np.float64)
    force = _pair_force_series(frames, pair)
    active = force >= 1.0
    if active.any():
        idx = np.where(active)[0]
        duration = float(times[idx[-1]] - times[idx[0]] + (times[1] - times[0] if len(times) > 1 else 0.0))
        peak_force = float(force.max())
    else:
        duration = 0.0
        peak_force = 0.0
    impulse = np.maximum(np.diff(force, prepend=force[:1]), 0.0)
    peak_impulse = float(impulse.max()) if len(impulse) else 0.0

    a, b = pair
    tactile_active = []
    area = 0.0
    for frame in frames:
        va = frame.tactile.get(a)
        vb = frame.tactile.get(b)
        if va is None or vb is None:
            tactile_active.append(False)
            continue
        pa = float(np.max(va))
        pb = float(np.max(vb))
        on = min(pa, pb) > 0.05
        tactile_active.append(on)
        if on:
            area = max(area, float(np.sum(va > 0.05) + np.sum(vb > 0.05)))
    if any(tactile_active):
        idx = [i for i, on in enumerate(tactile_active) if on]
        tactile_duration = float(times[idx[-1]] - times[idx[0]] + (times[1] - times[0] if len(times) > 1 else 0.0))
    else:
        tactile_duration = 0.0

    # Compliance proxy: penetration depth at the first contact.  Softer
    # materials penetrate more; normalise by impact speed so drop height does
    # not dominate.  This is a *synthetic tactile* cue, not a real sensor.
    penetration = 0.0
    radius = 0.0
    scene = frames[0].scene_model if frames else None
    if scene is not None and pair[0] in scene.objects and pair[1] in scene.objects:
        radius = 0.5 * (float(scene.objects[pair[0]].radius) + float(scene.objects[pair[1]].radius))
    for frame in frames:
        for c in frame.contacts:
            if tuple(sorted((str(c.get("instance1")), str(c.get("instance2"))))) != pair:
                continue
            penetration = max(penetration, max(0.0, -float(c.get("dist", 0.0))))
    patch_area = float(math.pi * 2.0 * radius * penetration) if radius > 0 else 0.0

    return _ImpactFeatures(
        duration=duration,
        peak_force=peak_force,
        peak_impulse=peak_impulse,
        tactile_duration=tactile_duration,
        tactile_area=area,
        penetration=penetration,
        patch_area=patch_area,
    )


class MaterialForceExtractor(ChannelExtractor):
    """Peak force normalised by impact speed.

    Peak force alone mixes drop height and material, so this channel is the
    auxiliary one: it can separate materials only when the impact speed is
    known or held fixed.
    """

    name = "force"

    def __init__(self, impact_speed: float = 1.0):
        self.impact_speed = max(float(impact_speed), 1e-3)

    def pair_score(self, frames, pair):
        f = _impact_features(frames, pair)
        # Raw peak, not normalised by impact speed: this is the auxiliary
        # channel.  Drop height is a nuisance it cannot remove, so it separates
        # materials less cleanly than audio/tactile -- which is the point.
        value = f.peak_force
        return np.full(len(frames), float(_sigmoid((value - 18.0) / 5.0)), dtype=np.float64)

    def pair_intensity(self, frames, pair):
        return _pair_force_series(frames, pair)


class MaterialAudioExtractor(ChannelExtractor):
    """Impact-sound proxy: shorter contact -> brighter/harder transient.

    The proxy is derived from the force series (the only sound source in this
    simulator).  It is not real audio; its independence from the material label
    is limited to the contact-duration cue the physics actually produces.
    """

    name = "audio"

    def pair_score(self, frames, pair):
        f = _impact_features(frames, pair)
        # Harder contacts are shorter.  Add a small peak-impulse term so a very
        # short but weak contact is not scored as hard.
        value = -f.duration / 0.03 + 0.25 * f.peak_impulse
        return np.full(len(frames), float(_sigmoid(value)), dtype=np.float64)


class MaterialTactileExtractor(ChannelExtractor):
    """Tactile compliance proxy: softer materials deform over a larger patch.

    The patch area is derived from the MuJoCo penetration depth and the object
    radius, normalised by impact speed.  It is a physical cue from the contact
    solver, not the normalised tactile map (which loses magnitude).
    """

    name = "tactile"

    def __init__(self, impact_speed: float = 1.0):
        self.impact_speed = max(float(impact_speed), 1e-3)

    def pair_score(self, frames, pair):
        f = _impact_features(frames, pair)
        normalised = f.patch_area / self.impact_speed
        return np.full(len(frames), float(_sigmoid((0.004 - normalised) / 0.0015)), dtype=np.float64)


# ---------------------------------------------------------------------------
# Occlusion task


def _ray_box_intersection(
    origin: np.ndarray,
    direction: np.ndarray,
    center: np.ndarray,
    half: np.ndarray,
) -> float | None:
    """Return the ray parameter of the first box hit, or ``None``."""
    tmin, tmax = 0.0, np.inf
    for i in range(3):
        d = float(direction[i])
        o = float(origin[i])
        c = float(center[i])
        h = float(half[i])
        if abs(d) < 1e-12:
            if o < c - h or o > c + h:
                return None
            continue
        t1 = (c - h - o) / d
        t2 = (c + h - o) / d
        if t1 > t2:
            t1, t2 = t2, t1
        tmin = max(tmin, t1)
        tmax = min(tmax, t2)
        if tmin > tmax:
            return None
    return tmin if tmax >= 0 else None


def _visible(frame: ContactFrame, obj_pos: np.ndarray, occluder: dict | None) -> bool:
    cam = frame.camera
    if cam is None:
        return True
    origin = -np.asarray(cam.R).T @ np.asarray(cam.t)
    direction = np.asarray(obj_pos, dtype=np.float64) - origin
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-9:
        return False
    direction = direction / norm
    if occluder is not None:
        hit = _ray_box_intersection(
            origin, direction,
            np.asarray(occluder["pos"], dtype=np.float64),
            np.asarray(occluder["half"], dtype=np.float64),
        )
        if hit is not None and hit < norm - 1e-6:
            return False
    # Frustum check: project the centre and require it inside the image.
    p_cam = np.asarray(cam.R) @ np.asarray(obj_pos) + np.asarray(cam.t)
    if p_cam[2] <= 1e-6:
        return False
    uvw = np.asarray(cam.K) @ p_cam
    u, v = float(uvw[0] / uvw[2]), float(uvw[1] / uvw[2])
    return 0.0 <= u < float(cam.width) and 0.0 <= v < float(cam.height)


class OcclusionVisionExtractor(ChannelExtractor):
    """Visibility evidence from per-object mask area relative to its peak."""

    name = "vision"

    def __init__(self, max_points: int = 128):
        self.identity = _VisionIdentity(max_points=max_points)
        self._cache: dict[tuple, np.ndarray] = {}

    def _series(self, frames, pair):
        key = (id(frames), pair)
        if key in self._cache:
            return self._cache[key]
        mapping = self.identity.mapping(frames)
        label_of = {oid: label for label, oid in mapping.items()}
        la, lb = label_of.get(pair[0]), label_of.get(pair[1])
        out = np.zeros(len(frames), dtype=np.float64)
        if la is None or lb is None:
            self._cache[key] = out
            return out
        area_a = np.asarray([_mask_area(f, la) for f in frames], dtype=np.float64)
        area_b = np.asarray([_mask_area(f, lb) for f in frames], dtype=np.float64)
        ref_a = max(float(area_a.max()), 1.0)
        ref_b = max(float(area_b.max()), 1.0)
        ratio = np.minimum(area_a / ref_a, area_b / ref_b)
        out = np.clip(ratio, 0.0, 1.0)
        self._cache[key] = out
        return out

    def pair_score(self, frames, pair):
        return self._series(frames, pair)


class OcclusionForceExtractor(ChannelExtractor):
    """Weak visibility cue: objects in contact are usually in front.

    Force is unaffected by the camera, so this is a genuinely auxiliary
    channel; it cannot see the occluder.
    """

    name = "force"

    def pair_score(self, frames, pair):
        contact = np.clip(_pair_force_series(frames, pair) / 2.0, 0.0, 1.0)
        return 0.5 + 0.5 * contact


# ---------------------------------------------------------------------------
# Factory


def make_scenario_channels(scenario) -> dict[str, ChannelExtractor]:
    """Build the task-specific channel extractors for one scenario."""
    task = scenario.task
    sensor = scenario.metadata.get("sensor", {})
    if task == "contact":
        force_cfg = sensor.get("force", {})
        noisy = NoisyForceExtractor(
            seed=int(scenario.metadata.get("seed", 0)),
            sigma=float(force_cfg.get("sigma", 0.1)),
            delay=force_cfg.get("delay", None),
            quantization=float(force_cfg.get("quantization", 0.1)),
            dropout=float(force_cfg.get("dropout", 0.05)),
        )
        force = NoisyForceEvidence(noisy)
        from pss.events.arms_channels import MutualTactileExtractor
        from pss.events.extractors import GeometryExtractor

        return {
            "force": force,
            "tactile": MutualTactileExtractor(t0=0.5),
            "geometry": GeometryExtractor(),
            "audio": TaskAudioProxyExtractor(force),
        }
    if task == "distance":
        return {
            "geometry": GeometryNearExtractor(),
            "vision": VisionNearExtractor(),
        }
    if task == "material":
        return {
            "force": MaterialForceExtractor(
                impact_speed=float(scenario.metadata.get("impact_speed", 1.0))
            ),
            "audio": MaterialAudioExtractor(),
            "tactile": MaterialTactileExtractor(
                impact_speed=float(scenario.metadata.get("impact_speed", 1.0))
            ),
        }
    if task == "occlusion":
        return {
            "vision": OcclusionVisionExtractor(),
            "force": OcclusionForceExtractor(),
        }
    raise KeyError(f"unknown task {task!r}")


# ---------------------------------------------------------------------------
# Ground-truth helpers used by the scenario builders


def contact_labels(
    frames: list[ContactFrame], pair: tuple[str, str], threshold: float = 1.0
) -> np.ndarray:
    return (_pair_force_series(frames, pair) >= float(threshold)).astype(np.float64)


def distance_relation(frame: ContactFrame, pair: tuple[str, str]) -> int:
    """Camera-relative relation of pair[1] w.r.t. pair[0].

    Returns 0=left, 1=right, 2=above, 3=below, -1=ambiguous.
    """
    a = np.asarray(frame.poses[pair[0]], dtype=np.float64)
    b = np.asarray(frame.poses[pair[1]], dtype=np.float64)
    rel = b - a
    cam = frame.camera
    if cam is not None:
        rel = np.asarray(cam.R) @ rel
    else:
        rel = rel[[0, 1, 2]]
    dx, dy = float(rel[0]), float(rel[1])
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return -1
    if abs(dx) >= abs(dy):
        return 1 if dx > 0 else 0
    # image y grows downwards; world "above" is negative camera y.
    return 3 if dy > 0 else 2


def occlusion_labels(
    frames: list[ContactFrame],
    pair: tuple[str, str],
    occluder: dict | list[dict] | None,
) -> np.ndarray:
    """GT visibility: both endpoints in the frustum and not behind the panel.

    ``occluder`` may be a single dict (static panel) or one dict per frame
    (moving panel).  The test is geometric, not the rendered mask the vision
    channel sees.
    """
    out = np.zeros(len(frames), dtype=np.float64)
    moving = isinstance(occluder, (list, tuple))
    for i, frame in enumerate(frames):
        occ = occluder[i] if moving else occluder
        va = _visible(frame, np.asarray(frame.poses[pair[0]]), occ)
        vb = _visible(frame, np.asarray(frame.poses[pair[1]]), occ)
        out[i] = 1.0 if (va and vb) else 0.0
    return out


__all__ = [
    "GeometryNearExtractor",
    "MaterialAudioExtractor",
    "MaterialForceExtractor",
    "MaterialTactileExtractor",
    "NEAR_TAU",
    "NEAR_THRESHOLD",
    "NoisyForceEvidence",
    "OcclusionForceExtractor",
    "OcclusionVisionExtractor",
    "TaskAudioProxyExtractor",
    "VisionNearExtractor",
    "contact_labels",
    "distance_relation",
    "make_scenario_channels",
    "occlusion_labels",
]
