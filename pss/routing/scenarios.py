"""MuJoCo task suite for the task-conditioned routing experiment.

Four tasks, one binary target each (the first-version reduction is deliberate):

- ``contact``   : object-object contact >= 1 N (event presence).
- ``distance``  : surface gap <= 6 cm (near); an auxiliary exact-4
                  left/right/above/below label is stored for near frames.
- ``material``  : hard material (hardness >= 0.65); only contact frames are
                  evaluated.  Contact stiffness is modulated by hardness, so
                  duration/peak carry a real physical difference.
- ``occlusion`` : both pair endpoints visible from the camera; GT visibility is
                  a ray/box test against the occluder, independent of the
                  rendered mask the vision channel uses.

Every scenario is split by seed (0,1=train, 2=cal, 3=test).  The suite is a
simulation proxy: no real sensors, no sim2real claim.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from pss.events.model import ContactFrame
from pss.events.scenarios import _capture, _radius_for
from pss.events.scenarios_grid import GridSpec, build_grid_scenario
from pss.scene.sim3d import _camera_from_rig
from pss.sim.scene import SceneConfig, build_scene
from pss.sim.sensors import SensorRig

from .channels import contact_labels, distance_relation, occlusion_labels
from .model import TaskScenario

SPLIT_BY_SEED: dict[int, str] = {
    0: "train", 1: "train", 2: "cal", 3: "test", 4: "test", 5: "test",
}
TRAIN_SEEDS: tuple[int, ...] = (0, 1)
CAL_SEED = 2
TEST_SEED = 3
SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4, 5)

NEAR_THRESHOLD = 0.06
DISTANCE_ANGLES_DEG: tuple[int, ...] = (0, 45, 90, 135, 180, 225, 270, 315)
DISTANCE_GAP_PROFILE: tuple[float, ...] = (0.20, 0.12, 0.08, 0.05, 0.02, 0.05, 0.12)

MATERIAL_HARDNESS: tuple[float, ...] = (0.20, 0.55, 0.90)
MATERIAL_DROP_HEIGHTS: tuple[float, ...] = (0.12, 0.28)

OCCLUSION_TRACKS: dict[str, tuple[float, ...]] = {
    # s is the position along the camera-target line (1.2 = behind the camera,
    # 0.2 = close to the targets).  The panel only occludes for intermediate s.
    "sweep": (1.2, 0.90, 0.65, 0.50, 0.35, 0.20, 0.50, 0.90, 1.2),
    "partial": (1.2, 0.70, 0.45, 0.30, 0.45, 0.70, 1.2),
    "clear": (1.2, 1.10, 1.05, 1.10, 1.2),
}

CONTACT_NOISE: tuple[dict, ...] = (
    {"sigma": 0.05, "dropout": 0.00, "delay": 0},
    {"sigma": 0.15, "dropout": 0.05, "delay": 1},
    {"sigma": 0.35, "dropout": 0.20, "delay": 2},
)
CONTACT_KINDS: tuple[str, ...] = ("drop", "collide", "near_miss")
CONTACT_MISMATCH: tuple[float, ...] = (0.0, 1.5)


@dataclass(frozen=True)
class SuiteConfig:
    width: int = 96
    height: int = 72
    contact_steps: int = 200
    contact_capture_every: int = 4
    distance_render: bool = True
    occlusion_render: bool = True
    material_steps: int = 120
    material_capture_every: int = 2
    contact_gt_threshold: float = 1.0


def _all_pairs(frame: ContactFrame) -> tuple[tuple[str, str], ...]:
    ids = sorted(frame.poses)
    return tuple((a, b) for i, a in enumerate(ids) for b in ids[i + 1 :])


def _contact_config(cfg: SuiteConfig, seed: int) -> object:
    from pss.events.bench_api import ContactConfig

    return ContactConfig(
        width=cfg.width,
        height=cfg.height,
        max_steps=cfg.contact_steps,
        capture_every=cfg.contact_capture_every,
        render=False,
        threshold=0.5,
        gt_threshold=cfg.contact_gt_threshold,
        min_duration=0.02,
        max_gap=0.05,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Contact


def build_contact_scenarios(cfg: SuiteConfig, seed: int) -> list[TaskScenario]:
    out: list[TaskScenario] = []
    base = _contact_config(cfg, seed)
    for ki, kind in enumerate(CONTACT_KINDS):
        for mi, mismatch in enumerate(CONTACT_MISMATCH):
            spec = GridSpec(
                kind=kind,
                n_objects=2,
                occlusion=False,
                geometry_mismatch=float(mismatch),
                seed=int(seed),
            )
            scenario = build_grid_scenario(spec, base)
            noise = dict(CONTACT_NOISE[(seed + ki) % len(CONTACT_NOISE)])
            noise["quantization"] = 0.1
            pairs = _all_pairs(scenario.frames[0])
            labels = {
                pair: contact_labels(
                    scenario.frames, pair, threshold=cfg.contact_gt_threshold
                )
                for pair in pairs
            }
            meta = dict(scenario.metadata)
            meta.update(
                {
                    "split": SPLIT_BY_SEED[seed],
                    "seed": int(seed),
                    "task": "contact",
                    "kind": kind,
                    "geometry_mismatch": float(mismatch),
                    "geometry_mismatch_m": float(mismatch) * 0.02,
                    "sensor": {
                        "force": noise,
                        "geometry": {"mismatch_m": float(mismatch) * 0.02},
                    },
                    "positive": f"contact >= {cfg.contact_gt_threshold:g} N",
                }
            )
            out.append(
                TaskScenario(
                    scenario_id=scenario.scenario_id,
                    task="contact",
                    frames=scenario.frames,
                    pairs=pairs,
                    labels=labels,
                    metadata=meta,
                )
            )
    return out


# ---------------------------------------------------------------------------
# Distance


def build_distance_scenarios(cfg: SuiteConfig, seed: int) -> list[TaskScenario]:
    out: list[TaskScenario] = []
    for angle_deg in DISTANCE_ANGLES_DEG:
        scene = build_scene(
            SceneConfig(
                n_objects=2,
                seed=int(seed) + 17 * (angle_deg // 45),
                width=cfg.width,
                height=cfg.height,
                bins=0,
                settle_steps=10,
            ),
            categories=["box", "ball"],
            instance_indices=[0, 0],
        )
        rig = SensorRig(scene, cfg.width, cfg.height)
        a, b = scene.objects[0], scene.objects[1]
        ra = _radius_for(a.geom_type, a.size)
        rb = _radius_for(b.geom_type, b.size)
        angle = math.radians(float(angle_deg))
        frames: list[ContactFrame] = []
        for k, gap in enumerate(DISTANCE_GAP_PROFILE):
            centre = ra + rb + float(gap)
            scene.set_object_pose(0, [0.0, 0.0, a.rest_height + 0.002])
            scene.set_object_pose(
                1,
                [centre * math.cos(angle), centre * math.sin(angle), b.rest_height + 0.002],
            )
            scene.forward()
            frame = _capture(
                scene,
                rig,
                f"distance_s{seed}_a{angle_deg}",
                t=0.01 * k,
                render=cfg.distance_render,
            )
            frames.append(frame)
        pair = tuple(sorted((a.instance_id, b.instance_id)))
        labels = np.zeros(len(frames), dtype=np.float64)
        relations = np.full(len(frames), -1, dtype=np.int64)
        for i, frame in enumerate(frames):
            pa = np.asarray(frame.poses[pair[0]], dtype=np.float64)
            pb = np.asarray(frame.poses[pair[1]], dtype=np.float64)
            gap = float(np.linalg.norm(pb - pa) - ra - rb)
            near = gap <= NEAR_THRESHOLD
            labels[i] = 1.0 if near else 0.0
            if near:
                relations[i] = distance_relation(frame, pair)
        rig.close()
        out.append(
            TaskScenario(
                scenario_id=f"distance_s{seed}_a{angle_deg}",
                task="distance",
                frames=frames,
                pairs=(pair,),
                labels={pair: labels},
                relations={pair: relations},
                metadata={
                    "split": SPLIT_BY_SEED[seed],
                    "seed": int(seed),
                    "task": "distance",
                    "angle_deg": float(angle_deg),
                    "radii_m": [float(ra), float(rb)],
                    "near_threshold_m": NEAR_THRESHOLD,
                    "gap_profile_m": list(DISTANCE_GAP_PROFILE),
                    "sensor": {"geometry": {"mismatch_m": 0.0}, "vision": {"occluded": False}},
                    "positive": "surface gap <= 0.06 m",
                },
            )
        )
    return out


# ---------------------------------------------------------------------------
# Material


def _set_contact_stiffness(scene, hardness: float) -> None:
    """Make softer materials contact longer and with a lower peak.

    MuJoCo does not model material hardness natively.  We encode it in the
    contact ``solref`` time constant (0.005 s hard .. 0.030 s soft) and leave
    the rest of the physics unchanged.  This is a proxy for compliance, stated
    as such in the report.
    """
    timeconst = float(0.005 + 0.025 * (1.0 - float(hardness)))
    for obj in scene.objects:
        gid = int(scene.model.geom(obj.geom_name).id)
        scene.model.geom_solref[gid] = np.array([timeconst, 1.0], dtype=np.float64)
        scene.model.geom_solimp[gid] = np.array([0.9, 0.95, 0.001, 0.5, 2.0], dtype=np.float64)


def build_material_scenarios(cfg: SuiteConfig, seed: int) -> list[TaskScenario]:
    out: list[TaskScenario] = []
    for hi, hardness in enumerate(MATERIAL_HARDNESS):
        for di, drop_height in enumerate(MATERIAL_DROP_HEIGHTS):
            scene = build_scene(
                SceneConfig(
                    n_objects=2,
                    seed=int(seed) + 11 * hi + 3 * di,
                    width=cfg.width,
                    height=cfg.height,
                    bins=0,
                    settle_steps=5,
                ),
                categories=["box", "ball"],
                instance_indices=[0, 0],
            )
            _set_contact_stiffness(scene, hardness)
            target, mover = scene.objects[0], scene.objects[1]
            scene.set_object_pose(0, [0.0, 0.0, target.rest_height + 0.002])
            scene.set_object_pose(
                1, [0.0, 0.0, mover.rest_height + 0.002 + float(drop_height)]
            )
            scene.forward()
            rig = SensorRig(scene, cfg.width, cfg.height)
            frames: list[ContactFrame] = []
            dt = float(scene.model.opt.timestep)
            every = max(1, int(cfg.material_capture_every))
            for i in range(int(cfg.material_steps)):
                scene.step(every)
                frames.append(
                    _capture(
                        scene,
                        rig,
                        f"material_s{seed}_h{hardness:g}_d{drop_height:g}",
                        t=(i + 1) * every * dt,
                        render=False,
                    )
                )
            rig.close()
            pair = tuple(sorted((target.instance_id, mover.instance_id)))
            force = np.asarray(
                [
                    max(
                        [
                            float(c.get("normal_force", 0.0))
                            for c in f.contacts
                            if tuple(
                                sorted(
                                    (str(c.get("instance1")), str(c.get("instance2")))
                                )
                            )
                            == pair
                        ]
                        or [0.0]
                    )
                    for f in frames
                ],
                dtype=np.float64,
            )
            hard_label = 1.0 if hardness >= 0.65 else 0.0
            labels = np.full(len(frames), np.nan, dtype=np.float64)
            active = force >= cfg.contact_gt_threshold
            labels[active] = hard_label
            impact_speed = float(math.sqrt(2.0 * 9.81 * float(drop_height)))
            out.append(
                TaskScenario(
                    scenario_id=f"material_s{seed}_h{hardness:g}_d{drop_height:g}",
                    task="material",
                    frames=frames,
                    pairs=(pair,),
                    labels={pair: labels},
                    metadata={
                        "split": SPLIT_BY_SEED[seed],
                        "seed": int(seed),
                        "task": "material",
                        "hardness": float(hardness),
                        "hard_label": float(hard_label),
                        "drop_height_m": float(drop_height),
                        "impact_speed": impact_speed,
                        "contact_frames": int(active.sum()),
                        "sensor": {"force": {"sigma": 0.05, "dropout": 0.0, "delay": 0}},
                        "positive": "hardness >= 0.65",
                    },
                )
            )
    return out


# ---------------------------------------------------------------------------
# Occlusion


def build_occlusion_scenarios(cfg: SuiteConfig, seed: int) -> list[TaskScenario]:
    out: list[TaskScenario] = []
    for ti, (track_name, track) in enumerate(OCCLUSION_TRACKS.items()):
        scene = build_scene(
            SceneConfig(
                n_objects=2,
                seed=int(seed) + 23 * ti,
                width=cfg.width,
                height=cfg.height,
                bins=0,
                settle_steps=5,
                occlusion=True,
            ),
            categories=["box", "ball"],
            instance_indices=[0, 0],
            occlusion=True,
        )
        rig = SensorRig(scene, cfg.width, cfg.height)
        a, b = scene.objects[0], scene.objects[1]
        scene.set_object_pose(0, [-0.06, 0.0, a.rest_height + 0.002])
        scene.set_object_pose(1, [0.06, 0.03, b.rest_height + 0.002])
        scene.forward()
        base_cam = _camera_from_rig(rig)
        cam_origin = -np.asarray(base_cam.R).T @ np.asarray(base_cam.t)
        target_centre = 0.5 * (
            np.asarray(scene.get_object_pose(0)[0]) + np.asarray(scene.get_object_pose(1)[0])
        )
        half = np.array([0.02, 0.25, 0.15], dtype=np.float64)
        scene.set_occluder_size(tuple(half))
        frames: list[ContactFrame] = []
        occluders: list[dict] = []
        for k, s in enumerate(track):
            pos = target_centre + float(s) * (cam_origin - target_centre)
            scene.set_occluder_pose(pos)
            frame = _capture(
                scene,
                rig,
                f"occlusion_s{seed}_{track_name}",
                t=0.02 * k,
                render=cfg.occlusion_render,
            )
            frames.append(frame)
            occluders.append({"pos": np.asarray(pos, dtype=np.float64), "half": half.copy()})
        pair = tuple(sorted((a.instance_id, b.instance_id)))
        labels = occlusion_labels(frames, pair, occluders)
        rig.close()
        out.append(
            TaskScenario(
                scenario_id=f"occlusion_s{seed}_{track_name}",
                task="occlusion",
                frames=frames,
                pairs=(pair,),
                labels={pair: labels},
                metadata={
                    "split": SPLIT_BY_SEED[seed],
                    "seed": int(seed),
                    "task": "occlusion",
                    "track": track_name,
                    "occluder_track": [
                        {"pos": [float(v) for v in o["pos"]], "half": [float(v) for v in o["half"]]}
                        for o in occluders
                    ],
                    "sensor": {"vision": {"occlusion": True}, "force": {"occlusion": True}},
                    "positive": "both endpoints visible",
                },
            )
        )
    return out


# ---------------------------------------------------------------------------
# Suite


BUILDERS = {
    "contact": build_contact_scenarios,
    "distance": build_distance_scenarios,
    "material": build_material_scenarios,
    "occlusion": build_occlusion_scenarios,
}


def build_task_scenarios(task: str, cfg: SuiteConfig, seeds: tuple[int, ...] = SEEDS) -> list[TaskScenario]:
    if task not in BUILDERS:
        raise KeyError(f"unknown task {task!r}; known: {sorted(BUILDERS)}")
    out: list[TaskScenario] = []
    for seed in seeds:
        out.extend(BUILDERS[task](cfg, int(seed)))
    return out


def build_suite(cfg: SuiteConfig | None = None, seeds: tuple[int, ...] = SEEDS) -> dict[str, list[TaskScenario]]:
    cfg = cfg or SuiteConfig()
    return {task: build_task_scenarios(task, cfg, seeds) for task in BUILDERS}


__all__ = [
    "BUILDERS",
    "CAL_SEED",
    "CONTACT_KINDS",
    "CONTACT_MISMATCH",
    "CONTACT_NOISE",
    "DISTANCE_ANGLES_DEG",
    "DISTANCE_GAP_PROFILE",
    "MATERIAL_DROP_HEIGHTS",
    "MATERIAL_HARDNESS",
    "NEAR_THRESHOLD",
    "OCCLUSION_TRACKS",
    "SEEDS",
    "SPLIT_BY_SEED",
    "SuiteConfig",
    "TEST_SEED",
    "TRAIN_SEEDS",
    "build_contact_scenarios",
    "build_distance_scenarios",
    "build_material_scenarios",
    "build_occlusion_scenarios",
    "build_suite",
    "build_task_scenarios",
]
