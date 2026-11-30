"""S5: PSS-in-the-loop fault recovery on Isaac (dev).

Same pick-and-place task as ``run_s4_pss.py``, but one of the ten design faults
is injected and PSS must re-observe, update facts, re-plan and retry.  Recovery
is ``1`` when the GT cup ends in the bin after the injection.

The main table is ``base_fixed``; ``base_disturb`` / ``path_blocked`` are
event-only by design and are logged as such.  This is PSS recovery, not the
scripted baseline in ``scorecards/S5.md``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

FAULTS = (
    "occlusion_insert",
    "object_relocate",
    "object_remove",
    "grasp_slip",
    "camera_dropout",
    "lighting_shock",
    "twin_swap",
    "joint_limit",
    "base_disturb",
    "path_blocked",
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="specs/s4_pss_pick_place.yaml")
    parser.add_argument("--fault", required=True, choices=FAULTS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--variant", default="full")
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--out", default=None)
    parser.add_argument("--bundle-root", default="bundles/dev")
    args = parser.parse_args()
    if args.out is None:
        args.out = f"scorecards/s5_pss/{args.fault}_{args.variant}_seed{args.seed}.json"
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

    from isaacsim import SimulationApp

    from pss.isaac.launch import launch_config

    app = SimulationApp(launch_config())
    try:
        return _run(app, args)
    except BaseException:
        import traceback

        Path(r"D:\isaac\s5_pss_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        # app.close() can spin for minutes on some PhysX teardown paths; the
        # report is already on disk, so allow a fast exit for batch runs.
        if os.environ.get("PSS_FAST_EXIT") == "1":
            os._exit(0)
        try:
            app.close()
        except Exception:
            pass


def _fault_params(kind: str) -> dict:
    if kind == "object_relocate":
        return {"target": "cup_01", "pose": [0.18, -0.02, 0.79]}
    if kind == "object_remove":
        return {"target": "cup_01"}
    if kind == "twin_swap":
        return {"targets": ["cup_01", "bin_a"]}
    if kind == "joint_limit":
        return {"command": 3.0}
    if kind == "lighting_shock":
        return {"intensity": 2500.0}
    if kind == "occlusion_insert":
        return {"occluder": "fault_board", "pose": [0.0, 0.0, 0.90, 1, 0, 0, 0]}
    return {}


def _observations(stage, assets):
    from pss.isaac.runner import _world_pose
    from pss.memory.perception import Observation

    observations = []
    for aid, inst in assets.items():
        pose = _world_pose(stage, f"/World/Assets/{aid}") or [0, 0, 0, 1, 0, 0, 0]
        observations.append(
            Observation(
                gt_id=aid,
                pos=np.asarray(pose[0:3], dtype=float),
                quat=np.asarray(pose[3:7], dtype=float),
                appearance=np.zeros(4),
                raw={"vision": np.zeros(4), "geometry": np.zeros(4), "tactile": np.zeros(4)},
                confidence=1.0,
                category=str(inst["class"]),
                frame=0,
            )
        )
    return observations


def _run(app, args) -> int:
    import omni.usd
    from isaacsim.core.api import SimulationContext
    from isaacsim.core.prims import Articulation

    from pss.isaac.faults import FaultInjector
    from pss.isaac.runner import _world_pose
    from pss.isaac.scene_builder import build_scene
    from pss.isaac.skills import SkillExecutor
    from pss.runtime.operators import VersionedOperatorLibrary
    from pss.runtime.runtime import RuntimePlanner
    from pss.runtime.state import Goal
    from pss.runtime.variants import build_runtime
    from pss.spec import load_spec
    from pss.world_model.actions import Operator

    spec = load_spec(args.spec)
    spec_hash = spec.sha256
    bundle_dir = (
        Path(args.bundle_root)
        / spec.id.rsplit("_v", 1)[0]
        / spec.short_hash
        / args.variant
        / args.fault
        / f"seed{args.seed}"
    )
    build = build_scene(spec)
    context = omni.usd.get_context()
    context.open_stage(str(Path(build["cache_dir"]) / build["usd"]))
    stage = context.get_stage()
    rng = np.random.default_rng(args.seed)
    for inst in spec.assets:
        pose = list(inst.get("pose", [0.0, 0.0, 0.0, 1, 0, 0, 0]))
        pose[0] += float(rng.uniform(-0.015, 0.015))
        pose[1] += float(rng.uniform(-0.015, 0.015))
        from pss.isaac.runner import _set_asset_translate

        _set_asset_translate(stage, f"/World/Assets/{inst['id']}", pose[:3])
    sim = SimulationContext(
        physics_dt=float(spec.physics["dt"]),
        rendering_dt=float(spec.physics["dt"]),
        physics_prim_path="/World/PhysicsScene",
    )
    sim.play()
    articulation = Articulation("/World/Robot")
    articulation.initialize()
    executor = SkillExecutor(
        articulation,
        base_position=tuple(float(v) for v in spec.robot["pose"][:3]),
        base_orientation=tuple(float(v) for v in spec.robot["pose"][3:7]),
    )
    executor.home(sim, 40)
    assets = {str(a["id"]): a for a in spec.assets}
    injector = FaultInjector(stage, assets, executor)
    runtime = build_runtime(args.variant, tier="frozen_real")

    gt_rows: list[dict] = []
    obs_rows: list[dict] = []
    events: list[dict] = []
    actions: list[dict] = []

    def snapshot(step: int) -> None:
        from pss.isaac.runner import _asset_contacts, _bbox

        poses = {
            aid: _world_pose(stage, f"/World/Assets/{aid}") or [0, 0, 0, 1, 0, 0, 0]
            for aid in assets
        }
        contacts = _asset_contacts(poses, assets, table_top=0.77)
        for aid, inst in assets.items():
            bmin, bmax, bflat = _bbox(poses[aid], inst.get("size_m", [0.04, 0.04, 0.04]))
            gt_rows.append(
                {
                    "physics_step": step,
                    "t_s": step * float(spec.physics["dt"]),
                    "instance_id": aid,
                    "class": str(inst["class"]),
                    "twin_group": inst.get("twin_group"),
                    "pose_xyz": poses[aid][0:3],
                    "pose_quat": poses[aid][3:7],
                    "bbox_min": bmin,
                    "bbox_max": bmax,
                    "bbox_3d": bflat,
                    "visibility_ratio": 1.0,
                    "occluded_by": [],
                    "occluder_of": [],
                    "contact_points": list(contacts[aid]["contact_points"]),
                    "net_force_n": float(contacts[aid]["net_force_n"]),
                    "in_contact_with": list(contacts[aid]["in_contact_with"]),
                    "grasped_by": "g1" if aid in executor.carried else None,
                    "q": [],
                    "qd": [],
                    "tau": [],
                    "relations": [],
                }
            )
        obs_rows.append(
            {
                "step": step,
                "t_s": step * float(spec.physics["dt"]),
                "camera": str(spec.cameras[0]["name"]),
                "image_ref": None,
                "depth_ref": None,
                "robot_q": None,
                "ee_pose": None,
                "camera_pose": [float(v) for v in spec.cameras[0]["pose"]],
            }
        )

    def ingest(frames: int, steps_per_frame: int = 12) -> None:
        for frame in range(frames):
            runtime.ingest(_observations(stage, assets), frame)
            for _ in range(steps_per_frame):
                executor._step(sim)
            snapshot(executor.steps)

    def select():
        tracks = list(runtime.entities.graph.tracks.values())
        cups = [t for t in tracks if t.category == "cup"]
        bins = [t for t in tracks if t.category == "bin"]
        return (cups[0] if cups else None), (bins[0] if bins else None)

    def nearest_asset(class_name: str, pos):
        best = None
        best_dist = 1e9
        for aid, inst in assets.items():
            if str(inst["class"]) != class_name:
                continue
            world = _world_pose(stage, f"/World/Assets/{aid}") or [0, 0, 0]
            distance = float(np.linalg.norm(np.asarray(world[0:3]) - np.asarray(pos[0:3])))
            if distance < best_dist:
                best, best_dist = aid, distance
        return f"/World/Assets/{best}" if best else None

    def execute_once(cup, bin_track, *, inject_slip: bool) -> tuple[bool, list[dict]]:
        cup_prim = nearest_asset("cup", cup.pos)
        bin_prim = nearest_asset("bin", bin_track.pos)
        if cup_prim is None or bin_prim is None:
            return False, []
        runtime.assert_fact(cup.id, "on", "table", source="perception")
        goal = Goal(
            id="g_pick_place",
            facts=frozenset({(cup.id, "in", bin_track.id)}),
            description="put the cup in the bin",
        )
        runtime.set_goal(goal)
        library = VersionedOperatorLibrary(
            [
                Operator(
                    "pick",
                    frozenset({(cup.id, "on", "table")}),
                    frozenset({(cup.id, "held")}),
                    frozenset({(cup.id, "on", "table")}),
                ),
                Operator(
                    "place",
                    frozenset({(cup.id, "held")}),
                    frozenset({(cup.id, "in", bin_track.id)}),
                    frozenset({(cup.id, "held")}),
                ),
            ]
        )
        runtime.planner = RuntimePlanner(library)
        try:
            plan = runtime.plan(goal.id)
        except Exception as exc:
            return False, [{"skill": "plan", "status": "failed", "detail": str(exc)}]

        rows: list[dict] = []
        for action_name in plan.actions:
            if action_name == "pick":
                target = np.asarray(cup.pos[:3]) + np.array([0.0, 0.0, 0.02])
                reach = executor.reach(target, sim)
                rows.append({"skill": "reach", "status": reach.status, "detail": reach.detail})
                if reach.status != "ok":
                    return False, rows
                grasp = executor.grasp(cup_prim, sim)
                rows.append({"skill": "grasp", "status": grasp.status, "detail": grasp.detail})
                if inject_slip:
                    detail = injector.inject("grasp_slip", {"target": "cup_01"})
                    events.append(
                        {
                            "t_s": executor.steps * float(spec.physics["dt"]),
                            "kind": "fault_injected",
                            "source": "fault_engine",
                            "detail_json": json.dumps(detail),
                        }
                    )
                if grasp.status != "ok":
                    return False, rows
            elif action_name == "place":
                target = np.asarray(bin_track.pos[:3]) + np.array([0.0, 0.0, 0.08])
                place = executor.place(target, cup_prim, sim)
                rows.append({"skill": "place", "status": place.status, "detail": place.detail})
                if place.status != "ok":
                    return False, rows
            else:
                rows.append({"skill": action_name, "status": "unsupported", "detail": ""})
                return False, rows
        for _ in range(60):
            executor._step(sim)
        snapshot(executor.steps)
        cup_pos = _world_pose(stage, cup_prim) or [0, 0, 0, 1, 0, 0, 0]
        bin_pos = _world_pose(stage, bin_prim) or [0, 0, 0, 1, 0, 0, 0]
        success = bool(
            abs(cup_pos[0] - bin_pos[0]) < 0.09
            and abs(cup_pos[1] - bin_pos[1]) < 0.09
            and 0.75 < cup_pos[2] < 0.90
        )
        return success, rows

    # Warm-up: PSS builds entity tracks.
    ingest(12)

    # Inject the fault once (grasp_slip is injected inside the first attempt).
    if args.fault != "grasp_slip":
        detail = injector.inject(args.fault, _fault_params(args.fault))
        events.append(
            {
                "t_s": executor.steps * float(spec.physics["dt"]),
                "kind": "fault_injected",
                "source": "fault_engine",
                "detail_json": json.dumps(detail),
            }
        )
        for _ in range(5):
            executor._step(sim)

    wall_start = time.time()
    recovered = False
    attempts_used = 0
    for attempt in range(args.attempts):
        attempts_used = attempt + 1
        if attempt > 0:
            executor.home(sim, 20)
        ingest(4)
        cup, bin_track = select()
        if cup is None or bin_track is None:
            actions.append(
                {
                    "skill": "select",
                    "status": "failed",
                    "detail": f"attempt {attempt}: cup={cup} bin={bin_track}",
                }
            )
            continue
        success, rows = execute_once(
            cup, bin_track, inject_slip=(args.fault == "grasp_slip" and attempt == 0)
        )
        actions.extend(rows)
        if success:
            recovered = True
            break

    success = recovered
    report = {
        "spec": spec.id,
        "fault": args.fault,
        "seed": args.seed,
        "variant": args.variant,
        "attempts": attempts_used,
        "recovery": bool(recovered),
        "task_success": bool(success),
        "actions": actions,
        "steps": executor.steps,
        "wall_s": round(time.time() - wall_start, 2),
    }

    from pss.isaac.bundle import write_bundle
    from pss.isaac.runner import _git_commit, _gpu_info, _source_provenance

    gpu = _gpu_info()
    write_bundle(
        bundle_dir,
        episode_id=f"s5_pss__{args.fault}__{args.variant}__seed{args.seed}",
        spec_id=spec.id,
        spec_hash=spec_hash,
        device_class="dev",
        seed=args.seed,
        stack={
            "isaac_sim": "5.1.0.0",
            "isaac_lab": "not_used",
            "physx": "107.3.26",
            "gpu": f"{gpu['name']} {gpu['memory']}",
            "driver": gpu["driver"],
            **_source_provenance(),
            "detector": {"name": "oracle_gt", "sha256": None},
        },
        tables={"actions": actions, "events": events, "gt": gt_rows, "obs_frames": obs_rows},
        variant=args.variant,
        detector_tier="oracle",
        outcome={"task_success": bool(success), "steps": executor.steps, "wall_s": None},
        faults_injected=sum(1 for e in events if e.get("kind") == "fault_injected"),
    )
    report.update(
        {
            "spec_hash": spec_hash,
            "device_class": "dev",
            "bundle": str(bundle_dir),
        }
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    sim.stop()
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
