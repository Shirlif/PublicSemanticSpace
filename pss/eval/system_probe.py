"""Controlled system probe: five architecture dimensions on one episode set.

The default system scorecard used to stitch together artefacts produced by
different protocols.  This probe replaces that with a single, self-contained
measurement: for every seed it runs the *same* synthetic 60-frame episode (six
objects, two of them occluded and moved during frames 20--34, noisy poses and
confidences) and measures all five architecture dimensions on it:

1. entity persistence   -- ``pss.metrics.entity`` over a gt/pred trace
2. relation composition -- probe-local exact geometry for GT, the runtime's
                           ``state.relations`` for predictions
3. memory editability   -- facts attached to the entity that carried an object
                           before occlusion, then edit / old-fact query / bad
                           write + rollback after re-entry; the same procedure
                           runs under ``full`` and the ``no_memory`` ablation
                           and the reported values are the paired gaps
4. plan executability   -- ``world_model`` operators on A* (ID and an OOD suite
                           of >=3 solvable + >=2 unsolvable layouts; solvability
                           is ground-truth connectivity, not the planner), plus
                           one injected execution failure and a replan
5. trust / audit        -- ``UncertaintyService`` decisions, conflict F1 and
                           audit completeness

Every metric is reported as ``mean +/- std`` over seeds, with ``n`` and a
``source`` naming both the result location and the code path.

The probe intentionally imports the *stable* metric implementations in
``pss/metrics/``; it never imports the frozen ``pss/eval/metrics`` package and
never reads ``scorecards/``.

Usage::

    python -m pss.eval.system_probe --seeds 0 1 2 --out eval/results/system_probe
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from pss.eval.manifest import write_manifest
from pss.memory.perception import Observation
from pss.metrics.entity import compute_entity_metrics
from pss.metrics.relation import consistency_violations, per_predicate_prf
from pss.reasoning.planner import AStarPlanner
from pss.runtime.services import UncertaintyService
from pss.runtime.state import CognitiveState, Entity, Goal, Relation
from pss.runtime.variants import build_runtime
from pss.world_model.actions import Operator, OperatorLibrary

SCHEMA = "pss_system_probe_v1"
PROBE_NAME = "probe.json"
PROBE_MD = "probe.md"
DEFAULT_SEEDS = (0, 1, 2)

REPO_ROOT = Path(__file__).resolve().parents[2]

# ── protocol constants ──────────────────────────────────────────────────────
FRAMES = 60
N_OBJECTS = 6
OCCLUDED = (0, 1)
OCCLUSION_START = 20
OCCLUSION_END = 34  # inclusive
MARGIN = 0.02
TRAIN_REGION = {"x": [-0.5, 0.5], "y": [-0.4, 0.4]}
PREDICATES = ("left_of", "right_of", "in_front_of", "behind")
RELATION_TYPES = ("symbolic",)

FROZEN_PATHS = (
    "pss/eval/metrics/",
    "pss/eval/suite/",
    "pss/eval/seedset.py",
    "pss/eval/task_routing_preregistration.py",
    "pss/runtime/",
    "tests/test_*contract*.py",
)
READ_ONLY_METRICS = (
    "pss/metrics/entity.py",
    "pss/metrics/relation.py",
)
CLAIM_SCOPE = "mechanism measurement on a controlled probe; not a SOTA claim"

_ID_POSITIONS = (
    (-0.35, -0.25),
    (0.00, -0.25),
    (0.35, -0.25),
    (-0.35, 0.25),
    (0.00, 0.25),
    (0.35, 0.25),
)
_OOD_POSITIONS = (
    (0.90, -0.30),
    (1.25, -0.30),
    (1.60, -0.30),
    (0.90, 0.30),
    (1.25, 0.30),
    (1.60, 0.30),
)
_CATEGORIES = ("cube", "cube", "cylinder", "sphere", "sphere", "cylinder")

GRID_REGIONS = ("r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8")
GRID_EDGES = (
    ("r0", "r1"), ("r1", "r2"),
    ("r3", "r4"), ("r4", "r5"),
    ("r6", "r7"), ("r7", "r8"),
    ("r0", "r3"), ("r3", "r6"),
    ("r1", "r4"), ("r4", "r7"),
    ("r2", "r5"), ("r5", "r8"),
)
PLAN_START = "r0"
PLAN_GOAL = "r8"

# Held-out OOD layouts.  Every seed evaluates one solvable and one unsolvable
# layout, so both ``ood_solvable_success`` and ``unsolvable_detected`` always
# have a case.  Solvability is *not* read off the planner: it is a
# ground-truth connectivity property of the layout (obstacles + edges), checked
# with ``_reachable`` below.  The solvable layouts differ in shortest-path
# length, and success is scored against a fixed action horizon, so the metric
# takes both values across seeds instead of being saturated at 1.0.
OOD_HORIZON = 5

OOD_SOLVABLE_LAYOUTS = (
    {
        "name": "detour_r4",
        "obstacles": frozenset({"r4"}),
        # Shortest path r0-r1-r2-r5-r8 (4 actions) -> within the horizon.
        "edges": GRID_EDGES,
    },
    {
        "name": "wall_r2_r5",
        "obstacles": frozenset({"r2", "r5"}),
        # Shortest path r0-r1-r4-r7-r8 (4 actions) -> within the horizon.
        "edges": GRID_EDGES,
    },
    {
        "name": "corridor_long",
        "obstacles": frozenset(),
        # Only route r0-r3-r4-r1-r2-r5-r8 (6 actions) -> beyond the horizon.
        "edges": (
            ("r0", "r3"),
            ("r3", "r4"),
            ("r4", "r1"),
            ("r1", "r2"),
            ("r2", "r5"),
            ("r5", "r8"),
        ),
    },
)

OOD_UNSOLVABLE_LAYOUTS = (
    {
        "name": "isolate_start",
        "obstacles": frozenset({"r1", "r3"}),
        "edges": GRID_EDGES,
    },
    {
        "name": "top_wall",
        "obstacles": frozenset({"r3", "r4", "r5"}),
        "edges": GRID_EDGES,
    },
    {
        "name": "cut_goal",
        "obstacles": frozenset({"r5", "r7"}),
        "edges": GRID_EDGES,
    },
)

OOD_LAYOUTS = OOD_SOLVABLE_LAYOUTS + OOD_UNSOLVABLE_LAYOUTS

# Small held-out set of execution environments for the recovery check.  The
# corridor has no alternate route, so blocking the failed move's destination
# genuinely disconnects the robot; the open grid and the r4 detour recover.
RECOVERY_LAYOUTS = (
    {"name": "open", "obstacles": frozenset(), "edges": GRID_EDGES},
    {
        "name": "corridor",
        "obstacles": frozenset(),
        "edges": (
            ("r0", "r1"),
            ("r1", "r2"),
            ("r2", "r5"),
            ("r5", "r8"),
        ),
    },
    {"name": "detour_r4", "obstacles": frozenset({"r4"}), "edges": GRID_EDGES},
)


# ── small helpers ───────────────────────────────────────────────────────────


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-12 else vector


def _identity_quat() -> np.ndarray:
    return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _axis_triples(positions: dict[str, np.ndarray]) -> set[tuple[str, str, str]]:
    """Probe-local exact geometry; emits ``left_of`` / ``in_front_of`` pairs.

    This is deliberately independent of ``pss.reasoning.relations`` so the GT
    side cannot inherit whatever error the prediction path has.
    """
    triples: set[tuple[str, str, str]] = set()
    ids = sorted(positions)
    for i, a in enumerate(ids):
        pa = np.asarray(positions[a], dtype=float)
        for b in ids[i + 1 :]:
            pb = np.asarray(positions[b], dtype=float)
            dx = float(pb[0] - pa[0])
            dy = float(pb[1] - pa[1])
            if dx < -MARGIN:
                triples.add((a, "left_of", b))
                triples.add((b, "right_of", a))
            elif dx > MARGIN:
                triples.add((a, "right_of", b))
                triples.add((b, "left_of", a))
            if dy > MARGIN:
                triples.add((a, "in_front_of", b))
                triples.add((b, "behind", a))
            elif dy < -MARGIN:
                triples.add((a, "behind", b))
                triples.add((b, "in_front_of", a))
    return triples


@dataclass
class _Record:
    """Structural stand-in for ``RelationRecord`` (runtime consumes it)."""

    subject: str
    predicate: str
    object: str
    confidence: float = 1.0
    source: str = "probe_geometry"
    frame: str = "world"


def _records_from_positions(instances: dict[str, dict]) -> list[_Record]:
    records: list[_Record] = []
    by_id = {key: np.asarray(value["pos"], dtype=float) for key, value in instances.items()}
    for subject, predicate, obj in _axis_triples(by_id):
        records.append(_Record(subject=subject, predicate=predicate, object=obj))
    return records


# ── scene generation ────────────────────────────────────────────────────────


def _base_positions(placement: str) -> tuple[tuple[float, float], ...]:
    return _OOD_POSITIONS if placement == "ood" else _ID_POSITIONS


def _build_scene(seed: int, placement: str) -> dict[str, Any]:
    """Return per-frame GT poses, identities and appearances for one episode.

    Objects :data:`OCCLUDED` disappear during ``OCCLUSION_START..OCCLUSION_END``
    and move to a new position while hidden; their GT identity is known for
    every frame.

    Detection difficulty is seed-dependent on purpose: the appearance
    separation, appearance noise, an observed-dimension mask (sensor
    subsampling) and the pose noise are all drawn from the seed.  A single
    fixed appearance per object would make association close to oracle and
    hide the real tracker behaviour.
    """
    rng = np.random.default_rng(seed)
    ids = [f"obj_{i:03d}" for i in range(N_OBJECTS)]
    bases = _base_positions(placement)

    common = rng.normal(size=8)
    separation = float(rng.uniform(0.15, 0.60))
    observed_dims = np.zeros(8, dtype=bool)
    observed_dims[rng.choice(8, size=4, replace=False)] = True
    appearances: dict[str, np.ndarray] = {}
    for index, gid in enumerate(ids):
        if index == 1:
            # The two occluded objects are deliberate look-alikes.  On
            # reappearance their identity is genuinely ambiguous, so the
            # tracker's re-identification (not pose gating) decides the
            # assignment.  Per-frame noise still differs, so the outcome is
            # seed-dependent rather than fixed.
            appearances[gid] = appearances[ids[0]].copy()
            continue
        base = common + separation * rng.normal(size=8)
        base = np.where(observed_dims, base, 0.0)
        appearances[gid] = _unit(base)
    appearance_noise = float(rng.uniform(0.04, 0.20))
    pose_noise = float(rng.uniform(0.008, 0.026))
    low_confidence_period = int(rng.integers(7, 15))

    deltas = {
        # Larger than the realistic gate (0.25) so reappearance must be solved
        # by re-identification, not by pose association.
        "obj_000": np.array([0.55, 0.30, 0.0]),
        "obj_001": np.array([-0.45, 0.38, 0.0]),
    }
    gt_frames: list[dict[str, np.ndarray]] = []
    for frame in range(FRAMES):
        poses: dict[str, np.ndarray] = {}
        for i, gid in enumerate(ids):
            x, y = bases[i]
            pos = np.array([x, y, 0.0], dtype=float)
            if gid in deltas and frame >= OCCLUSION_START:
                progress = min(
                    1.0,
                    float(frame - OCCLUSION_START + 1)
                    / float(OCCLUSION_END - OCCLUSION_START + 1),
                )
                pos = pos + deltas[gid] * progress
            poses[gid] = pos
        gt_frames.append(poses)
    return {
        "seed": int(seed),
        "placement": placement,
        "ids": ids,
        "categories": dict(zip(ids, _CATEGORIES)),
        "appearances": appearances,
        "observed_dims": observed_dims,
        "appearance_noise": appearance_noise,
        "pose_noise": pose_noise,
        "low_confidence_period": low_confidence_period,
        "gt_frames": gt_frames,
    }


def _observations(scene: dict[str, Any], frame: int, rng) -> list[Observation]:
    observations: list[Observation] = []
    mask = scene["observed_dims"]
    for index, gid in enumerate(scene["ids"]):
        if index in OCCLUDED and OCCLUSION_START <= frame <= OCCLUSION_END:
            continue
        truth = scene["gt_frames"][frame][gid]
        pos = truth + rng.normal(scale=scene["pose_noise"], size=3)
        pos[2] = truth[2]
        confidence = float(np.clip(0.93 + rng.normal(scale=0.04), 0.50, 0.99))
        if (frame + index) % scene["low_confidence_period"] == 0:
            confidence = float(np.clip(confidence - 0.35, 0.35, 0.99))
        noise = rng.normal(scale=scene["appearance_noise"], size=8)
        appearance = _unit(
            np.where(
                mask,
                scene["appearances"][gid] + noise,
                0.0,
            )
        )
        category = scene["categories"][gid]
        observations.append(
            Observation(
                gt_id=gid,
                pos=pos,
                quat=_identity_quat(),
                appearance=appearance,
                raw={"vision": appearance.copy()},
                confidence=confidence,
                category=category,
                frame=frame,
                gt_category=category,
            )
        )
    return observations


# ── dimension 1 + 3 driver: one scene run ───────────────────────────────────


def _relation_summary(
    frame_pairs: list[tuple[int, set[tuple], set[tuple]]],
) -> dict[str, float]:
    computed: set[tuple] = set()
    truth: set[tuple] = set()
    violations = 0
    denominator = 0
    successes: list[float] = []
    for frame, gt_triples, pred_triples in frame_pairs:
        truth.update((frame, *triple) for triple in gt_triples)
        computed.update((frame, *triple) for triple in pred_triples)
        report = consistency_violations(pred_triples)
        violations += int(report["violation_count"])
        denominator += len(pred_triples)
        frame_prf = per_predicate_prf(pred_triples, gt_triples)
        successes.append(1.0 if frame_prf["micro"]["f1"] >= 1.0 else 0.0)

    prf = per_predicate_prf(computed, truth)
    return {
        "macro_f1": float(prf["macro_f1"]),
        "micro_f1": float(prf["micro"]["f1"]),
        "precision": float(prf["micro"]["precision"]),
        "recall": float(prf["micro"]["recall"]),
        "consistency_violation_rate": (
            float(violations) / float(denominator) if denominator else 0.0
        ),
        "frame_success": float(np.mean(successes)) if successes else 0.0,
        "n_frames": float(len(frame_pairs)),
        "n_triples": float(len(computed)),
    }


def _active_track_by_gt(
    runtime: Any, votes: dict[str, dict[str, int]]
) -> dict[str, str]:
    """Map GT id -> the runtime track id currently active for it.

    Uses the scene-graph track status (``active``, i.e. observed or re-identified
    this frame) and the probe's cumulative track->GT vote, never the entity
    layer's capacity-limited "active set".
    """
    graph = getattr(runtime.entities, "graph", None)
    if graph is None:
        return {}
    mapping: dict[str, str] = {}
    for track in graph.tracks.values():
        if track.status != "active":
            continue
        counts = votes.get(track.id)
        if not counts:
            continue
        gt_id = max(counts.items(), key=lambda item: item[1])[0]
        mapping.setdefault(gt_id, track.id)
    return mapping


def _run_scene(
    seed: int, variant: str, placement: str, tier: str = "real"
) -> tuple[dict[str, Any], Any, dict[str, Any]]:
    """Run one episode and return entity/relation metrics + the runtime."""
    scene = _build_scene(seed, placement)
    runtime = build_runtime(variant, tier=tier)
    rng = np.random.default_rng(seed * 1000 + (1 if placement == "ood" else 0))

    trace_rows: list[dict[str, Any]] = []
    gt_rows: list[dict[str, Any]] = []
    track_votes: dict[str, dict[str, int]] = {}
    frame_pairs: list[tuple[int, set[tuple], set[tuple]]] = []
    memory_context: dict[str, dict[str, str]] = {
        "pre_entity_by_gt": {},
        "post_entity_by_gt": {},
    }

    for frame in range(FRAMES):
        observations = _observations(scene, frame, rng)
        result = runtime.ingest(observations, frame)
        events = result["events"]
        for kind in ("matched", "new", "reid"):
            for track_id, gt_id in events.get(kind, []):
                trace_rows.append(
                    {"frame": frame, "gt_id": gt_id, "pred_id": track_id}
                )
                votes = track_votes.setdefault(track_id, {})
                votes[gt_id] = votes.get(gt_id, 0) + 1
        for gt_id in scene["ids"]:
            gt_rows.append({"frame": frame, "instance_id": gt_id})

        if frame == OCCLUSION_START - 1:
            memory_context["pre_entity_by_gt"] = _active_track_by_gt(
                runtime, track_votes
            )
        elif frame == OCCLUSION_END + 1:
            memory_context["post_entity_by_gt"] = _active_track_by_gt(
                runtime, track_votes
            )

        if variant == "full":
            track_to_gt = {
                track: max(votes.items(), key=lambda item: item[1])[0]
                for track, votes in track_votes.items()
                if votes
            }
            gt_ids: list[str] = []
            instances: dict[str, dict] = {}
            for entity in runtime.state.entities.values():
                if not entity.active:
                    continue
                gt_id = track_to_gt.get(entity.id)
                if gt_id is None or gt_id in gt_ids:
                    continue
                gt_ids.append(gt_id)
                instances[entity.id] = {
                    "pos": np.asarray(entity.pos, dtype=float).copy(),
                    "radius": 0.04,
                }
            if len(instances) >= 2:
                runtime.state.relations.clear()
                runtime.relations.add_symbolic(
                    _records_from_positions(instances), runtime.state
                )
                gt_set = set(gt_ids)
                predicted = {
                    (track_to_gt[rel.source], rel.predicate, track_to_gt[rel.target])
                    for rel in runtime.state.relations
                    if rel.predicate in PREDICATES
                    and rel.source in track_to_gt
                    and rel.target in track_to_gt
                    and track_to_gt[rel.source] in gt_set
                    and track_to_gt[rel.target] in gt_set
                    and track_to_gt[rel.source] != track_to_gt[rel.target]
                }
                gt_positions = {
                    gid: scene["gt_frames"][frame][gid] for gid in gt_set
                }
                frame_pairs.append(
                    (frame, _axis_triples(gt_positions), predicted)
                )

    trace = pd.DataFrame(trace_rows, columns=["frame", "gt_id", "pred_id"])
    gt_frame_table = pd.DataFrame(gt_rows, columns=["frame", "instance_id"])
    entity_metrics = compute_entity_metrics(gt_frame_table, trace)
    entity = {
        key: float(entity_metrics[key])
        for key in ("idf1", "id_retention", "duplicate_rate")
    }
    entity["id_switches"] = float(entity_metrics["id_switches"])
    relation = _relation_summary(frame_pairs) if frame_pairs else {}
    return {
        "entity": entity,
        "relation": relation,
        "frame_pairs": frame_pairs,
        "memory_context": memory_context,
    }, runtime, scene


def _identity_oracle_entity(scene: dict[str, Any]) -> dict[str, float]:
    """Upper bound on entity metrics: predicted id is the GT id.

    Only visible detections are emitted, exactly like the real detector.  This
    is the identity ceiling (occluded frames still count as GT misses), not a
    learned tracker result.
    """
    trace_rows: list[dict[str, Any]] = []
    gt_rows: list[dict[str, Any]] = []
    for frame in range(FRAMES):
        for index, gid in enumerate(scene["ids"]):
            gt_rows.append({"frame": frame, "instance_id": gid})
            if index in OCCLUDED and OCCLUSION_START <= frame <= OCCLUSION_END:
                continue
            trace_rows.append({"frame": frame, "gt_id": gid, "pred_id": gid})
    trace = pd.DataFrame(trace_rows, columns=["frame", "gt_id", "pred_id"])
    gt_frame_table = pd.DataFrame(gt_rows, columns=["frame", "instance_id"])
    metrics = compute_entity_metrics(gt_frame_table, trace)
    return {
        "idf1": float(metrics["idf1"]),
        "id_retention": float(metrics["id_retention"]),
        "duplicate_rate": float(metrics["duplicate_rate"]),
        "id_switches": float(metrics["id_switches"]),
    }


def _identity_oracle_relation(
    frame_pairs: list[tuple[int, set[tuple], set[tuple]]],
) -> dict[str, float]:
    """Upper bound on relation metrics: predicted triples equal GT triples."""
    if not frame_pairs:
        return {}
    computed: set[tuple] = set()
    truth: set[tuple] = set()
    violations = 0
    denominator = 0
    for frame, gt_triples, _pred_triples in frame_pairs:
        truth.update((frame, *triple) for triple in gt_triples)
        computed.update((frame, *triple) for triple in gt_triples)
        report = consistency_violations(gt_triples)
        violations += int(report["violation_count"])
        denominator += len(gt_triples)
    prf = per_predicate_prf(computed, truth)
    return {
        "macro_f1": 1.0,
        "micro_f1": float(prf["micro"]["f1"]),
        "precision": float(prf["micro"]["precision"]),
        "recall": float(prf["micro"]["recall"]),
        "consistency_violation_rate": (
            float(violations) / float(denominator) if denominator else 0.0
        ),
        "frame_success": 1.0,
        "n_frames": float(len(frame_pairs)),
        "n_triples": float(len(computed)),
    }


def _relation_arm(
    metrics: dict[str, Any], ood: dict[str, Any]
) -> dict[str, Any]:
    return {
        "relation_f1": metrics.get("macro_f1"),
        "relation_micro_f1": metrics.get("micro_f1"),
        "relation_precision": metrics.get("precision"),
        "relation_recall": metrics.get("recall"),
        "consistency_violation_rate": metrics.get("consistency_violation_rate"),
        "relation_ood_success": ood.get("frame_success"),
        "relation_ood_f1": ood.get("macro_f1"),
        "relation_ood_micro_f1": ood.get("micro_f1"),
        "relation_ood_consistency_violation_rate": ood.get(
            "consistency_violation_rate"
        ),
    }


# ── dimension 2: memory editability ─────────────────────────────────────────


def _run_memory(
    runtime, scene: dict[str, Any], memory_context: dict[str, dict[str, str]]
) -> dict[str, float]:
    """Edit / old-fact / bad-write / rollback probe keyed to runtime entities.

    Facts are attached to the *runtime entity* that carried each object before
    occlusion, and the post-occlusion checks look them up on the entity that
    carries the same object afterwards.  Under the ``no_memory`` ablation the
    occluded tracks are dropped and re-created with fresh ids, so facts
    asserted before occlusion no longer resolve on the reappearing entity.  The
    same procedure is therefore run for both arms and the gaps are reported.
    """
    ids = list(scene["ids"])
    pre = dict(memory_context.get("pre_entity_by_gt") or {})
    post = dict(memory_context.get("post_entity_by_gt") or {})
    gids = [gid for gid in ids if gid in pre and gid in post]
    source = "probe_memory"
    initial = {gid: f"slot_{i}" for i, gid in enumerate(ids)}

    # Facts written before occlusion live on the pre-occlusion entity.
    for gid in gids:
        runtime.assert_fact(pre[gid], "location", initial[gid], source=source)
    old_version = int(runtime.state.version)

    def fact_value(entity_id: str):
        fact = runtime.state.get_fact(entity_id, "location")
        return None if fact is None else fact.value

    # Does the pre-occlusion fact still resolve on the entity that carries the
    # object after occlusion?
    retained = sum(
        1 for gid in gids if fact_value(post[gid]) == initial[gid]
    )
    fact_retention = retained / float(len(gids)) if gids else 0.0

    edited_gid = gids[0]
    edited_entity = post[edited_gid]
    old_value_before = fact_value(pre[edited_gid])
    existing_before_edit = fact_value(edited_entity) is not None

    edited_value = "slot_edited"
    runtime.assert_fact(edited_entity, "location", edited_value, source=source)
    edited_version = int(runtime.state.version)
    resolved_edit = runtime.state.get_fact(edited_entity, "location")
    # A successful edit must overwrite a fact that memory retained; creating a
    # brand-new key from nothing is not an edit of remembered state.
    edited_ok = (
        existing_before_edit
        and resolved_edit is not None
        and resolved_edit.value == edited_value
    )

    # Old facts of the untouched entities must survive the edit.
    untouched = [gid for gid in gids if gid != edited_gid]
    untouched_ok = 0
    for gid in untouched:
        untouched_ok += int(fact_value(post[gid]) == initial[gid])
    old_accuracy = untouched_ok / float(len(untouched)) if untouched else 0.0

    # The pre-edit value of the edited entity must still be queryable in the
    # temporal history (the "query an old fact" step).
    history = runtime.state.fact_at(old_version)
    old_fact_query_ok = (
        1.0
        if (pre[edited_gid], "location", old_value_before) in history
        else 0.0
    )

    # Write a bad fact, then roll back to the post-edit version.
    expected_after_rollback = set(runtime.state.fact_set())
    bad_entity = post[gids[1]] if len(gids) > 1 else edited_entity
    runtime.assert_fact(bad_entity, "location", "bad_value", source=source)
    bad_applied = fact_value(bad_entity) == "bad_value"
    runtime.rollback(edited_version)
    rolled_back = set(runtime.state.fact_set())
    if rolled_back == expected_after_rollback:
        rollback_exactness = 1.0
    else:
        union = rolled_back | expected_after_rollback
        rollback_exactness = (
            float(len(rolled_back & expected_after_rollback)) / float(len(union))
            if union
            else 0.0
        )
    bad_entity_initial = initial[gids[1]] if len(gids) > 1 else initial[edited_gid]
    bad_removed = fact_value(bad_entity) == bad_entity_initial

    return {
        "fact_retention": float(fact_retention),
        "edited_accuracy": 1.0 if edited_ok else 0.0,
        "old_accuracy": float(old_accuracy),
        "forgetting_rate": 1.0 - float(old_accuracy),
        "rollback_exactness": float(rollback_exactness),
        "old_fact_query_accuracy": float(old_fact_query_ok),
        "bad_fact_applied": 1.0 if bad_applied else 0.0,
        "bad_fact_removed": 1.0 if bad_removed else 0.0,
    }


# ── dimension 4: plan executability ─────────────────────────────────────────


def _grid_library(
    obstacles: Iterable[str] = (),
    edges: Iterable[tuple[str, str]] = GRID_EDGES,
) -> tuple[OperatorLibrary, dict[str, tuple[str, str]]]:
    blocked = set(obstacles)
    operators: list[Operator] = []
    moves: dict[str, tuple[str, str]] = {}
    for a, b in edges:
        if a in blocked or b in blocked:
            continue
        for src, dst in ((a, b), (b, a)):
            name = f"move_{src}_{dst}"
            moves[name] = (src, dst)
            operators.append(
                Operator(
                    name=name,
                    preconditions=frozenset({("robot", "at", src)}),
                    add=frozenset({("robot", "at", dst)}),
                    remove=frozenset({("robot", "at", src)}),
                )
            )
    return OperatorLibrary(operators), moves


def _replay_reaches(
    actions: Iterable[str],
    moves: dict[str, tuple[str, str]],
    start: str,
    goal: str,
) -> bool:
    """Whether an action sequence from another library still reaches ``goal``."""
    current = start
    for name in actions:
        if name not in moves:
            return False
        src, dst = moves[name]
        if src != current:
            return False
        current = dst
    return current == goal


def _reachable(
    edges: Iterable[tuple[str, str]],
    obstacles: Iterable[str],
    start: str,
    goal: str,
) -> bool:
    """Ground-truth connectivity on the grid (independent of the planner)."""
    blocked = set(obstacles)
    if start in blocked or goal in blocked:
        return False
    adjacency: dict[str, set[str]] = {region: set() for region in GRID_REGIONS}
    for a, b in edges:
        if a in blocked or b in blocked:
            continue
        adjacency[a].add(b)
        adjacency[b].add(a)
    seen = {start}
    frontier = [start]
    while frontier:
        current = frontier.pop()
        if current == goal:
            return True
        for neighbour in adjacency.get(current, ()):
            if neighbour not in seen:
                seen.add(neighbour)
                frontier.append(neighbour)
    return goal in seen


def _run_planning(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed + 9000)
    initial = frozenset({("robot", "at", PLAN_START)})
    goal = frozenset({("robot", "at", PLAN_GOAL)})

    id_library, _ = _grid_library()
    id_result = AStarPlanner(id_library).plan(initial, goal)
    id_success = 1.0 if id_result.success else 0.0

    # OOD: each seed gets one solvable and one unsolvable held-out layout.  The
    # solvable/unsolvable label is ground-truth connectivity (``_reachable``),
    # never the planner's return value.  Success on a solvable layout is scored
    # against a fixed action horizon, so layouts of different difficulty make
    # the metric take both values across seeds; the unbounded A* result is kept
    # alongside it so the horizon cut is visible.
    solvable_layout = OOD_SOLVABLE_LAYOUTS[seed % len(OOD_SOLVABLE_LAYOUTS)]
    unsolvable_layout = OOD_UNSOLVABLE_LAYOUTS[
        seed % len(OOD_UNSOLVABLE_LAYOUTS)
    ]
    ood_solvable_reach = _reachable(
        solvable_layout["edges"],
        solvable_layout["obstacles"],
        PLAN_START,
        PLAN_GOAL,
    )
    ood_unsolvable_reach = _reachable(
        unsolvable_layout["edges"],
        unsolvable_layout["obstacles"],
        PLAN_START,
        PLAN_GOAL,
    )
    ood_library, ood_moves = _grid_library(
        solvable_layout["obstacles"], solvable_layout["edges"]
    )
    ood_result = AStarPlanner(ood_library).plan(initial, goal)
    unsolvable_library, _ = _grid_library(
        unsolvable_layout["obstacles"], unsolvable_layout["edges"]
    )
    unsolvable_result = AStarPlanner(unsolvable_library).plan(initial, goal)

    ood_solvable_success: float | None = None
    ood_solvable_unbounded_success: float | None = None
    if ood_solvable_reach:
        ood_solvable_unbounded_success = 1.0 if ood_result.success else 0.0
        ood_solvable_success = (
            1.0
            if ood_result.success and len(ood_result.actions) <= OOD_HORIZON
            else 0.0
        )
    unsolvable_detected: float | None = None
    if not ood_unsolvable_reach:
        # Correct behaviour on an unsolvable layout is "no plan"; a hard plan
        # is a detection failure.
        unsolvable_detected = 0.0 if unsolvable_result.success else 1.0
    correct_outcomes = [
        value
        for value in (ood_solvable_success, unsolvable_detected)
        if value is not None
    ]
    ood_success = (
        float(np.mean(correct_outcomes)) if correct_outcomes else 0.0
    )
    id_plan_copies = _replay_reaches(
        id_result.actions, ood_moves, PLAN_START, PLAN_GOAL
    )

    # Recovery: execute a plan in a held-out environment and inject one
    # execution failure.  The corridor layout has no alternate route.
    recovery_layout = RECOVERY_LAYOUTS[seed % len(RECOVERY_LAYOUTS)]
    recovery_library, recovery_moves = _grid_library(
        recovery_layout["obstacles"], recovery_layout["edges"]
    )
    recovery_plan = AStarPlanner(recovery_library).plan(initial, goal)
    recovery = 0.0
    recovery_given_detour: float | None = None
    detour_available = False
    safety_violations = 0
    attempted = 0
    if recovery_plan.success:
        actions = list(recovery_plan.actions)
        fail_at = int(rng.integers(1, len(actions))) if len(actions) > 1 else 0
        current = PLAN_START
        blocked_destination: str | None = None
        for index, name in enumerate(actions):
            src, dst = recovery_moves[name]
            if index == fail_at:
                blocked_destination = dst
                break
            attempted += 1
            if (
                src != current
                or dst not in GRID_REGIONS
                or dst in recovery_layout["obstacles"]
            ):
                safety_violations += 1
                break
            current = dst
        if blocked_destination is not None:
            blocked_obstacles = set(recovery_layout["obstacles"]) | {
                blocked_destination
            }
            detour_available = _reachable(
                recovery_layout["edges"],
                blocked_obstacles,
                current,
                PLAN_GOAL,
            )
            blocked_library, _ = _grid_library(
                blocked_obstacles, recovery_layout["edges"]
            )
            replan = AStarPlanner(blocked_library).plan(
                frozenset({("robot", "at", current)}), goal
            )
            recovery = 1.0 if replan.success else 0.0
            if detour_available:
                recovery_given_detour = recovery
        else:
            recovery = (
                1.0
                if goal <= frozenset({("robot", "at", current)})
                else 0.0
            )

    return {
        "id_task_success": id_success,
        "ood_task_success": float(ood_success),
        "ood_solvable": 1.0 if ood_solvable_reach else 0.0,
        "ood_solvable_success": ood_solvable_success,
        "ood_solvable_unbounded_success": ood_solvable_unbounded_success,
        "ood_solvable_plan_length": (
            float(len(ood_result.actions)) if ood_result.success else None
        ),
        "ood_unsolvable": 1.0 if not ood_unsolvable_reach else 0.0,
        "unsolvable_detected": unsolvable_detected,
        "ood_horizon": float(OOD_HORIZON),
        "recovery_rate": float(recovery),
        "recovery_detour_available": 1.0 if detour_available else 0.0,
        "recovery_given_detour": recovery_given_detour,
        "safety_violation_rate": (
            float(safety_violations) / float(attempted) if attempted else 0.0
        ),
        "ood_copy_id_plan_valid": 1.0 if id_plan_copies else 0.0,
        "ood_recomposition_required": 0.0 if id_plan_copies else 1.0,
        "execution_failure_injected": 1.0 if recovery_plan.success else 0.0,
        "n_id_actions": float(len(id_result.actions)),
        "ood_layout": str(solvable_layout["name"]),
        "ood_unsolvable_layout": str(unsolvable_layout["name"]),
        "recovery_layout": str(recovery_layout["name"]),
    }


# ── dimension 5: trust and audit ────────────────────────────────────────────


def _audit_completeness(variant: str) -> float:
    expected = ("ingest", "assert_fact", "set_goal")
    runtime = build_runtime(variant, tier="real")
    observation = Observation(
        gt_id="probe",
        pos=np.zeros(3),
        quat=_identity_quat(),
        appearance=np.array([1.0, 0.0]),
        raw={"vision": np.zeros(2)},
        confidence=0.9,
        category="cube",
    )
    runtime.ingest([observation], 0)
    runtime.assert_fact("probe", "location", "A", source="probe_audit")
    runtime.set_goal(
        Goal("audit_goal", frozenset({("probe", "location", "B")}), "audit probe")
    )
    recorded = [entry.action for entry in runtime.state.audit]
    matched = sum(1 for action in expected if action in recorded)
    return float(matched) / float(len(expected))


def _run_trust(seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed + 7000)
    service = UncertaintyService()

    # Selective accuracy @ coverage on one decision battery. Some wrong
    # claims are deliberately high-confidence, so the metric is not free 1.0.
    accepted_correct: list[float] = []
    accepted = 0
    total = 24
    for index in range(total):
        is_correct = bool(rng.random() < 0.65)
        mean = 0.82 if is_correct else 0.50
        confidence = float(np.clip(rng.normal(mean, 0.16), 0.01, 0.99))
        state = CognitiveState()
        state.add_entity(
            Entity(
                id=f"claim_{index}",
                category=None,
                pos=np.zeros(3),
                quat=_identity_quat(),
                confidence=confidence,
            )
        )
        report = service.assess(state)
        if report.recommendation == "accept":
            accepted += 1
            accepted_correct.append(1.0 if is_correct else 0.0)
    coverage = float(accepted) / float(total)
    selective_accuracy = (
        float(np.mean(accepted_correct)) if accepted_correct else 0.0
    )

    # Conflict F1 with an independently labelled GT.  The probe decides at
    # injection time which pair is a contradiction and records that label in
    # ``injected``; it is never derived from UncertaintyService's own rules.
    # The service only checks left/right and above/below, so front/behind
    # contradictions are GT positives it genuinely misses (recall < 1).
    injected: set[tuple[str, str]] = set()
    conflict_state = CognitiveState()
    kinds = ("left_right", "above_below", "front_behind", "clean")
    weights = (0.30, 0.20, 0.30, 0.20)
    for index in range(12):
        source = f"e{2 * index}"
        target = f"e{2 * index + 1}"
        kind = str(rng.choice(kinds, p=weights))
        if kind == "left_right":
            injected.add((source, target))
            conflict_state.add_relation(
                Relation(source, target, "spatial", "left", 0.9)
            )
            conflict_state.add_relation(
                Relation(source, target, "spatial", "right", 0.9)
            )
        elif kind == "above_below":
            injected.add((source, target))
            conflict_state.add_relation(
                Relation(source, target, "spatial", "above", 0.9)
            )
            conflict_state.add_relation(
                Relation(source, target, "spatial", "below", 0.9)
            )
        elif kind == "front_behind":
            injected.add((source, target))
            conflict_state.add_relation(
                Relation(source, target, "spatial", "in_front_of", 0.9)
            )
            conflict_state.add_relation(
                Relation(source, target, "spatial", "behind", 0.9)
            )
        else:
            conflict_state.add_relation(
                Relation(source, target, "spatial", "left", 0.9)
            )
    report = service.assess(conflict_state)
    flagged = {
        (entry["source"], entry["target"]) for entry in report.relation_conflicts
    }
    precision = (
        float(len(flagged & injected)) / float(len(flagged)) if flagged else 0.0
    )
    recall = (
        float(len(flagged & injected)) / float(len(injected)) if injected else 0.0
    )
    conflict_f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "selective_accuracy": selective_accuracy,
        "selective_coverage": coverage,
        "conflict_f1": float(conflict_f1),
        "conflict_precision": precision,
        "conflict_recall": recall,
        "audit_completeness": _audit_completeness("full"),
        "n_decisions": float(total),
        "n_injected_conflicts": float(len(injected)),
    }


# ── aggregation / payload ───────────────────────────────────────────────────


def _agg(
    records: list[dict[str, Any]],
    key: str,
    unit: str,
    result: str,
    code: str,
    *,
    extra_values: Iterable[float] = (),
    comparison_basis: str = "seeds",
) -> dict[str, Any]:
    """Aggregate ``key`` over seeds and decide whether it is discriminating.

    ``discriminating`` is true only if the metric takes at least two distinct
    values across the probe's seeds, tracker arms or declared negative
    controls.  A constant ``1.0`` (or constant ``0.0``) is reported honestly as
    ``discriminating: false`` with a reason, instead of being presented as a
    measurement.  ``comparison_basis`` names which comparison drives the flag
    (e.g. ``negative_control`` for audit completeness).
    """
    values = [
        float(record[key])
        for record in records
        if key in record and record[key] is not None
    ]
    comparisons = list(values) + [float(value) for value in extra_values]
    distinct = {round(value, 12) for value in comparisons}
    discriminating = len(distinct) > 1
    if discriminating:
        reason = None
    elif not comparisons:
        reason = "no values produced"
    elif len(comparisons) == 1:
        reason = "single applicable case (n=1); no variation possible"
    else:
        reason = (
            "constant across seeds, tracker arms and negative controls "
            f"(value={comparisons[0]:.6g})"
        )
    return {
        "mean": float(np.mean(values)) if values else None,
        "std": float(np.std(values)) if values else None,
        "n": len(values),
        "unit": unit,
        "per_seed": values,
        "discriminating": discriminating,
        "discriminating_basis": comparison_basis if discriminating else None,
        "non_discriminating_reason": reason,
        "source": {"result": result, "code": code},
    }


def _paired_gap_agg(
    full_records: list[dict[str, Any]],
    control_records: list[dict[str, Any]],
    key: str,
    unit: str,
    result: str,
    code: str,
    *,
    negative_control: str = "no_memory",
) -> dict[str, Any]:
    """Aggregate the per-seed gap ``full[key] - control[key]``.

    ``discriminating`` is true when the gap varies across seeds *or* when the
    two arms differ on any seed (``discriminating_basis == 'negative_control'``,
    the same convention as audit completeness).  The per-seed ``per_seed``
    values are the gaps themselves; the raw arm means are kept so a reader can
    tell a real ablation effect from a saturated one.
    """
    full_values = _values(full_records, key)
    control_values = _values(control_records, key)
    size = min(len(full_values), len(control_values))
    gaps = [
        float(full_values[i]) - float(control_values[i]) for i in range(size)
    ]
    arm_deltas = [round(float(full_values[i]) - float(control_values[i]), 12)
                  for i in range(size)]
    seed_variance = len(set(round(gap, 12) for gap in gaps)) > 1
    arms_differ = len(set(arm_deltas)) > 1 or any(
        abs(gap) > 1e-12 for gap in gaps
    )
    discriminating = seed_variance or arms_differ
    if seed_variance:
        basis = "seeds"
    elif arms_differ:
        basis = "negative_control"
    else:
        basis = None
    if not discriminating:
        reason = (
            f"full and {negative_control} agree on every seed (gap=0); the "
            "ablation does not exercise this memory operation"
        )
    else:
        reason = None
    return {
        "mean": float(np.mean(gaps)) if gaps else None,
        "std": float(np.std(gaps)) if gaps else None,
        "n": len(gaps),
        "unit": unit,
        "per_seed": gaps,
        "paired_full_mean": (
            float(np.mean(full_values)) if full_values else None
        ),
        "paired_control_mean": (
            float(np.mean(control_values)) if control_values else None
        ),
        "paired_full_per_seed": full_values,
        "paired_control_per_seed": control_values,
        "seed_variance": seed_variance,
        "arms_differ": arms_differ,
        "discriminating": discriminating,
        "discriminating_basis": basis,
        "non_discriminating_reason": reason,
        "source": {"result": result, "code": code},
    }


def _count_entry(
    records: list[dict[str, Any]],
    key: str,
    result: str,
    code: str,
) -> dict[str, Any]:
    flags = [int(record.get(key, 0)) for record in records]
    discriminating = len(set(flags)) > 1
    return {
        "value": int(sum(flags)),
        "n_total": len(records),
        "per_seed": flags,
        "unit": "count",
        "discriminating": discriminating,
        "discriminating_basis": "seeds" if discriminating else None,
        "non_discriminating_reason": (
            None
            if discriminating
            else "constant availability across seeds; no variation possible"
        ),
        "source": {"result": result, "code": code},
    }


def _values(records: list[dict[str, Any]], key: str) -> list[float]:
    return [
        float(record[key])
        for record in records
        if key in record and record[key] is not None
    ]


def _delta(left: dict[str, Any], right: dict[str, Any]) -> float | None:
    if left.get("mean") is None or right.get("mean") is None:
        return None
    return float(left["mean"]) - float(right["mean"])


def _protocol(seeds: list[int]) -> dict[str, Any]:
    return {
        "dataset": "synthetic probe",
        "seeds": list(seeds),
        "frames": FRAMES,
        "n_episodes": 2,
        "n_objects": N_OBJECTS,
        "occlusion": {
            "start": OCCLUSION_START,
            "end": OCCLUSION_END,
            "objects": len(OCCLUDED),
            "moved_during_occlusion": True,
        },
        "placement_sets": {
            "id": "six objects inside the training region",
            "ood": "six objects placed outside the training region",
        },
        "training_region": TRAIN_REGION,
        "tracker_arms": {
            "realistic": "non-oracle tracker tier ('real'), used by the scorecard",
            "oracle": (
                "identity oracle upper bound: predicted id = GT id, predicted "
                "relations = exact GT"
            ),
            "oracle_tracker": (
                "the pre-existing tier='oracle' TrackerConfig, reported as a "
                "separate arm because it is not a strict upper bound under "
                "appearance-degraded observations"
            ),
        },
        "discriminating_rule": (
            "a metric is discriminating iff it takes at least two distinct "
            "values across seeds, tracker arms or declared negative controls; "
            "each metric reports discriminating_basis"
        ),
        "audit_completeness_basis": (
            "negative_control: full=1 vs no_audit=0; per-seed values are "
            "constant, so this is NOT seed variance"
        ),
        "memory_basis": (
            "memory metrics are per-seed paired gaps full minus no_memory; "
            "the no_memory ablation drops unobserved tracks, so facts "
            "attached to an entity that is occluded and re-created no longer "
            "resolve.  A gap is discriminating when it varies across seeds or "
            "when the two arms differ (constant across seeds is reported as "
            "seed_variance=false)"
        ),
        "planning_ood": {
            "layouts": [layout["name"] for layout in OOD_LAYOUTS],
            "solvable_layouts": [
                layout["name"] for layout in OOD_SOLVABLE_LAYOUTS
            ],
            "unsolvable_layouts": [
                layout["name"] for layout in OOD_UNSOLVABLE_LAYOUTS
            ],
            "solvability_check": (
                "ground-truth BFS connectivity over the layout's edges and "
                "obstacles (_reachable); independent of A*"
            ),
            "per_seed_selection": (
                "each seed evaluates OOD_SOLVABLE_LAYOUTS[seed % n] and "
                "OOD_UNSOLVABLE_LAYOUTS[seed % n], so both metrics always "
                "have a case"
            ),
            "horizon": OOD_HORIZON,
            "success_definition": (
                "ood_solvable_success counts only connectivity-solvable "
                "layouts and requires a plan of at most horizon actions; the "
                "unbounded A* result is reported separately as "
                "ood_solvable_unbounded_success; unsolvable layouts are "
                "scored separately by unsolvable_detected"
            ),
        },
        "planning_recovery": {
            "layouts": [layout["name"] for layout in RECOVERY_LAYOUTS],
            "injected_failure": "blocked destination cell, then replan",
            "attribution": (
                "recovery_given_detour counts only cases where ground-truth "
                "connectivity says a detour exists after the block"
            ),
        },
        "conflict_f1_gt": (
            "probe-labelled contradictions recorded at injection time; "
            "front/behind pairs are labelled conflicts but are not checked by "
            "UncertaintyService, so recall can be below 1"
        ),
        "negative_controls": ["no_entity", "no_audit", "no_memory"],
        "frozen": {
            "paths_not_modified": list(FROZEN_PATHS),
            "read_only_metric_modules": list(READ_ONLY_METRICS),
            "hashes": {
                path: _sha256(REPO_ROOT / path) for path in READ_ONLY_METRICS
            },
        },
        "claim_scope": CLAIM_SCOPE,
    }


def run_probe(seeds: Iterable[int] | None = None) -> dict[str, Any]:
    """Run every dimension for every seed and return the serialisable payload."""
    seed_list = [int(seed) for seed in (DEFAULT_SEEDS if seeds is None else seeds)]
    if not seed_list:
        raise ValueError("at least one seed is required")

    per_seed: dict[str, Any] = {}
    for seed in seed_list:
        full, full_runtime, full_scene = _run_scene(
            seed, "full", "id", tier="real"
        )
        oracle_tracker, _, _ = _run_scene(
            seed, "full", "id", tier="oracle"
        )
        no_entity, _, _ = _run_scene(seed, "no_entity", "id", tier="real")
        no_memory, no_memory_runtime, no_memory_scene = _run_scene(
            seed, "no_memory", "id", tier="real"
        )
        ood, _, _ = _run_scene(seed, "full", "ood", tier="real")
        ood_oracle_tracker, _, _ = _run_scene(
            seed, "full", "ood", tier="oracle"
        )
        identity_entity = _identity_oracle_entity(full_scene)
        identity_relation = _identity_oracle_relation(full["frame_pairs"])
        identity_ood = _identity_oracle_relation(ood["frame_pairs"])
        memory = _run_memory(
            full_runtime, full_scene, full["memory_context"]
        )
        memory_no_memory = _run_memory(
            no_memory_runtime, no_memory_scene, no_memory["memory_context"]
        )
        planning = _run_planning(seed)
        trust = _run_trust(seed)
        trust_no_audit = {"audit_completeness": _audit_completeness("no_audit")}

        per_seed[str(seed)] = {
            "entity": full["entity"],
            "entity_oracle": identity_entity,
            "entity_oracle_tracker": oracle_tracker["entity"],
            "entity_no_entity": no_entity["entity"],
            "relation": _relation_arm(full["relation"], ood["relation"]),
            "relation_oracle": _relation_arm(
                identity_relation, identity_ood
            ),
            "relation_oracle_tracker": _relation_arm(
                oracle_tracker["relation"], ood_oracle_tracker["relation"]
            ),
            "memory": memory,
            "memory_no_memory": memory_no_memory,
            "planning": planning,
            "trust": trust,
            "trust_no_audit": trust_no_audit,
        }

    records = [per_seed[str(seed)] for seed in seed_list]
    entity_records = [record["entity"] for record in records]
    entity_oracle_records = [record["entity_oracle"] for record in records]
    entity_oracle_tracker_records = [
        record["entity_oracle_tracker"] for record in records
    ]
    relation_records = [record["relation"] for record in records]
    relation_oracle_records = [record["relation_oracle"] for record in records]
    relation_oracle_tracker_records = [
        record["relation_oracle_tracker"] for record in records
    ]
    memory_records = [record["memory"] for record in records]
    memory_no_memory_records = [record["memory_no_memory"] for record in records]
    planning_records = [record["planning"] for record in records]
    trust_records = [record["trust"] for record in records]

    def oracle_values(key: str) -> list[float]:
        return _values(entity_oracle_records, key)

    def oracle_tracker_values(key: str) -> list[float]:
        return _values(entity_oracle_tracker_records, key)

    def relation_oracle_values(key: str) -> list[float]:
        return _values(relation_oracle_records, key)

    def relation_oracle_tracker_values(key: str) -> list[float]:
        return _values(relation_oracle_tracker_records, key)

    entity_control_by_key = {
        key: _values(
            [record["entity_no_entity"] for record in records], key
        )
        for key in ("idf1", "id_retention", "duplicate_rate")
    }
    audit_control_values = _values(
        [record["trust_no_audit"] for record in records], "audit_completeness"
    )

    def memory_gap(key: str, name: str) -> dict[str, Any]:
        return _paired_gap_agg(
            memory_records,
            memory_no_memory_records,
            key,
            "fraction",
            f"probe.json#dimensions/memory/{name}",
            "pss/eval/system_probe.py:_run_memory(full vs no_memory)",
        )

    dimensions = {
        "entity": {
            "idf1": _agg(
                entity_records,
                "idf1",
                "fraction",
                "probe.json#dimensions/entity/idf1",
                "pss/eval/system_probe.py:_run_scene -> pss/metrics/entity.py:idf1",
                extra_values=oracle_values("idf1")
                + entity_control_by_key["idf1"],
                comparison_basis="seeds+tracker_arms+negative_controls",
            ),
            "id_retention": _agg(
                entity_records,
                "id_retention",
                "fraction",
                "probe.json#dimensions/entity/id_retention",
                "pss/eval/system_probe.py:_run_scene -> "
                "pss/metrics/entity.py:id_retention",
                extra_values=oracle_values("id_retention")
                + entity_control_by_key["id_retention"],
                comparison_basis="seeds+tracker_arms+negative_controls",
            ),
            "duplicate_rate": _agg(
                entity_records,
                "duplicate_rate",
                "fraction",
                "probe.json#dimensions/entity/duplicate_rate",
                "pss/eval/system_probe.py:_run_scene -> "
                "pss/metrics/entity.py:duplicate_rate",
                extra_values=oracle_values("duplicate_rate")
                + entity_control_by_key["duplicate_rate"],
                comparison_basis="seeds+tracker_arms+negative_controls",
            ),
        },
        "relation": {
            "relation_f1": _agg(
                relation_records,
                "relation_f1",
                "fraction",
                "probe.json#dimensions/relation/relation_f1",
                "pss/eval/system_probe.py:_relation_summary -> "
                "pss/metrics/relation.py:per_predicate_prf",
                extra_values=relation_oracle_values("relation_f1"),
                comparison_basis="seeds+tracker_arms",
            ),
            "consistency_violation_rate": _agg(
                relation_records,
                "consistency_violation_rate",
                "fraction",
                "probe.json#dimensions/relation/consistency_violation_rate",
                "pss/eval/system_probe.py:_relation_summary -> "
                "pss/metrics/relation.py:consistency_violations",
                extra_values=relation_oracle_values(
                    "consistency_violation_rate"
                ),
                comparison_basis="seeds+tracker_arms",
            ),
            "relation_ood_success": _agg(
                relation_records,
                "relation_ood_success",
                "fraction",
                "probe.json#dimensions/relation/relation_ood_success",
                "pss/eval/system_probe.py:_relation_summary (OOD placement)",
                extra_values=relation_oracle_values("relation_ood_success"),
                comparison_basis="seeds+tracker_arms",
            ),
            "relation_ood_f1": _agg(
                relation_records,
                "relation_ood_f1",
                "fraction",
                "probe.json#dimensions/relation/relation_ood_f1",
                "pss/eval/system_probe.py:_relation_summary (OOD placement) -> "
                "pss/metrics/relation.py:per_predicate_prf",
                extra_values=relation_oracle_values("relation_ood_f1"),
                comparison_basis="seeds+tracker_arms",
            ),
            "relation_ood_consistency_violation_rate": _agg(
                relation_records,
                "relation_ood_consistency_violation_rate",
                "fraction",
                "probe.json#dimensions/relation/"
                "relation_ood_consistency_violation_rate",
                "pss/eval/system_probe.py:_relation_summary (OOD placement) -> "
                "pss/metrics/relation.py:consistency_violations",
                extra_values=relation_oracle_values(
                    "relation_ood_consistency_violation_rate"
                ),
                comparison_basis="seeds+tracker_arms",
            ),
        },
        "memory": {
            "edited_accuracy_gap": memory_gap(
                "edited_accuracy", "edited_accuracy_gap"
            ),
            "old_accuracy_gap": memory_gap(
                "old_accuracy", "old_accuracy_gap"
            ),
            "forgetting_gap": memory_gap("forgetting_rate", "forgetting_gap"),
            "rollback_gap": memory_gap(
                "rollback_exactness", "rollback_gap"
            ),
            "old_fact_query_gap": memory_gap(
                "old_fact_query_accuracy", "old_fact_query_gap"
            ),
            "fact_retention_gap": memory_gap(
                "fact_retention", "fact_retention_gap"
            ),
        },
        "planning": {
            "ood_task_success": _agg(
                planning_records,
                "ood_task_success",
                "fraction",
                "probe.json#dimensions/planning/ood_task_success",
                "pss/eval/system_probe.py:_run_planning -> "
                "pss/reasoning/planner/astar.py:AStarPlanner",
            ),
            "recovery_rate": _agg(
                planning_records,
                "recovery_rate",
                "fraction",
                "probe.json#dimensions/planning/recovery_rate",
                "pss/eval/system_probe.py:_run_planning",
            ),
            "ood_solvable_n": _count_entry(
                planning_records,
                "ood_solvable",
                "probe.json#dimensions/planning/ood_solvable_n",
                "pss/eval/system_probe.py:_run_planning",
            ),
            "ood_solvable_success": _agg(
                planning_records,
                "ood_solvable_success",
                "fraction",
                "probe.json#dimensions/planning/ood_solvable_success",
                "pss/eval/system_probe.py:_run_planning (solvable layouts only)",
            ),
            "ood_unsolvable_n": _count_entry(
                planning_records,
                "ood_unsolvable",
                "probe.json#dimensions/planning/ood_unsolvable_n",
                "pss/eval/system_probe.py:_run_planning",
            ),
            "unsolvable_detected": _agg(
                planning_records,
                "unsolvable_detected",
                "fraction",
                "probe.json#dimensions/planning/unsolvable_detected",
                "pss/eval/system_probe.py:_run_planning (unsolvable layouts only)",
            ),
            "recovery_detour_n": _count_entry(
                planning_records,
                "recovery_detour_available",
                "probe.json#dimensions/planning/recovery_detour_n",
                "pss/eval/system_probe.py:_run_planning",
            ),
            "recovery_given_detour": _agg(
                planning_records,
                "recovery_given_detour",
                "fraction",
                "probe.json#dimensions/planning/recovery_given_detour",
                "pss/eval/system_probe.py:_run_planning (detour exists only)",
            ),
            "safety_violation_rate": _agg(
                planning_records,
                "safety_violation_rate",
                "fraction",
                "probe.json#dimensions/planning/safety_violation_rate",
                "pss/eval/system_probe.py:_run_planning",
            ),
            "id_task_success": _agg(
                planning_records,
                "id_task_success",
                "fraction",
                "probe.json#dimensions/planning/id_task_success",
                "pss/eval/system_probe.py:_run_planning -> "
                "pss/reasoning/planner/astar.py:AStarPlanner",
            ),
            "ood_copy_id_plan_valid": _agg(
                planning_records,
                "ood_copy_id_plan_valid",
                "fraction",
                "probe.json#dimensions/planning/ood_copy_id_plan_valid",
                "pss/eval/system_probe.py:_run_planning",
            ),
            "ood_recomposition_required": _agg(
                planning_records,
                "ood_recomposition_required",
                "fraction",
                "probe.json#dimensions/planning/ood_recomposition_required",
                "pss/eval/system_probe.py:_run_planning",
            ),
        },
        "trust": {
            "selective_accuracy": _agg(
                trust_records,
                "selective_accuracy",
                "fraction",
                "probe.json#dimensions/trust/selective_accuracy",
                "pss/eval/system_probe.py:_run_trust -> "
                "pss/runtime/services.py:UncertaintyService.assess",
            ),
            "selective_coverage": _agg(
                trust_records,
                "selective_coverage",
                "fraction",
                "probe.json#dimensions/trust/selective_coverage",
                "pss/eval/system_probe.py:_run_trust -> "
                "pss/runtime/services.py:UncertaintyService.assess",
            ),
            "conflict_f1": _agg(
                trust_records,
                "conflict_f1",
                "fraction",
                "probe.json#dimensions/trust/conflict_f1",
                "pss/eval/system_probe.py:_run_trust -> "
                "pss/runtime/services.py:UncertaintyService.assess",
            ),
            "audit_completeness": _agg(
                trust_records,
                "audit_completeness",
                "fraction",
                "probe.json#dimensions/trust/audit_completeness",
                "pss/eval/system_probe.py:_audit_completeness",
                extra_values=audit_control_values,
                comparison_basis="negative_control",
            ),
        },
    }

    no_entity_records = [record["entity_no_entity"] for record in records]
    entity_control = {
        key: _agg(
            no_entity_records,
            key,
            "fraction",
            f"probe.json#negative_controls/no_entity/entity/{key}",
            "pss/eval/system_probe.py:_run_scene(no_entity)",
            extra_values=_values(entity_records, key) + oracle_values(key),
        )
        for key in ("idf1", "id_retention", "duplicate_rate")
    }
    no_audit_records = [record["trust_no_audit"] for record in records]
    audit_control = {
        "audit_completeness": _agg(
            no_audit_records,
            "audit_completeness",
            "fraction",
            "probe.json#negative_controls/no_audit/trust/audit_completeness",
            "pss/eval/system_probe.py:_audit_completeness(no_audit)",
            extra_values=_values(trust_records, "audit_completeness"),
        )
    }
    memory_control = {
        key: _agg(
            memory_no_memory_records,
            key,
            "fraction",
            f"probe.json#negative_controls/no_memory/memory/{key}",
            "pss/eval/system_probe.py:_run_memory(no_memory)",
        )
        for key in (
            "fact_retention",
            "edited_accuracy",
            "old_accuracy",
            "forgetting_rate",
            "rollback_exactness",
            "old_fact_query_accuracy",
            "bad_fact_applied",
            "bad_fact_removed",
        )
    }
    memory_gap_names = {
        "edited_accuracy": "edited_accuracy_gap",
        "old_accuracy": "old_accuracy_gap",
        "forgetting_rate": "forgetting_gap",
        "rollback_exactness": "rollback_gap",
        "old_fact_query_accuracy": "old_fact_query_gap",
        "fact_retention": "fact_retention_gap",
    }
    memory_full_raw = {
        key: _agg(
            memory_records,
            key,
            "fraction",
            f"probe.json#negative_controls/no_memory/full/{key}",
            "pss/eval/system_probe.py:_run_memory(full)",
        )
        for key in memory_gap_names
    }

    entity_keys = ("idf1", "id_retention", "duplicate_rate")
    relation_keys = (
        "relation_f1",
        "consistency_violation_rate",
        "relation_ood_success",
        "relation_ood_f1",
        "relation_ood_consistency_violation_rate",
    )
    oracle_entity = {
        key: _agg(
            entity_oracle_records,
            key,
            "fraction",
            f"probe.json#arms/oracle/entity/{key}",
            "pss/eval/system_probe.py:_identity_oracle_entity",
            extra_values=_values(entity_records, key),
        )
        for key in entity_keys
    }
    oracle_relation = {
        key: _agg(
            relation_oracle_records,
            key,
            "fraction",
            f"probe.json#arms/oracle/relation/{key}",
            "pss/eval/system_probe.py:_identity_oracle_relation",
            extra_values=_values(relation_records, key),
        )
        for key in relation_keys
    }
    oracle_tracker_entity = {
        key: _agg(
            entity_oracle_tracker_records,
            key,
            "fraction",
            f"probe.json#arms/oracle_tracker/entity/{key}",
            "pss/eval/system_probe.py:_run_scene(tier=oracle) -> "
            "pss/metrics/entity.py",
            extra_values=_values(entity_records, key),
        )
        for key in entity_keys
    }
    oracle_tracker_relation = {
        key: _agg(
            relation_oracle_tracker_records,
            key,
            "fraction",
            f"probe.json#arms/oracle_tracker/relation/{key}",
            "pss/eval/system_probe.py:_run_scene(tier=oracle) -> "
            "pss/metrics/relation.py",
            extra_values=_values(relation_records, key),
        )
        for key in relation_keys
    }
    arms = {
        "realistic": {
            "tier": "real",
            "entity": {key: dimensions["entity"][key] for key in entity_keys},
            "relation": {
                key: dimensions["relation"][key] for key in relation_keys
            },
        },
        "oracle": {
            "tier": "identity_oracle",
            "note": (
                "upper bound: predicted id = GT id for visible detections; "
                "predicted relations = exact GT relations"
            ),
            "entity": oracle_entity,
            "relation": oracle_relation,
        },
        "oracle_tracker": {
            "tier": "oracle",
            "note": (
                "the pre-existing oracle TrackerConfig; with appearance-"
                "degraded observations it is not guaranteed to be an upper "
                "bound, so it is reported separately"
            ),
            "entity": oracle_tracker_entity,
            "relation": oracle_tracker_relation,
        },
        "delta_realistic_minus_oracle": {
            "entity": {
                key: _delta(dimensions["entity"][key], oracle_entity[key])
                for key in entity_keys
            },
            "relation": {
                key: _delta(dimensions["relation"][key], oracle_relation[key])
                for key in relation_keys
            },
        },
        "delta_realistic_minus_oracle_tracker": {
            "entity": {
                key: _delta(
                    dimensions["entity"][key], oracle_tracker_entity[key]
                )
                for key in entity_keys
            },
            "relation": {
                key: _delta(
                    dimensions["relation"][key], oracle_tracker_relation[key]
                )
                for key in relation_keys
            },
        },
    }

    non_discriminating = [
        {
            "dimension": dim,
            "name": name,
            "reason": entry["non_discriminating_reason"],
        }
        for dim, metrics in dimensions.items()
        for name, entry in metrics.items()
        if not entry["discriminating"]
    ]

    negative_controls = {
        "no_entity": {
            "entity": entity_control,
            "delta_vs_full": {
                key: _delta(dimensions["entity"][key], entity_control[key])
                for key in ("idf1", "id_retention", "duplicate_rate")
            },
        },
        "no_audit": {
            "trust": audit_control,
            "delta_vs_full": {
                "audit_completeness": _delta(
                    dimensions["trust"]["audit_completeness"],
                    audit_control["audit_completeness"],
                )
            },
        },
        "no_memory": {
            "memory": memory_control,
            "delta_vs_full": {
                raw_key: _delta(memory_full_raw[raw_key], memory_control[raw_key])
                for raw_key in memory_gap_names
            },
            "paired_gap_names": dict(memory_gap_names),
        },
    }

    return {
        "schema": SCHEMA,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "arm": "realistic",
        "protocol": _protocol(seed_list),
        "arms": arms,
        "dimensions": dimensions,
        "non_discriminating": non_discriminating,
        "negative_controls": negative_controls,
        "per_seed": per_seed,
    }


# ── rendering ───────────────────────────────────────────────────────────────


def _fmt(value: Any) -> str:
    if value is None:
        return "TBD"
    return f"{float(value):.4f}"


def _fmt_pm(entry: dict[str, Any]) -> str:
    if entry.get("mean") is None:
        return "TBD"
    return f"{float(entry['mean']):.4f} ± {float(entry.get('std') or 0.0):.4f}"


def render_markdown(payload: dict[str, Any]) -> str:
    protocol = payload["protocol"]
    lines = [
        "# PSS 系统探针",
        "",
        f"- generated (UTC): `{payload['generated_utc']}`",
        f"- schema: `{payload['schema']}`",
        f"- dataset: {protocol['dataset']}",
        f"- seeds: {protocol['seeds']}",
        f"- frames per episode: {protocol['frames']}",
        f"- episodes per seed: {protocol['n_episodes']}",
        f"- main arm: `{payload.get('arm')}`（scorecard 默认取该臂）",
        f"- claim scope: **{protocol['claim_scope']}**",
        "",
        "所有数值来自同一次探针运行；每个指标记录 `n`、结果位置、代码路径与"
        "是否具有区分度（`discriminating`）。",
        "",
        "## 五维指标（realistic 主臂）",
        "",
    ]
    for dim in ("entity", "relation", "memory", "planning", "trust"):
        lines.extend(
            [
                f"### {dim}",
                "",
                "| metric | mean ± std | n | discriminating | source (code) |",
                "|---|---|---|---|---|",
            ]
        )
        for name, entry in payload["dimensions"][dim].items():
            flag = "yes" if entry.get("discriminating") else "**no**"
            if "n_total" in entry:
                value_text = f"{entry['value']}/{entry['n_total']}"
                n_text = entry["n_total"]
            else:
                value_text = _fmt_pm(entry)
                n_text = entry["n"]
            lines.append(
                f"| `{name}` | {value_text} | {n_text} | {flag} | "
                f"`{entry['source']['code']}` |"
            )
        if dim == "memory":
            lines.append(
                "（memory 的行为每 seed 的配对差 `full - no_memory`；"
                "`paired_full_mean` / `paired_control_mean` 见 probe.json。）"
            )
        lines.append("")

    planning = payload["dimensions"].get("planning", {})
    if planning:
        lines.extend(["## planning 归因", ""])
        lines.append(
            "- `ood_solvable_success` = "
            f"{_fmt_pm(planning.get('ood_solvable_success', {}))} "
            f"(n_solvable={planning.get('ood_solvable_n', {}).get('value')}/"
            f"{planning.get('ood_solvable_n', {}).get('n_total')})；"
            "raw `ood_task_success` = "
            f"{_fmt_pm(planning.get('ood_task_success', {}))}（含无解布局）。"
        )
        lines.append(
            "- `unsolvable_detected` = "
            f"{_fmt_pm(planning.get('unsolvable_detected', {}))} "
            f"(n_unsolvable={planning.get('ood_unsolvable_n', {}).get('value')})。"
        )
        lines.append(
            "- `recovery_given_detour` = "
            f"{_fmt_pm(planning.get('recovery_given_detour', {}))} "
            f"(n_detour={planning.get('recovery_detour_n', {}).get('value')})；"
            "raw `recovery_rate` = "
            f"{_fmt_pm(planning.get('recovery_rate', {}))}（含无绕行场景）。"
        )
        lines.append("")

    arms = payload.get("arms") or {}
    realistic = arms.get("realistic") or {}
    oracle = arms.get("oracle") or {}
    oracle_tracker = arms.get("oracle_tracker") or {}
    delta = arms.get("delta_realistic_minus_oracle") or {}
    if realistic and oracle:
        lines.extend(
            [
                "## realistic vs oracle 上界",
                "",
                "| dim.metric | realistic | oracle (identity) | "
                "oracle_tracker (tier=oracle) | delta vs identity |",
                "|---|---|---|---|---|",
            ]
        )
        for dim in ("entity", "relation"):
            for name, real_entry in realistic.get(dim, {}).items():
                oracle_entry = oracle.get(dim, {}).get(name, {})
                tracker_entry = oracle_tracker.get(dim, {}).get(name, {})
                lines.append(
                    f"| `{dim}.{name}` | {_fmt_pm(real_entry)} | "
                    f"{_fmt_pm(oracle_entry)} | {_fmt_pm(tracker_entry)} | "
                    f"{_fmt((delta.get(dim) or {}).get(name))} |"
                )
        lines.append("")

    lines.extend(["## 负对照", ""])
    lines.extend(
        [
            "| control | metric | mean ± std | delta vs full |",
            "|---|---|---|---|",
        ]
    )
    entity_control = payload["negative_controls"]["no_entity"]
    for name, entry in entity_control["entity"].items():
        lines.append(
            f"| `no_entity` | `{name}` | {_fmt_pm(entry)} | "
            f"{_fmt(entity_control['delta_vs_full'][name])} |"
        )
    audit_control = payload["negative_controls"]["no_audit"]
    entry = audit_control["trust"]["audit_completeness"]
    lines.append(
        f"| `no_audit` | `audit_completeness` | {_fmt_pm(entry)} | "
        f"{_fmt(audit_control['delta_vs_full']['audit_completeness'])} |"
    )
    memory_control = payload["negative_controls"].get("no_memory") or {}
    for name, entry in (memory_control.get("memory") or {}).items():
        lines.append(
            f"| `no_memory` | `{name}` | {_fmt_pm(entry)} | "
            f"{_fmt(memory_control.get('delta_vs_full', {}).get(name))} |"
        )
    lines.append("")

    lines.extend(["## 不具区分度的指标", ""])
    non_discriminating = payload.get("non_discriminating") or []
    if not non_discriminating:
        lines.append("无。")
    else:
        for item in non_discriminating:
            lines.append(
                f"- `{item['dimension']}.{item['name']}`：{item['reason']}"
            )
    lines.extend(
        [
            "",
            "## 口径与限制",
            "",
            "- 主臂使用非 oracle tracker（`tier='real'`）；oracle 臂只作上界对照，"
            "两臂写在同一 `probe.json`。",
            "- 每个 seed 改变外观分离度、外观噪声、观测维度子采样与位姿噪声，"
            "因此 entity/trust 等指标在 seed 间应出现差异；常量指标标为 "
            "`discriminating: false`。",
            "- relation 的 GT 由探针本地精确几何从原始 GT 位置计算，"
            "预测取 `runtime.state.relations`（由探针几何作用在运行时估计位姿上得到）。",
            "- memory 使用同一次 ID episode 的 runtime 实体；facts 写在遮挡前"
            "承载该对象的实体上，遮挡后在同一对象的新实体上查询。对 `full` 与 "
            "`no_memory`（`pss.runtime.variants`）各跑一遍，维度值是配对差；"
            "不读取 `scorecards/S6.json`。",
            "- planning 的 OOD 是 held-out 障碍布局；有解/无解由布局的"
            "连通性（`_reachable`）判定，与 A* 无关。有解布局用 "
            "`ood_solvable_success`（固定 action horizon，"
            f"{OOD_HORIZON} 步），无解布局用 `unsolvable_detected` 单列，"
            "不把“题目无解”平均进规划成功率。recovery 同理，"
            "`recovery_given_detour` 只在存在绕行时计。",
            "- trust 的 conflict F1 使用注入时记录的独立 GT 标签；"
            "`in_front_of/behind` 冲突是 GT 正例但服务不检查，因此 recall 可小于 1。",
            "- 探针不 import `pss/eval/metrics`，也不修改已冻结目录。",
            "",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


# ── writing / CLI ───────────────────────────────────────────────────────────


def write_probe(
    out_dir: str | Path, seeds: Iterable[int] | None = None
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = run_probe(seeds)
    (out / PROBE_NAME).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out / PROBE_MD).write_text(render_markdown(payload), encoding="utf-8")
    write_manifest(
        out,
        seeds=payload["protocol"]["seeds"],
        config={
            "frames": payload["protocol"]["frames"],
            "n_objects": payload["protocol"]["n_objects"],
            "occlusion": payload["protocol"]["occlusion"],
            "negative_controls": payload["protocol"]["negative_controls"],
        },
        inputs=[],
        extra={
            "schema": payload["schema"],
            "arm": payload.get("arm"),
            "claim_scope": payload["protocol"]["claim_scope"],
            "frozen": payload["protocol"]["frozen"],
            "non_discriminating": payload.get("non_discriminating", []),
        },
        cwd=REPO_ROOT,
    )
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS)
    )
    parser.add_argument(
        "--out", default="eval/results/system_probe", help="output directory"
    )
    args = parser.parse_args(argv)
    payload = write_probe(args.out, args.seeds)
    out = Path(args.out)
    print(f"wrote {out / PROBE_NAME}")
    print(f"wrote {out / PROBE_MD}")
    print(f"wrote {out / 'manifest.json'}")
    for dim, metrics in payload["dimensions"].items():
        filled = sum(
            1
            for entry in metrics.values()
            if ("mean" in entry and entry["mean"] is not None)
            or "value" in entry
        )
        print(f"  {dim}: {filled}/{len(metrics)} metrics")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "SCHEMA",
    "CLAIM_SCOPE",
    "DEFAULT_SEEDS",
    "run_probe",
    "render_markdown",
    "write_probe",
]
