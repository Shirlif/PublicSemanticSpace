"""Entity and relation/fact layers over ``CognitiveState``.

These are the two lower layers of the PSS cognitive runtime:

- ``EntityLayer`` owns persistent entities (object slots, IDs, attributes,
  confidence, provenance). It wraps the existing tracker/scene graph so the
  runtime does not re-implement identity. It also runs the learned typed
  relation head on active tracks and can select object slots with the learned
  active-set policy.
- ``RelationFactLayer`` owns typed relations and versioned facts, including
  multi-source conflicts, rule derivation, and the learned write gate.

Defaults are learned when the corresponding checkpoint exists.  A missing
checkpoint is an error: the loader raises ``FileNotFoundError`` naming the
absolute path and the fallback it would otherwise take.  A checkpoint that
exists but cannot be parsed raises ``RuntimeError`` (path + original
exception) by default.  Set ``PSS_ALLOW_FALLBACK=1`` to restore the old silent
fallback (confidence top-k, write-all, symbolic-only relations) for that run.
Learned and fallback behavior is recorded in ``components()`` so the runtime
can report which path is active.
"""

from __future__ import annotations

import copy
import os
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .state import CognitiveState, Entity, Fact, Relation

# Heavy optional stacks (torch/mujoco) are imported where they are used.  The
# module must stay importable in a torch/mujoco-free process: ``import
# pss.runtime`` goes through this file, and the training/simulation stack is
# only needed once a learned policy or a default tracker is actually built.
if TYPE_CHECKING:
    from pss.knowledge import MultiSourceFactStore, RuleEngine, TMSFactStore
    from pss.memory import SceneGraph, Tracker, TrackerConfig
    from pss.memory.active_policy import ActiveSetPolicy, WritePolicy
    from pss.reasoning.relations import RelationRecord
    from pss.reasoning.relations.inference import DerivedFact
    from pss.reasoning.relations.rules import RelationRuleSet

RELATION_CKPT = Path("checkpoints/typed_relations/relation_head.pt")
ACTIVE_CKPT = Path("checkpoints/active_policy/active_policy.pt")
WRITE_CKPT = Path("checkpoints/active_policy/write_policy.pt")
RULES_CKPT = Path("checkpoints/relation_rules/rules.json")

FALLBACK_ENV = "PSS_ALLOW_FALLBACK"


def allow_fallback() -> bool:
    """Whether the legacy silent fallback is enabled for this process."""
    return os.environ.get(FALLBACK_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def _require_artifact(path: Path, *, fallback: str) -> bool:
    """Return whether ``path`` exists, or ``False`` if fallback is allowed.

    Raises ``FileNotFoundError`` when the artifact is missing and
    ``PSS_ALLOW_FALLBACK=1`` is not set.  The message carries the absolute
    path and the fallback that ``PSS_ALLOW_FALLBACK=1`` would select.
    """
    if path.exists():
        return True
    if allow_fallback():
        warnings.warn(
            f"{path.resolve()} not found; falling back to {fallback} "
            f"because {FALLBACK_ENV}=1",
            RuntimeWarning,
            stacklevel=3,
        )
        return False
    raise FileNotFoundError(
        f"required runtime artifact not found: {path.resolve()} "
        f"(fallback: {fallback}; set {FALLBACK_ENV}=1 to allow the silent fallback)"
    )


def _corrupt_artifact(path: Path, exc: Exception, *, fallback: str) -> None:
    """Handle an artifact that exists but cannot be parsed.

    Default: ``RuntimeError`` naming the absolute path, the original exception
    and the opt-in fallback.  ``PSS_ALLOW_FALLBACK=1`` instead warns and lets
    the caller select the legacy fallback (the previous silent behavior).
    """
    if allow_fallback():
        warnings.warn(
            f"{path.resolve()} exists but could not be loaded "
            f"({type(exc).__name__}: {exc}); falling back to {fallback} "
            f"because {FALLBACK_ENV}=1",
            RuntimeWarning,
            stacklevel=3,
        )
        return
    raise RuntimeError(
        f"corrupt runtime artifact: {path.resolve()} could not be loaded "
        f"({type(exc).__name__}: {exc}); fallback: {fallback}; set "
        f"{FALLBACK_ENV}=1 to allow the silent fallback"
    ) from exc


def _load_relation_head():
    if not _require_artifact(RELATION_CKPT, fallback="symbolic relations only"):
        return None
    try:
        from pss.memory.typed_relations import load_relation_head

        return load_relation_head(RELATION_CKPT)
    except Exception as exc:
        _corrupt_artifact(
            RELATION_CKPT, exc, fallback="symbolic relations only"
        )
        return None


def _load_active_policy():
    if not _require_artifact(ACTIVE_CKPT, fallback="confidence top-k active set"):
        return None
    try:
        import torch

        from pss.memory.active_policy import ActiveSetPolicy

        policy = ActiveSetPolicy()
        payload = torch.load(ACTIVE_CKPT, map_location="cpu", weights_only=False)
        policy.load_state_dict(payload["state_dict"])
        policy.eval()
        return policy
    except Exception as exc:
        _corrupt_artifact(
            ACTIVE_CKPT, exc, fallback="confidence top-k active set"
        )
        return None


def _hand_written_rules():
    from pss.reasoning.relations.rules import RelationRuleSet

    return RelationRuleSet()


def _load_relation_rules():
    if not _require_artifact(
        RULES_CKPT, fallback="hand-written RelationRuleSet defaults"
    ):
        return _hand_written_rules()
    try:
        import json

        from pss.reasoning.relations.rules import RelationRuleSet

        payload = json.loads(RULES_CKPT.read_text(encoding="utf-8"))
        return RelationRuleSet(
            near_dist=float(payload["near_dist"]),
            contact_pad=float(payload["contact_pad"]),
            bin_half=float(payload["bin_half"]),
            bin_z=float(payload["bin_z"]),
            version=int(payload.get("version", 1)),
            source=str(payload.get("source", "learned")),
        )
    except Exception as exc:
        _corrupt_artifact(
            RULES_CKPT, exc, fallback="hand-written RelationRuleSet defaults"
        )
        return _hand_written_rules()


def _load_write_policy():
    if not _require_artifact(WRITE_CKPT, fallback="write-all facts"):
        return None
    try:
        import torch

        from pss.memory.active_policy import WritePolicy

        policy = WritePolicy()
        payload = torch.load(WRITE_CKPT, map_location="cpu", weights_only=False)
        policy.load_state_dict(payload["state_dict"])
        policy.eval()
        return policy
    except Exception as exc:
        _corrupt_artifact(WRITE_CKPT, exc, fallback="write-all facts")
        return None


class EntityLayer:
    def __init__(
        self,
        tracker: Tracker | None = None,
        graph: SceneGraph | None = None,
        relation_head=None,
        active_policy=None,
        relation_threshold: float = 0.5,
        use_default_relations: bool = True,
        use_default_active: bool = True,
        associator=None,
        metric_max_cost: float = 10.0,
        active_capacity: int = 4,
    ):
        if graph:
            self.graph = graph
        else:
            from pss.memory import SceneGraph

            self.graph = SceneGraph()
        self.associator = associator
        self.active_capacity = int(active_capacity)
        self.associator_name = type(associator).__name__ if associator is not None else "hand"
        if tracker is not None:
            self.tracker = tracker
        else:
            from pss.memory import Tracker, TrackerConfig

            config = TrackerConfig(metric=associator, metric_max_cost=metric_max_cost)
            self.tracker = Tracker(config, self.graph)
        self.relation_head = (
            relation_head
            if relation_head is not None
            else (_load_relation_head() if use_default_relations else None)
        )
        self.active_policy = (
            active_policy
            if active_policy is not None
            else (_load_active_policy() if use_default_active else None)
        )
        self.relation_threshold = float(relation_threshold)
        self.last_learned_edges = 0

    def ingest(self, observations, frame: int) -> dict:
        events = self.tracker.step(observations, frame)
        if self.relation_head is not None and len(self.graph.active()) >= 2:
            from pss.memory.typed_relations import write_relation_edges

            edges = write_relation_edges(
                self.graph,
                self.relation_head,
                tracks=self.graph.active(),
                threshold=self.relation_threshold,
            )
            self.last_learned_edges = len(edges)
        else:
            self.last_learned_edges = 0
        return events

    def _tokens(self, tracks, observations=None):
        if not tracks:
            return None, None
        from pss.memory.learned_metric import entity_token

        track_tokens = np.stack(
            [
                entity_token(t.pos, t.raw, t.category, include_tactile=True)
                for t in tracks
            ]
        )
        if not observations:
            return track_tokens, None
        obs_tokens = np.stack(
            [
                entity_token(
                    o.pos,
                    o.valid_raw() if getattr(o, "streams", None) else o.raw,
                    o.category or o.gt_category,
                    include_tactile=True,
                )
                for o in observations
            ]
        )
        return track_tokens, obs_tokens

    def active_ids(self, capacity: int = 4, observations=None) -> list[str]:
        active = [t for t in self.graph.tracks.values() if t.status == "active"]
        if not active:
            return []
        if self.active_capacity < 0:
            capacity = len(active)
        else:
            capacity = self.active_capacity
        if self.active_policy is not None and observations:
            try:
                from pss.memory.active_policy import tracking_pair_features

                track_tokens, obs_tokens = self._tokens(active, observations)
                features = tracking_pair_features(track_tokens, obs_tokens)
                scores = self.active_policy.scores(features, device="cpu")  # (M, N)
                track_scores = scores.max(axis=0)
                order = np.argsort(-track_scores)
                return [active[int(i)].id for i in order[: max(0, capacity)]]
            except Exception:
                pass
        active.sort(key=lambda t: (-float(t.confidence), -int(t.last_seen), t.id))
        return [t.id for t in active[: max(0, capacity)]]

    def slots(self, capacity: int = 4, observations=None) -> list[dict]:
        by_id = {t.id: t for t in self.graph.tracks.values()}
        return [
            {
                "slot": i,
                "id": eid,
                "category": by_id[eid].category,
                "pos": [round(float(x), 3) for x in by_id[eid].pos[:3]],
                "confidence": round(float(by_id[eid].confidence), 3),
            }
            for i, eid in enumerate(self.active_ids(capacity, observations))
            if eid in by_id
        ]

    def sync(self, state: CognitiveState, active_ids: list[str] | None = None) -> CognitiveState:
        active = set(active_ids if active_ids is not None else self.active_ids())
        for track in self.graph.tracks.values():
            state.add_entity(
                Entity(
                    id=track.id,
                    category=track.category,
                    pos=np.asarray(track.pos, dtype=float).copy(),
                    quat=np.asarray(track.quat, dtype=float).copy(),
                    attributes={
                        "velocity": [round(float(x), 3) for x in np.asarray(track.velocity)[:3]],
                        "raw_modalities": sorted(track.raw.keys()),
                    },
                    confidence=float(track.confidence),
                    provenance={
                        "first_seen": int(track.first_seen),
                        "last_seen": int(track.last_seen),
                        "missed": int(track.missed),
                        "parent": track.parent,
                        **dict(track.provenance),
                    },
                    status=track.status,
                    last_seen=int(track.last_seen),
                    observations=int(track.observations),
                    active=track.id in active,
                )
            )
        return state


    # ── frames / constraints ────────────────────────────────────────────────

    def track(self, track_id: str):
        return self.graph.get(str(track_id))

    def frame_for(self, track_id: str, name: str | None = None):
        """Body frame of a track from its pose quaternion."""
        track = self.track(track_id)
        if track is None:
            raise KeyError(f"unknown track {track_id!r}")
        from pss.binding.frames import FrameOp, quaternion_matrix

        rotation = quaternion_matrix(track.quat)
        return FrameOp.from_axes(
            rotation[:, 0],
            rotation[:, 1],
            rotation[:, 2],
            np.asarray(track.pos, dtype=float),
            name=name or f"object:{track_id}",
        )

    def relation_in_frame(self, a_id: str, b_id: str, frame_id: str | None = None) -> list[str]:
        """Directional predicates holding for ``a`` relative to ``b``."""
        a = self.track(a_id)
        b = self.track(b_id)
        if a is None or b is None:
            raise KeyError(f"unknown track in {a_id!r} / {b_id!r}")
        from pss.binding.frames import FrameOp, relation_in_frame as measure

        frame = FrameOp.identity() if frame_id is None else self.frame_for(frame_id)
        return measure(
            np.asarray(a.pos, dtype=float),
            np.asarray(b.pos, dtype=float),
            frame,
        )

    def type_constraint(self, categories, bank, name: str = "type", weights=None):
        """A ``TypeConstraint`` over prototype categories for this layer."""
        from pss.reasoning.constraints import PrototypeView, TypeConstraint, TypeNode

        return TypeConstraint(
            name=name,
            node=TypeNode(node_id=name, categories=frozenset(categories)),
            view=PrototypeView(bank),
            weights=None if weights is None else dict(weights),
        )

    def membership(self, track_id: str, categories, bank, weights=None) -> float:
        """Prototype membership of a track's per-modality raw features."""
        track = self.track(track_id)
        if track is None:
            raise KeyError(f"unknown track {track_id!r}")
        constraint = self.type_constraint(categories, bank, weights=weights)
        return constraint.membership(track.raw)


class RelationFactLayer:
    def __init__(
        self,
        facts: MultiSourceFactStore | TMSFactStore | None = None,
        rules: RuleEngine | None = None,
        write_policy=None,
        use_default_write: bool = True,
        rule_set: RelationRuleSet | None = None,
        axis_mode: str = "off",
        axis_boundary=None,
        axis_sigma: float = 0.0,
        axis_eps: float = 0.02,
        axis_abstain: float = 0.0,
    ):
        # TMS-backed by default; an explicit store (including the legacy
        # MultiSourceFactStore) is still accepted unchanged.
        if not facts:
            from pss.knowledge import TMSFactStore

            facts = TMSFactStore()
        self.facts = facts
        self.rules = rules
        self.rule_set = rule_set if rule_set is not None else _load_relation_rules()
        if axis_mode != "off":
            self.rule_set.axis_mode = axis_mode
            self.rule_set.axis_boundary = axis_boundary
            self.rule_set.axis_sigma = float(axis_sigma)
            self.rule_set.axis_eps = float(axis_eps)
            self.rule_set.axis_abstain = float(axis_abstain)
        self.write_policy = (
            write_policy
            if write_policy is not None
            else (_load_write_policy() if use_default_write else None)
        )
        self.write_log: list[dict] = []
        self._records: dict[tuple, RelationRecord] = {}

    # ── relation records ───────────────────────────────────────────────────

    def _remember(self, record: RelationRecord) -> None:
        key = (
            record.subject,
            record.predicate,
            record.object,
            getattr(record, "frame", "world"),
        )
        previous = self._records.get(key)
        if previous is None or float(record.confidence) >= float(previous.confidence):
            self._records[key] = record

    def records(self) -> list[RelationRecord]:
        return list(self._records.values())

    def derive_facts(
        self,
        frame: str = "world",
        max_rounds: int = 2,
        min_conf: float = 0.5,
        max_derived: int = 1000,
        type_check=None,
    ) -> list[DerivedFact]:
        """Derive relations inside one frame from the records seen so far."""
        if not self._records:
            return []
        from pss.reasoning.relations.inference import derive

        result = derive(
            self._records.values(),
            frame=frame,
            max_rounds=max_rounds,
            min_conf=min_conf,
            max_derived=max_derived,
            type_check=type_check,
        )
        return result.derived

    def assert_derived(self, derived: list[DerivedFact], state: CognitiveState) -> int:
        """Write derived facts into the TMS and the runtime relation view."""
        added = 0
        for fact in derived:
            premises = " ".join(
                f"({s},{p},{o})" for s, p, o in fact.premises
            )
            self.facts.assert_fact(
                fact.subject,
                fact.predicate,
                fact.object,
                source="inference",
                priority=0,
                reason=f"closure {premises}".strip(),
            )
            tms = getattr(self.facts, "tms", None)
            if tms is not None:
                tms.justify(
                    (fact.subject, fact.predicate, fact.object),
                    in_nodes=[tuple(premise) for premise in fact.premises],
                    source="inference",
                    rule="closure",
                    confidence=float(fact.confidence),
                )
            state.add_relation(
                Relation(
                    source=fact.subject,
                    target=fact.object,
                    relation_type="derived",
                    predicate=fact.predicate,
                    probability=float(fact.confidence),
                    origin="inference",
                    frame=fact.frame,
                )
            )
            added += 1
        if added:
            self.sync(state)
        return added

    # ── facts ───────────────────────────────────────────────────────────────

    def _write_decision(
        self,
        entity: str,
        attribute: str,
        value,
        source: str,
        priority: int,
        reliability: float,
        age_ratio: float,
        key_frequency: float | None,
        gate,
        gate_features,
        use_default_gate: bool,
    ) -> str:
        if gate is not None and gate_features is not None:
            return str(gate(gate_features))
        if self.write_policy is None or not use_default_gate:
            return "write"
        from pss.memory.active_policy import write_features

        current = self.resolve(entity, attribute)
        key = (entity, attribute)
        assertions = self.facts.assertions.get(key, [])
        conflict = 0.0 if current is None else float(current != value)
        novelty = 1.0 if current is None else 0.0
        # Unknown query frequency is treated as rare (0.0); callers that know
        # the application frequency should pass it explicitly.
        frequency = float(key_frequency) if key_frequency is not None else 0.0
        features = write_features(
            reliability=float(reliability),
            conflict=conflict,
            novelty=novelty,
            key_frequency=frequency,
            age_ratio=float(age_ratio),
            is_new=novelty,
            value_ratio=0.0,
        )
        return self.write_policy.decide(features, device="cpu")

    def assert_fact(
        self,
        entity: str,
        attribute: str,
        value,
        source: str = "runtime",
        priority: int = 0,
        reason: str = "",
        reliability: float = 1.0,
        age_ratio: float = 0.0,
        key_frequency: float | None = None,
        gate=None,
        gate_features=None,
        use_default_gate: bool = True,
    ) -> str:
        decision = self._write_decision(
            entity, attribute, value, source, priority,
            reliability, age_ratio, key_frequency,
            gate, gate_features, use_default_gate,
        )
        if decision != "write":
            self.write_log.append(
                {
                    "entity": entity,
                    "attribute": attribute,
                    "value": value,
                    "source": source,
                    "decision": decision,
                    "reliability": float(reliability),
                }
            )
            return decision
        self.facts.assert_fact(entity, attribute, value, source, priority, reason)
        return "write"

    def resolve(self, entity: str, attribute: str):
        return self.facts.resolve(entity, attribute)

    def conflicts(self) -> dict[tuple, list]:
        return self.facts.conflicts()

    def derive(self, entity: str, attribute: str):
        if self.rules is None:
            return None
        return self.rules.derive(self.facts, entity, attribute)

    def snapshot(self) -> dict:
        # TMS-backed stores expose a compact, self-contained token; the
        # legacy MultiSourceFactStore keeps the historical payload shape.
        if hasattr(self.facts, "snapshot") and hasattr(self.facts, "restore"):
            return {
                "fact_store": self.facts.snapshot(),
                "write_log": copy.deepcopy(self.write_log),
            }
        return copy.deepcopy(
            {
                "assertions": self.facts.assertions,
                "version": self.facts.version,
                "history": self.facts.history,
                "audit": self.facts.audit,
                "write_log": self.write_log,
            }
        )

    def restore(self, payload: dict) -> None:
        if "fact_store" in payload:
            self.facts.restore(payload["fact_store"])
            self.write_log = copy.deepcopy(payload.get("write_log", []))
            return
        self.facts.assertions = copy.deepcopy(payload["assertions"])
        self.facts.version = int(payload["version"])
        self.facts.history = copy.deepcopy(payload["history"])
        self.facts.audit = copy.deepcopy(payload["audit"])
        self.write_log = copy.deepcopy(payload.get("write_log", []))

    def sync(self, state: CognitiveState) -> CognitiveState:
        for (entity, attribute), assertions in self.facts.assertions.items():
            if not assertions:
                continue
            best = max(assertions, key=lambda a: (a.priority, a.timestamp))
            distinct = {a.value for a in assertions}
            state.set_fact(
                Fact(
                    entity=entity,
                    attribute=attribute,
                    value=best.value,
                    source=best.source,
                    priority=int(best.priority),
                    confidence=1.0 if len(distinct) == 1 else 0.5,
                    version=int(self.facts.version),
                )
            )
        return state

    # ── relations ───────────────────────────────────────────────────────────

    def add_geometry(self, instances: dict[str, dict], state: CognitiveState) -> int:
        records = self.rule_set.relations(instances)
        return self.add_symbolic(records, state)

    def add_symbolic(self, records: list[RelationRecord], state: CognitiveState) -> int:
        added = 0
        for record in records:
            self._remember(record)
            origin = (
                record.source
                if record.source in ("bayes_geometry", "hard_geometry")
                else "symbolic"
            )
            state.add_relation(
                Relation(
                    source=record.subject,
                    target=record.object or "world",
                    relation_type="symbolic",
                    predicate=record.predicate,
                    probability=float(record.confidence),
                    origin=origin,
                    frame=getattr(record, "frame", "world"),
                )
            )
            added += 1
        return added

    def add_learned(self, graph: SceneGraph, head, state: CognitiveState, threshold: float = 0.5) -> int:
        from pss.memory.typed_relations import write_relation_edges

        edges = write_relation_edges(graph, head, threshold=threshold)
        for edge in edges:
            self._add_relation(edge, state)
        return len(edges)

    def sync_graph(self, graph: SceneGraph, state: CognitiveState) -> int:
        """Copy learned relation edges already written into the scene graph."""
        from pss.reasoning.relations import RelationRecord

        added = 0
        for record in graph.get_relations():
            frame = str(record.get("frame", "world"))
            self._remember(
                RelationRecord(
                    subject=record["source"],
                    predicate=record["predicate"],
                    object=record["target"],
                    confidence=float(record.get("probability", 0.0)),
                    source="learned",
                    frame=frame,
                )
            )
            state.add_relation(
                Relation(
                    source=record["source"],
                    target=record["target"],
                    relation_type=str(record.get("type") or "learned"),
                    predicate=record["predicate"],
                    probability=float(record.get("probability", 0.0)),
                    origin="learned",
                    frame=frame,
                )
            )
            added += 1
        return added

    @staticmethod
    def _add_relation(edge, state: CognitiveState) -> None:
        state.add_relation(
            Relation(
                source=edge.source,
                target=edge.target,
                relation_type=edge.relation_type,
                predicate=edge.predicate,
                probability=float(edge.probability),
                origin="learned",
            )
        )


def components(entity_layer: EntityLayer, relation_layer: RelationFactLayer) -> dict:
    """Audit which learned defaults are active."""
    return {
        "relation_head": entity_layer.relation_head is not None,
        "active_policy": entity_layer.active_policy is not None,
        "write_policy": relation_layer.write_policy is not None,
        "fact_store": type(relation_layer.facts).__name__,
        "associator": getattr(entity_layer, "associator_name", "hand"),
        "relation_rules": {
            "version": int(relation_layer.rule_set.version),
            "source": relation_layer.rule_set.source,
            "thresholds": relation_layer.rule_set.snapshot(),
        },
        "fallback": {
            "relation_head": "symbolic records only" if entity_layer.relation_head is None else None,
            "active_policy": "confidence top-k" if entity_layer.active_policy is None else None,
            "write_policy": "write-all" if relation_layer.write_policy is None else None,
        },
    }
