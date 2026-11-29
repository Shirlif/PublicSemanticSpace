"""Typed cognitive state for the PSS runtime (Phase 16).

This is the layer the architecture document calls the "cognitive runtime":
entities, relations, facts, goals, plans, uncertainty and audit, with explicit
versions and snapshots. Perception, relations and outputs are services over
this state; none of them own state directly.

The state is deliberately serializable and auditable. ``to_entities`` /
``to_relations`` / ``to_facts`` are the only views the output heads and tools
consume.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import numpy as np

STATUSES = ("active", "dormant", "missing", "historical")

# ── contract bridge ─────────────────────────────────────────────────────────
# Runtime state stores physical fields (pos/quat, category, scalar confidence);
# ``pss.contracts`` stores public-space fields (pose, prototype, per-modality
# confidence).  ``Entity.to_contract`` / ``Entity.from_contract`` (and the
# Relation equivalents) move between them without changing either dataclass or
# its serialization format.  Fields that exist on only one side are preserved
# in the two reserved keys below, so a round trip never silently drops data.
#
#   runtime.Entity            <->  pss.contracts.Entity
#   id                             id
#   pos[:3] + quat[:4]             pose            (xyz then wxyz quaternion)
#   category                       prototype
#   confidence                     conf["runtime"] (or the stashed conf dict)
#   attributes                     state["_pss_runtime"]["attributes"]
#   provenance                     provenance
#   status                         status
#   last_seen (int)                last_seen (float)
#   observations / active          state["_pss_runtime"]
#   slot / bound / raw / parent    attributes["_pss_contract"]
#
#   runtime.Relation          <->  pss.contracts.Relation
#   source                         subject
#   target                         object
#   predicate                      predicate
#   probability                    confidence
#   relation_type / origin / frame metadata["relation_type"|"origin"|"frame"]
#   metadata / attributes          metadata["runtime_metadata"|"runtime_attributes"]
#   bound_parts / fact             metadata["_pss_contract"]
_PSS_CONTRACT_KEY = "_pss_contract"
_PSS_RUNTIME_KEY = "_pss_runtime"


class ContractRow(dict):
    """A ``PSSState`` row that carries its ``pss.contracts`` object.

    ``CognitiveState.to_pss_state`` is the production boundary between the
    runtime's physical state and the public-space contract.  Rows remain
    ``dict`` subclasses so every existing consumer (language head, tools,
    ``json`` serialization) keeps plain dict access and the exact keys the
    runtime already emitted.  The contract view produced by ``to_contract`` is
    attached as ``row.contract`` instead of a dict value, because contract
    objects hold numpy arrays and embedding one in the dict would break
    ``PSSState.to_json``.

    ``row.contract`` is the lossless ``pss.contracts.Entity`` /
    ``pss.contracts.Relation``; ``Entity.from_contract(row.contract).to_dict()``
    reproduces the row.  Type checks therefore no longer see a bare dict.
    """

    __slots__ = ("contract",)

    def __init__(self, values, contract):
        super().__init__(values)
        self.contract = contract

    def __reduce__(self):
        # Keep pickling/deepcopy behavior: a dict subclass with __slots__ is
        # otherwise pickled without the contract attribute.
        return (type(self), (dict(self), self.contract))


def _contract_row(values: dict, contract) -> ContractRow:
    return ContractRow(values, contract)


def _contract_equal(left: Any, right: Any) -> bool:
    """Structural equality that understands nested numpy arrays."""
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        try:
            return bool(np.array_equal(np.asarray(left), np.asarray(right)))
        except (TypeError, ValueError):
            return False
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _contract_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            _contract_equal(a, b) for a, b in zip(left, right)
        )
    try:
        return bool(left == right)
    except (TypeError, ValueError):
        return False


@dataclass
class Entity:
    id: str
    category: str | None
    pos: np.ndarray
    quat: np.ndarray
    attributes: dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
    provenance: dict = field(default_factory=dict)
    status: str = "active"
    last_seen: int = 0
    observations: int = 1
    active: bool = True

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "category": self.category,
            "pos": [round(float(x), 3) for x in np.asarray(self.pos)[:3]],
            "quat": [round(float(x), 3) for x in np.asarray(self.quat)[:4]],
            "attributes": dict(self.attributes),
            "confidence": round(float(self.confidence), 3),
            "provenance": dict(self.provenance),
            "status": self.status,
            "last_seen": int(self.last_seen),
            "observations": int(self.observations),
            "active": bool(self.active),
        }

    def to_contract(self):
        """Return the ``pss.contracts.Entity`` view of this entity.

        ``pos`` and ``quat`` are packed into a 7-D ``pose`` (xyz + wxyz).
        Runtime-only data is stored under ``state["_pss_runtime"]``; contract
        data stashed by :meth:`from_contract` is restored from
        ``attributes["_pss_contract"]``.  Imported by name to avoid a
        runtime <-> contracts import cycle.
        """
        from pss.contracts import Entity as ContractEntity

        origin = self.attributes.get(_PSS_CONTRACT_KEY)
        origin = origin if isinstance(origin, dict) else {}
        pos = np.asarray(self.pos, dtype=float).reshape(-1)
        quat = np.asarray(self.quat, dtype=float).reshape(-1)
        pose = np.concatenate([pos[:3], quat[:4]])
        if "pose" in origin:
            pose = origin["pose"]
        state = copy.deepcopy(origin.get("state") or {})
        state[_PSS_RUNTIME_KEY] = {
            "category": self.category,
            "pos": pos.copy(),
            "quat": quat.copy(),
            "confidence": float(self.confidence),
            "observations": int(self.observations),
            "active": bool(self.active),
            "attributes": copy.deepcopy(self.attributes),
        }
        if "conf" in origin:
            conf = copy.deepcopy(origin["conf"])
        else:
            conf = {"runtime": float(self.confidence)}
        return ContractEntity(
            id=str(self.id),
            pose=None if pose is None else np.asarray(pose, dtype=float).copy(),
            slot=origin.get("slot"),
            bound=copy.deepcopy(origin.get("bound") or {}),
            raw=copy.deepcopy(origin.get("raw") or {}),
            conf=conf,
            prototype=origin.get("prototype", self.category),
            state=state,
            parent=origin.get("parent"),
            provenance=copy.deepcopy(self.provenance),
            last_seen=origin.get("last_seen", float(self.last_seen)),
            status=self.status,
        )

    @classmethod
    def from_contract(cls, contract) -> "Entity":
        """Build a runtime entity from a ``pss.contracts.Entity``.

        Contract-only fields (``slot``/``bound``/``raw``/``parent`` and any
        ``conf``/``state``/``prototype``/``pose``/``last_seen`` value the
        runtime fields cannot reproduce) are stashed under
        ``attributes["_pss_contract"]`` so :meth:`to_contract` is lossless.
        """
        state = dict(getattr(contract, "state", None) or {})
        runtime_meta = state.get(_PSS_RUNTIME_KEY)
        pose = (
            np.asarray(contract.pose, dtype=float).reshape(-1)
            if contract.pose is not None
            else np.zeros(0, dtype=float)
        )
        if isinstance(runtime_meta, dict):
            raw_pos = runtime_meta.get("pos")
            raw_quat = runtime_meta.get("quat")
            pos = (
                np.asarray(raw_pos, dtype=float).reshape(-1)
                if raw_pos is not None
                else (pose[:3].copy() if pose.size >= 3 else pose.copy())
            )
            quat = (
                np.asarray(raw_quat, dtype=float).reshape(-1)
                if raw_quat is not None
                else (
                    pose[3:7].copy()
                    if pose.size >= 7
                    else np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
                )
            )
            category = runtime_meta.get("category", contract.prototype)
            confidence = float(runtime_meta.get("confidence", 1.0))
            observations = int(runtime_meta.get("observations", 1))
            active = bool(runtime_meta.get("active", True))
            attributes = copy.deepcopy(runtime_meta.get("attributes") or {})
        else:
            pos = pose[:3].copy() if pose.size >= 3 else pose.copy()
            quat = (
                pose[3:7].copy()
                if pose.size >= 7
                else np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
            )
            category = contract.prototype
            conf_values = [float(v) for v in (contract.conf or {}).values()]
            confidence = float(np.mean(conf_values)) if conf_values else 1.0
            observations = 1
            active = True
            attributes = {}

        entity = cls(
            id=str(contract.id),
            category=category,
            pos=pos,
            quat=quat,
            attributes=attributes,
            confidence=confidence,
            provenance=copy.deepcopy(dict(contract.provenance or {})),
            status=contract.status,
            last_seen=int(round(float(contract.last_seen))),
            observations=observations,
            active=active,
        )

        # Stash anything ``to_contract`` could not rebuild from runtime fields.
        expected = entity.to_contract()
        origin = dict(attributes.get(_PSS_CONTRACT_KEY) or {})
        for field_name in (
            "pose",
            "slot",
            "bound",
            "raw",
            "conf",
            "prototype",
            "state",
            "parent",
            "last_seen",
        ):
            if not _contract_equal(
                getattr(contract, field_name), getattr(expected, field_name)
            ):
                origin[field_name] = copy.deepcopy(getattr(contract, field_name))
        if origin:
            entity.attributes[_PSS_CONTRACT_KEY] = origin
        return entity


@dataclass
class Relation:
    source: str
    target: str
    relation_type: str
    predicate: str
    probability: float = 1.0
    origin: str = "symbolic"  # symbolic | learned | inference
    frame: str = "world"

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "target": self.target,
            "type": self.relation_type,
            "predicate": self.predicate,
            "probability": round(float(self.probability), 3),
            "origin": self.origin,
            "frame": self.frame,
        }

    def to_contract(self):
        """Return the ``pss.contracts.Relation`` view of this relation.

        ``source``/``target`` map to ``subject``/``object`` and ``probability``
        to ``confidence``.  Edge type, origin and frame (plus any instance-level
        ``metadata``/``attributes`` attached by the event layer) are kept in the
        contract's ``metadata`` extension channel.  Contract-only
        ``bound_parts``/``fact`` stashed by :meth:`from_contract` are restored.
        """
        from pss.contracts import Relation as ContractRelation

        metadata = {
            "relation_type": self.relation_type,
            "origin": self.origin,
            "frame": self.frame,
        }
        runtime_meta = getattr(self, "metadata", None)
        runtime_attrs = getattr(self, "attributes", None)
        if isinstance(runtime_meta, dict) and runtime_meta:
            metadata["runtime_metadata"] = copy.deepcopy(runtime_meta)
        if isinstance(runtime_attrs, dict) and runtime_attrs:
            metadata["runtime_attributes"] = copy.deepcopy(runtime_attrs)

        origin = {}
        if isinstance(runtime_meta, dict):
            stored = runtime_meta.get(_PSS_CONTRACT_KEY)
            if isinstance(stored, dict):
                origin = stored
        extra_meta = origin.get("metadata_extra")
        if isinstance(extra_meta, dict):
            for key, value in copy.deepcopy(extra_meta).items():
                metadata.setdefault(key, value)
        bound_parts = {
            key: np.asarray(vec, dtype=float).copy()
            for key, vec in (origin.get("bound_parts") or {}).items()
        }
        fact = origin.get("fact")
        return ContractRelation(
            subject=self.source,
            predicate=self.predicate,
            object=self.target,
            confidence=float(self.probability),
            bound_parts=bound_parts,
            fact=None if fact is None else np.asarray(fact, dtype=float).copy(),
            metadata=metadata,
        )

    @classmethod
    def from_contract(cls, contract) -> "Relation":
        """Build a runtime relation from a ``pss.contracts.Relation``.

        Edge type/origin/frame come from ``contract.metadata`` (falling back to
        neutral defaults).  Contract-only ``bound_parts``/``fact`` and metadata
        keys that do not map to a runtime field are stashed under
        ``metadata["_pss_contract"]`` so the conversion is lossless.
        """
        metadata = dict(getattr(contract, "metadata", None) or {})
        stored_runtime = metadata.get("runtime_metadata")
        runtime_meta = (
            copy.deepcopy(stored_runtime) if isinstance(stored_runtime, dict) else {}
        )
        known = {
            "relation_type",
            "origin",
            "frame",
            "runtime_metadata",
            "runtime_attributes",
            _PSS_CONTRACT_KEY,
        }
        extra_meta = {
            key: copy.deepcopy(value) for key, value in metadata.items() if key not in known
        }
        contract_extra = {}
        if extra_meta:
            contract_extra["metadata_extra"] = extra_meta
        if contract.bound_parts:
            contract_extra["bound_parts"] = {
                key: np.asarray(vec, dtype=float).copy()
                for key, vec in contract.bound_parts.items()
            }
        if contract.fact is not None:
            contract_extra["fact"] = np.asarray(contract.fact, dtype=float).copy()
        if contract_extra:
            runtime_meta[_PSS_CONTRACT_KEY] = contract_extra

        relation = cls(
            source=contract.subject,
            target=contract.object,
            relation_type=str(metadata.get("relation_type", "contract")),
            predicate=contract.predicate,
            probability=float(contract.confidence),
            origin=str(metadata.get("origin", "contract")),
            frame=str(metadata.get("frame", "world")),
        )
        if runtime_meta:
            relation.metadata = runtime_meta
        runtime_attrs = metadata.get("runtime_attributes")
        if runtime_attrs:
            relation.attributes = copy.deepcopy(runtime_attrs)
        return relation


@dataclass
class Fact:
    entity: str
    attribute: str
    value: Any
    source: str = "runtime"
    priority: int = 0
    confidence: float = 1.0
    version: int = 0

    def to_dict(self) -> dict:
        return {
            "entity": self.entity,
            "attribute": self.attribute,
            "value": self.value,
            "source": self.source,
            "priority": int(self.priority),
            "confidence": round(float(self.confidence), 3),
            "version": int(self.version),
        }


@dataclass
class Goal:
    id: str
    facts: frozenset[tuple] = frozenset()
    description: str = ""
    priority: int = 0
    relation: tuple | None = None  # (source, target, predicate)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "facts": [list(f) for f in sorted(self.facts)],
            "relation": list(self.relation) if self.relation else None,
            "description": self.description,
            "priority": int(self.priority),
        }


@dataclass
class Plan:
    id: str
    goal_id: str
    actions: list[str]
    states: list[frozenset]
    confidence: float = 1.0
    audit_version: int = 0
    reason: str = ""
    operator_version: int = 1

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "goal_id": self.goal_id,
            "actions": list(self.actions),
            "n_states": len(self.states),
            "confidence": round(float(self.confidence), 3),
            "audit_version": int(self.audit_version),
            "operator_version": int(self.operator_version),
            "reason": self.reason,
        }


@dataclass
class UncertaintyReport:
    object_confidence: dict[str, float] = field(default_factory=dict)
    modality_reliability: dict[str, float] = field(default_factory=dict)
    fact_conflicts: list[dict] = field(default_factory=list)
    relation_conflicts: list[dict] = field(default_factory=list)
    missing_modalities: dict[str, list[str]] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)
    recommendation: str = "accept"  # accept | review | abstain | replan

    def to_dict(self) -> dict:
        return {
            "object_confidence": dict(self.object_confidence),
            "modality_reliability": dict(self.modality_reliability),
            "fact_conflicts": list(self.fact_conflicts),
            "relation_conflicts": list(self.relation_conflicts),
            "missing_modalities": dict(self.missing_modalities),
            "flags": list(self.flags),
            "recommendation": self.recommendation,
        }


@dataclass
class AuditEntry:
    version: int
    action: str
    target: str
    before: Any = None
    after: Any = None
    actor: str = "runtime"
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "version": int(self.version),
            "action": self.action,
            "target": self.target,
            "before": self.before,
            "after": self.after,
            "actor": self.actor,
            "reason": self.reason,
        }


class CognitiveState:
    """Typed state with versions and snapshots.

    Every mutation is committed through ``PSSRuntime`` (which appends a
    snapshot and an audit entry). Direct mutation is possible but then the
    caller owns versioning.
    """

    def __init__(self, history=None):
        self.entities: dict[str, Entity] = {}
        self.relations: list[Relation] = []
        self.facts: dict[tuple[str, str], Fact] = {}
        self.goals: dict[str, Goal] = {}
        self.plans: dict[str, Plan] = {}
        self.uncertainty: UncertaintyReport | None = None
        self.audit: list[AuditEntry] = []
        self.version: int = 0
        self.snapshots: list[dict] = [self._snapshot()]
        if history is None:
            from pss.reasoning.queries import TemporalHistory

            history = TemporalHistory()
        self.history = history

    # ── snapshots / versions ────────────────────────────────────────────────

    def _snapshot(self) -> dict:
        return {
            "entities": copy.deepcopy(self.entities),
            "relations": copy.deepcopy(self.relations),
            "facts": copy.deepcopy(self.facts),
            "goals": copy.deepcopy(self.goals),
            "plans": copy.deepcopy(self.plans),
            "uncertainty": copy.deepcopy(self.uncertainty),
            "audit": copy.deepcopy(self.audit),
            "version": self.version,
        }

    def commit(self, action: str, target: str, before=None, after=None, actor="runtime", reason="") -> int:
        previous = self.snapshots[-1]["facts"] if self.snapshots else {}
        before_facts = {
            (fact.entity, fact.attribute, fact.value) for fact in previous.values()
        }
        self.version += 1
        entry = AuditEntry(self.version, action, target, before, after, actor, reason)
        self.audit.append(entry)
        after_facts = self.fact_set()
        self.snapshots.append(self._snapshot())
        self.history.record(
            float(self.version),
            after_facts,
            removed=before_facts - after_facts,
        )
        return self.version

    def fact_at(self, version: int) -> set[tuple]:
        """Facts as they stood at ``version``, from the temporal history."""
        return self.history.at(float(version)).facts()

    def rollback(self, version: int) -> None:
        if version < 0 or version >= len(self.snapshots):
            raise IndexError(f"unknown version {version}")
        payload = copy.deepcopy(self.snapshots[version])
        self.entities = payload["entities"]
        self.relations = payload["relations"]
        self.facts = payload["facts"]
        self.goals = payload["goals"]
        self.plans = payload["plans"]
        self.uncertainty = payload["uncertainty"]
        # Audit is append-only: rollback restores state fields but deliberately
        # does not truncate the audit log.  Restoring ``payload["audit"]`` would
        # let a later rollback erase a permission_denied entry, which is a
        # tamper-evidence hole (U5 primary completeness 0.800).
        self.version = payload["version"]
        self.audit.append(
            AuditEntry(self.version, "rollback", f"v{version}", None, None, "runtime", f"to v{version}")
        )
        self.snapshots.append(self._snapshot())

    # ── queries ─────────────────────────────────────────────────────────────

    def add_entity(self, entity: Entity) -> None:
        self.entities[entity.id] = entity

    def add_relation(self, relation: Relation) -> None:
        for i, existing in enumerate(self.relations):
            if (
                existing.source == relation.source
                and existing.target == relation.target
                and existing.relation_type == relation.relation_type
                and existing.predicate == relation.predicate
            ):
                self.relations[i] = relation
                return
        self.relations.append(relation)

    def set_fact(self, fact: Fact) -> None:
        self.facts[(fact.entity, fact.attribute)] = fact

    def get_fact(self, entity: str, attribute: str) -> Fact | None:
        return self.facts.get((entity, attribute))

    def query_entities(self, category=None, status=None) -> list[Entity]:
        return [
            e
            for e in self.entities.values()
            if (category is None or e.category == category)
            and (status is None or e.status == status)
        ]

    def query_relations(self, source=None, target=None, predicate=None) -> list[Relation]:
        return [
            r
            for r in self.relations
            if (source is None or r.source == source)
            and (target is None or r.target == target)
            and (predicate is None or r.predicate == predicate)
        ]

    def fact_set(self) -> set[tuple]:
        return {(f.entity, f.attribute, f.value) for f in self.facts.values()}

    # ── views for output heads / tools ─────────────────────────────────────

    def to_pss_state(self, active_ids: list[str] | None = None):
        """Return the structured state consumed by the output heads/tools.

        This is the contract boundary: every object/relation row is a
        :class:`ContractRow` that keeps the historical dict payload (so
        ``pss/heads/text/structured.py`` keeps working unchanged) and carries
        the ``pss.contracts`` object as ``row.contract``.  ``to_contract()`` is
        called for every entity and relation here, so no bare dict entity
        escapes the runtime.  The same contract objects are also exposed on the
        returned ``PSSState`` as ``.contracts = {"entities": [...],
        "relations": [...]}``; that sidecar is not part of ``to_dict()``, so
        JSON serialization is unaffected.
        """
        from pss.heads.text import PSSState

        entities = []
        entity_contracts = []
        for entity in self.entities.values():
            contract = entity.to_contract()
            entity_contracts.append(contract)
            entities.append(_contract_row(entity.to_dict(), contract))
        relations = []
        relation_contracts = []
        for relation in self.relations:
            contract = relation.to_contract()
            relation_contracts.append(contract)
            relations.append(_contract_row(relation.to_dict(), contract))
        facts = [f.to_dict() for f in self.facts.values()]
        audit = [e.to_dict() for e in self.audit[-20:]]
        result = PSSState(
            objects=entities,
            relations=relations,
            facts=facts,
            audit=audit,
            memory={"active_ids": list(active_ids or []), "n_objects": len(entities)},
            uncertainty=self.uncertainty.to_dict() if self.uncertainty else {},
        )
        # Explicit sidecar for callers that want the contracts only.  Added
        # dynamically because PSSState lives in the output-head package.
        result.contracts = {
            "entities": entity_contracts,
            "relations": relation_contracts,
        }
        return result

    def summary(self) -> dict:
        return {
            "version": int(self.version),
            "entities": len(self.entities),
            "relations": len(self.relations),
            "facts": len(self.facts),
            "goals": len(self.goals),
            "plans": len(self.plans),
            "audit": len(self.audit),
            "uncertainty": self.uncertainty.to_dict() if self.uncertainty else None,
        }
