"""Round-trip tests for the runtime <-> contracts bridge.

Mapping under test (see ``pss/runtime/state.py``):

* ``Entity``: id, pos+quat <-> pose (xyz + wxyz), category <-> prototype,
  scalar confidence <-> per-modality conf, attributes <-> state metadata.
* ``Relation``: source/target <-> subject/object, probability <-> confidence,
  relation_type/origin/frame and instance metadata <-> contract metadata.

Fields that exist on only one side must survive the trip through the reserved
metadata keys, never be silently dropped.
"""

from __future__ import annotations

import numpy as np

from pss.contracts import PUBLIC_DIM
from pss.contracts import Entity as ContractEntity
from pss.contracts import Relation as ContractRelation
from pss.runtime.state import Entity, Relation


def _unit() -> np.ndarray:
    vec = np.ones(PUBLIC_DIM)
    return vec / np.linalg.norm(vec)


def _runtime_entity() -> Entity:
    return Entity(
        id="cup_1",
        category="cup",
        pos=np.array([1.0, 2.0, 3.0]),
        quat=np.array([0.0, 1.0, 0.0, 0.0]),
        attributes={"color": "red", "unknown_field": 42},
        confidence=0.87,
        provenance={"source": "perception"},
        status="dormant",
        last_seen=5,
        observations=7,
        active=False,
    )


def test_entity_runtime_round_trip_is_lossless():
    entity = _runtime_entity()
    before = entity.to_dict()

    contract = entity.to_contract()
    back = Entity.from_contract(contract)

    # Every runtime field survives: attributes do not gain reserved keys when the
    # contract view is derived from a runtime-native entity.
    assert back.to_dict() == before
    assert back.attributes == entity.attributes
    assert np.array_equal(back.pos, entity.pos)
    assert np.array_equal(back.quat, entity.quat)
    assert back.confidence == entity.confidence
    assert back.provenance == entity.provenance
    assert back.status == entity.status
    assert back.last_seen == entity.last_seen
    assert back.observations == entity.observations
    assert back.active == entity.active
    # ``to_contract`` must not mutate the source or its serialization format.
    assert entity.to_dict() == before


def test_entity_to_contract_mapping():
    entity = _runtime_entity()
    contract = entity.to_contract()

    assert contract.id == entity.id
    assert np.array_equal(contract.pose[:3], entity.pos)
    assert np.array_equal(contract.pose[3:7], entity.quat)
    assert contract.prototype == entity.category
    assert contract.conf == {"runtime": entity.confidence}
    assert contract.provenance == entity.provenance
    assert contract.status == entity.status
    assert contract.last_seen == float(entity.last_seen)

    runtime_meta = contract.state["_pss_runtime"]
    assert runtime_meta["observations"] == entity.observations
    assert runtime_meta["active"] is entity.active
    assert runtime_meta["attributes"] == entity.attributes


def test_entity_contract_round_trip_preserves_contract_only_fields():
    contract = ContractEntity(
        id="bowl_1",
        pose=np.array([1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0]),
        slot=2,
        bound={"vision": _unit()},
        raw={"vision": _unit()},
        conf={"vision": 0.8},
        prototype="bowl",
        state={"note": "from-bank", "n": 3},
        parent="table",
        provenance={"source": "prototype_bank"},
        last_seen=3.7,
        status="dormant",
    )

    entity = Entity.from_contract(contract)

    assert entity.id == contract.id
    assert entity.category == contract.prototype
    assert np.array_equal(entity.pos, contract.pose[:3])
    assert np.array_equal(entity.quat, contract.pose[3:])
    assert entity.confidence == 0.8
    assert entity.last_seen == 4  # float -> int(rint)
    assert entity.provenance == contract.provenance
    assert entity.status == contract.status
    assert "_pss_contract" in entity.attributes

    back = entity.to_contract()
    assert back.id == contract.id
    assert np.array_equal(back.pose, contract.pose)
    assert back.slot == contract.slot
    assert back.parent == contract.parent
    assert back.prototype == contract.prototype
    assert back.conf == contract.conf
    assert back.last_seen == contract.last_seen
    assert np.array_equal(back.bound["vision"], contract.bound["vision"])
    assert np.array_equal(back.raw["vision"], contract.raw["vision"])
    # Unknown contract state keys are preserved; `_pss_runtime` is additive
    # metadata that carries the runtime-only fields.
    assert {k: v for k, v in back.state.items() if k != "_pss_runtime"} == contract.state
    assert "_pss_runtime" in back.state


def test_relation_runtime_round_trip_is_lossless():
    relation = Relation(
        source="cup_1",
        target="table_1",
        relation_type="symbolic",
        predicate="on",
        probability=0.7,
        origin="learned",
        frame="world",
    )
    before = relation.to_dict()

    contract = relation.to_contract()
    back = Relation.from_contract(contract)

    assert contract.subject == relation.source
    assert contract.object == relation.target
    assert contract.predicate == relation.predicate
    assert contract.confidence == relation.probability
    assert contract.metadata["relation_type"] == relation.relation_type
    assert contract.metadata["origin"] == relation.origin
    assert contract.metadata["frame"] == relation.frame
    assert back.to_dict() == before
    assert relation.to_dict() == before


def test_relation_instance_metadata_round_trips():
    relation = Relation(
        source="a",
        target="b",
        relation_type="contact_event",
        predicate="contact",
        probability=0.9,
        origin="contact_event",
    )
    # The event layer attaches instance-level carriers dynamically (see
    # pss/events/layer.py); they must not be lost.
    relation.attributes = {"evidence": [1, 2, 3]}
    relation.metadata = {"carrier": "event"}

    back = Relation.from_contract(relation.to_contract())

    assert back.attributes == {"evidence": [1, 2, 3]}
    assert back.metadata == {"carrier": "event"}


def test_relation_contract_round_trip_preserves_contract_only_fields():
    contract = ContractRelation(
        subject="a",
        predicate="in",
        object="b",
        confidence=0.5,
        bound_parts={"subj": _unit(), "rel": _unit(), "obj": _unit()},
        fact=_unit(),
        metadata={"extra": "kept"},
    )

    relation = Relation.from_contract(contract)
    assert relation.source == contract.subject
    assert relation.target == contract.object
    assert relation.predicate == contract.predicate
    assert relation.probability == contract.confidence
    assert "_pss_contract" in relation.metadata

    back = relation.to_contract()
    assert back.subject == contract.subject
    assert back.object == contract.object
    assert back.predicate == contract.predicate
    assert back.confidence == contract.confidence
    for key in ("subj", "rel", "obj"):
        assert np.array_equal(back.bound_parts[key], contract.bound_parts[key])
    assert np.array_equal(back.fact, contract.fact)
    # Unknown metadata keys survive the trip; bridge bookkeeping keys are additive.
    assert back.metadata["extra"] == contract.metadata["extra"]
    assert "runtime_metadata" in back.metadata
