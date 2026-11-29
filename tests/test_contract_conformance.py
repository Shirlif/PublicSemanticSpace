"""Contract conformance at the runtime -> output-head state boundary.

``CognitiveState.to_pss_state`` is the production boundary: entities and
relations must leave the runtime as ``pss.contracts`` objects (or as rows that
carry them and round-trip losslessly), never as bare dicts.  The dict payload
must stay intact because ``pss/heads/text/structured.py`` reads it by key and
``PSSState.to_json`` serializes it.
"""

from __future__ import annotations

import json

import numpy as np

from pss.contracts import Entity as ContractEntity
from pss.contracts import Relation as ContractRelation
from pss.memory.perception import Observation
from pss.reasoning.relations.rules import RelationRuleSet
from pss.runtime import EntityLayer, PSSRuntime, RelationFactLayer
from pss.runtime.state import ContractRow, Entity as RuntimeEntity
from pss.runtime.state import Relation as RuntimeRelation


def _obs(gt, pos, category, frame=0):
    return Observation(
        gt_id=gt,
        pos=np.asarray(pos, dtype=float),
        quat=np.array([1.0, 0.0, 0.0, 0.0]),
        appearance=np.eye(3)[0],
        raw={"vision": np.ones(4), "geometry": np.ones(4), "tactile": np.ones(4)},
        confidence=0.9,
        category=category,
        frame=frame,
        gt_category=category,
    )


def _runtime() -> PSSRuntime:
    """A runtime with no checkpoint dependency (explicit fallback layers)."""
    return PSSRuntime(
        entity_layer=EntityLayer(
            use_default_relations=False,
            use_default_active=False,
        ),
        relation_layer=RelationFactLayer(
            rule_set=RelationRuleSet(),
            use_default_write=False,
        ),
        audit=False,
        uncertainty_enabled=True,
    )


def _ingested_state():
    runtime = _runtime()
    runtime.ingest(
        [
            _obs("cup", [0.0, 0.0, 0.0], "cup"),
            _obs("bowl", [5.0, 5.0, 5.0], "bowl"),
        ],
        frame=0,
    )
    ids = sorted(runtime.state.entities)
    assert len(ids) == 2
    runtime.state.add_relation(
        RuntimeRelation(
            source=ids[0],
            target=ids[1],
            relation_type="symbolic",
            predicate="near",
            probability=0.8,
            origin="symbolic",
        )
    )
    runtime.state.commit("add_relation", f"{ids[0]}->{ids[1]}")
    return runtime.state, ids


def test_to_pss_state_rows_carry_contract_objects():
    state, ids = _ingested_state()
    pss_state = state.to_pss_state(active_ids=ids)

    assert pss_state.objects and pss_state.relations
    for row in pss_state.objects:
        # Not a bare dict: the boundary attaches the contract view.
        assert type(row) is not dict
        assert isinstance(row, ContractRow)
        assert isinstance(row.contract, ContractEntity)
        assert row.contract.id == row["id"]
        assert row.contract.prototype == row["category"]
        # Lossless: the contract rebuilds exactly the dict payload.
        assert RuntimeEntity.from_contract(row.contract).to_dict() == dict(row)

    for row in pss_state.relations:
        assert type(row) is not dict
        assert isinstance(row, ContractRow)
        assert isinstance(row.contract, ContractRelation)
        assert row.contract.subject == row["source"]
        assert row.contract.object == row["target"]
        assert RuntimeRelation.from_contract(row.contract).to_dict() == dict(row)

    # Explicit sidecar for callers that only want contracts.
    assert pss_state.contracts["entities"] == [r.contract for r in pss_state.objects]
    assert pss_state.contracts["relations"] == [r.contract for r in pss_state.relations]


def test_to_pss_state_keeps_downstream_dict_keys_and_json():
    state, ids = _ingested_state()
    pss_state = state.to_pss_state(active_ids=ids)

    entity = next(iter(state.entities.values()))
    relation = state.relations[0]
    assert set(pss_state.objects[0]) == set(entity.to_dict())
    assert set(pss_state.relations[0]) == set(relation.to_dict())
    assert pss_state.memory["active_ids"] == ids
    assert pss_state.memory["n_objects"] == len(pss_state.objects)

    # The language head/tools consume ``to_context``/``to_json``; attaching the
    # contract must not leak numpy arrays into JSON.
    payload = json.loads(pss_state.to_json())
    assert [row["id"] for row in payload["objects"]] == sorted(
        row["id"] for row in pss_state.objects
    )
    assert "contract" not in payload["objects"][0]
    assert payload["relations"][0]["predicate"] == "near"
    assert pss_state.to_context()


def test_contract_row_survives_deepcopy_and_dict_conversion():
    row = ContractRow({"id": "a", "category": "cup"}, contract="sentinel")
    copy = __import__("copy").deepcopy(row)
    assert isinstance(copy, ContractRow)
    assert copy.contract == "sentinel"
    assert dict(copy) == {"id": "a", "category": "cup"}
