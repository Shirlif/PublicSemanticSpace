"""L4: one registered reference per base-operator class.

The registry must stay importable, every duplicate entry point must emit a
``DeprecationWarning`` naming the reference, and the reference implementations
must remain warning-free.
"""

from __future__ import annotations

import importlib
import warnings

import numpy as np
import pytest

from pss.metrics.reference_impl import (
    DEPRECATED_ENTRY_POINTS,
    REFERENCE,
    deprecated,
    get_reference,
)


def _import_path(path: str):
    module_name, _, attr = path.partition(":")
    return getattr(importlib.import_module(module_name), attr)


@pytest.mark.parametrize("key", sorted(REFERENCE))
def test_registered_path_is_importable_and_callable(key):
    impl = get_reference(*key)
    assert callable(impl)
    assert impl is _import_path(REFERENCE[key])


def test_required_registry_entries():
    assert REFERENCE[("relations", "runtime")] == "pss.reasoning.relations:geometric_relations"
    assert REFERENCE[("relations", "evaluation")] == "pss.eval.spatial.predicates:relation"
    assert REFERENCE[("ece", "classification")] == "pss.metrics.calibration:_ece"
    assert REFERENCE[("fusion", "contact_event")] == "pss.events.fusion:fuse_events"
    assert REFERENCE[("fusion", "routing")] == "pss.routing.gate:fit_logistic_fusion"


def test_unknown_reference_raises_keyerror():
    with pytest.raises(KeyError):
        get_reference("no-such-concept", "runtime")


def test_bad_reference_attribute_raises_keyerror(monkeypatch):
    monkeypatch.setitem(REFERENCE, ("bogus", "scope"), "pss.metrics.calibration:__missing__")
    with pytest.raises(KeyError):
        get_reference("bogus", "scope")


@pytest.mark.parametrize("path", sorted(DEPRECATED_ENTRY_POINTS))
def test_deprecated_entry_points_exist(path):
    assert callable(_import_path(path))


def test_deprecated_warns_with_reference_and_scope():
    with pytest.warns(DeprecationWarning) as record:
        deprecated("relations", "evaluation", "pss.relations:relation_holds")
    message = str(record[0].message)
    assert "pss.eval.spatial.predicates:relation" in message
    assert "evaluation" in message


@pytest.mark.parametrize("key", sorted(REFERENCE))
def test_deprecated_is_silent_for_every_registered_reference(key):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        deprecated(*key, REFERENCE[key])


# ---------------------------------------------------------------------------
# Duplicate public entry points warn when called.


def test_relation_holds_warns():
    from pss.relations import RelObject, relation_holds

    a = RelObject("a", [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], [0.1, 0.1, 0.1])
    b = RelObject("b", [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], [0.1, 0.1, 0.1])
    with pytest.warns(DeprecationWarning, match="pss.eval.spatial.predicates:relation"):
        assert relation_holds(a, "left_of", b) is True


def test_fuse_scores_warns():
    from pss.prototypes.scorers import fuse_scores

    scores = {"m1": np.array([[1.0, 0.0], [0.0, 1.0]])}
    with pytest.warns(DeprecationWarning, match="pss.routing.gate:fit_logistic_fusion"):
        fused = fuse_scores(scores, {"m1": 1.0})
    assert fused.shape == (2, 2)


def test_fused_similarity_warns():
    from types import SimpleNamespace

    from pss.prototypes.tree import _fused_similarity

    bank = SimpleNamespace(protos={"m": np.eye(2)})
    with pytest.warns(DeprecationWarning, match="pss.routing.gate:fit_logistic_fusion"):
        similarity = _fused_similarity(bank)
    assert similarity.shape == (2, 2)


def test_calibrated_scores_warns():
    from pss.projection.calibration import calibrated_scores

    with pytest.warns(DeprecationWarning, match="pss.routing.gate:fit_logistic_fusion"):
        scores = calibrated_scores({}, {}, {})
    assert scores.size == 0


# ---------------------------------------------------------------------------
# Reference implementations stay warning-free.


def test_reference_geometric_relations_is_quiet():
    from pss.reasoning.relations import geometric_relations

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert geometric_relations({}) == []


def test_reference_ece_is_quiet():
    from pss.metrics.calibration import _ece

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        value = _ece(np.array([0.5]), np.array([1.0]))
    assert value >= 0.0


def test_reference_predicates_relation_is_quiet():
    from pss.eval.spatial.predicates import relation
    from pss.eval.spatial.schema import Camera, ObjectSpec, Scene

    def obj(name, x):
        return ObjectSpec(name, "box", (x, 0.0, 0.0), (0.1, 0.1, 0.1))

    scene = Scene(
        "scene",
        (obj("a", 0.0), obj("b", 1.0)),
        (Camera("cam0", (0.0, -2.0, 0.0), (0.0, 0.0, 0.0)),),
        (-2.0, 2.0, -2.0, 2.0),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert relation(scene, scene.obj("a"), scene.obj("b"), "left_of") is True
