"""Scene graph, multi-object tracking, and working memory (Phase 6).

Public names are resolved lazily through PEP 562 module ``__getattr__`` so that
``import pss.memory`` works with only the base dependencies (numpy + PyYAML).
Symbols backed by the training stack (torch/scipy) or the simulation stack
(mujoco) are imported on first access; ``from pss.memory import Tracker`` and
the other historical import forms keep working unchanged.

A missing optional dependency is *not* swallowed: accessing such a symbol raises
the real ``ModuleNotFoundError`` naming the module that is missing.
"""

from __future__ import annotations

import importlib

# name -> submodule that defines it.  Modules that need an optional stack:
#   active_policy / learned_metric / typed_relations -> torch (learned_metric
#   also imports scipy and pss.sim.scene -> mujoco)
#   tracking / decomposition -> torch through their transitive imports
_EXPORTS = {
    "ActiveSetPolicy": ".active_policy",
    "AttentionScheduler": ".working",
    "DecompositionRule": ".decomposition",
    "FragmentHypothesis": ".decomposition",
    "HybridRelationMatcher": ".typed_relations",
    "LearnedMetricReID": ".learned_metric",
    "MetricEmbedding": ".learned_metric",
    "RelationAwareGraphMatcher": ".typed_relations",
    "RelationEdge": ".typed_relations",
    "SceneGraph": ".scene_graph",
    "SpatialIndex": ".scene_graph",
    "SpatialRelationHead": ".typed_relations",
    "Track": ".scene_graph",
    "Tracker": ".tracking",
    "TrackerConfig": ".tracking",
    "TypedRelationHead": ".typed_relations",
    "WorkingMemory": ".working",
    "WritePolicy": ".active_policy",
    "calibrate_margin": ".active_policy",
    "evaluate_relation_head": ".typed_relations",
    "evaluate_relation_matcher": ".typed_relations",
    "select_active": ".active_policy",
    "train_active_policy": ".active_policy",
    "train_relation_head": ".typed_relations",
    "train_relation_matcher": ".typed_relations",
    "train_write_policy": ".active_policy",
    "write_relation_edges": ".typed_relations",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    module_path = _EXPORTS.get(name)
    if module_path is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_path, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))
