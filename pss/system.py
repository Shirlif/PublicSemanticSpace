"""The default PSS system, assembled from the runtime's current defaults.

This module is the single place that answers two questions:

* what does the *default* PSS cognitive runtime contain, and
* which modules exist but are deliberately **not** on the default path.

It does not implement any layer.  ``build_default_runtime`` delegates to the
existing :class:`pss.runtime.PSSRuntime` constructor, whose no-argument form
already selects the current defaults:

* ``EntityLayer`` with the learned relation head and active-set policy
  (falling back to symbolic records / confidence top-k only when the
  checkpoints are absent and ``PSS_ALLOW_FALLBACK=1``),
* ``RelationFactLayer`` with the learned write gate,
* ``UncertaintyService``, ``RuntimePlanner`` and ``OutputRouter``,
* ``CognitiveState`` with auditing enabled.

Optional research layers (contact events, the authority gate, the 3D scene
model and the boundary calibrators) are listed in :data:`DEFAULT_EXTENSIONS`
with one-line reasons.  Adding one of them to the default path is a deliberate
architecture change, not an import away.
"""

from __future__ import annotations

from typing import Any

import pss

# Modules that exist in the tree but are intentionally *not* wired into the
# default runtime.  Each name is explained once in ``EXTENSION_REASONS``.
#
# contact_event                  -> pss.events (C1-C5, opt-in, needs event data)
# task_routing_authority_gate    -> pss.routing.gate (opt-in, vote wins on OOD)
# scene_3d                       -> pss.scene (S1 benchmark, separate from 1D rules)
# boundary_prior                 -> pss.reasoning.relations.*_boundary (diagnostic)
DEFAULT_EXTENSIONS: tuple[str, ...] = (
    "contact_event",
    "task_routing_authority_gate",
    "scene_3d",
    "boundary_prior",
)

EXTENSION_REASONS: dict[str, str] = {
    "contact_event": (
        "pss.events is the opt-in C1-C5 contact-event layer; no default runtime "
        "path imports it and it needs contact-event datasets."
    ),
    "task_routing_authority_gate": (
        "pss.routing.gate is opt-in: the R4b comparison found a plain vote "
        "transfers better, so the default fusion stays a uniform vote."
    ),
    "scene_3d": (
        "pss.scene is the S1 3D scene model/benchmark, kept separate from the "
        "versioned 1D relation rules that the runtime uses by default."
    ),
    "boundary_prior": (
        "the Bayes/KDE boundary calibrators in pss.reasoning.relations are "
        "diagnostic ceilings for the boundary benchmark, not runtime components."
    ),
}

# The components the no-argument ``PSSRuntime()`` enables.  Kept descriptive
# (rather than imported) so ``describe_default`` stays cheap and importable in
# environments without torch/checkpoints.
DEFAULT_COMPONENTS: tuple[str, ...] = (
    "EntityLayer (persistent slots, learned relation head, learned active-set policy)",
    "RelationFactLayer (typed relations, versioned facts, learned write gate)",
    "UncertaintyService (conflict flags / abstention)",
    "RuntimePlanner (goal -> plan)",
    "OutputRouter (action / language / safety)",
    "CognitiveState (versioned, audited)",
)

DEFAULT_RUNTIME_OPTIONS: dict[str, Any] = {
    "audit": True,
    "uncertainty_enabled": True,
    "use_default_relations": True,
    "use_default_active": True,
    "use_default_write": True,
    "permissions": "admin",
}


def build_default_runtime(**overrides: Any):
    """Build the default runtime through the existing ``PSSRuntime`` entry.

    ``overrides`` are forwarded verbatim to :class:`pss.runtime.PSSRuntime`,
    so experiments can flip one option (for example ``audit=False``) without
    re-implementing the layers.  Unknown keywords raise the constructor's own
    ``TypeError`` instead of being silently ignored.
    """
    from pss.runtime import PSSRuntime

    return PSSRuntime(**overrides)


def describe_default() -> dict[str, Any]:
    """Return the default components, excluded extensions and package version."""
    version = getattr(pss, "__version__", None) or "unknown"
    return {
        "version": version,
        "components": list(DEFAULT_COMPONENTS),
        "default_options": dict(DEFAULT_RUNTIME_OPTIONS),
        "extensions": [
            {"module": name, "reason": EXTENSION_REASONS[name]}
            for name in DEFAULT_EXTENSIONS
        ],
    }


__all__ = [
    "DEFAULT_COMPONENTS",
    "DEFAULT_EXTENSIONS",
    "DEFAULT_RUNTIME_OPTIONS",
    "EXTENSION_REASONS",
    "build_default_runtime",
    "describe_default",
]
