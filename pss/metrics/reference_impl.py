"""Registry of reference implementations for base operators (L4).

Every class of base operator gets exactly one canonical implementation.  Older
or parallel implementations stay in the tree -- nothing is removed and no
numeric behaviour changes -- but their public entry points emit a
``DeprecationWarning`` that names the registered reference path and the
``(concept, scope)`` pair it duplicates.

The registry is intentionally string-based (``"module:function"``) so it can be
audited without importing the modules; :func:`get_reference` resolves and
validates a path on demand.
"""

from __future__ import annotations

import importlib
import warnings
from typing import Any, Callable

#: ``(concept, scope) -> "module:function"`` canonical implementation.
REFERENCE: dict[tuple[str, str], str] = {
    # Relations have two legitimate consumers with different contracts: the
    # runtime record builder and the evaluation predicate set.
    ("relations", "runtime"): "pss.reasoning.relations:geometric_relations",
    ("relations", "evaluation"): "pss.eval.spatial.predicates:relation",
    # Calibration error for closed-set classification.
    ("ece", "classification"): "pss.metrics.calibration:_ece",
    # Evidence fusion for contact events and for task-conditioned routing.
    ("fusion", "contact_event"): "pss.events.fusion:fuse_events",
    ("fusion", "routing"): "pss.routing.gate:fit_logistic_fusion",
}

#: Duplicate public entry point -> the registry key it duplicates.
#: Kept here so tooling can enumerate the legacy surface without importing it.
DEPRECATED_ENTRY_POINTS: dict[str, tuple[str, str]] = {
    "pss.relations:relation_holds": ("relations", "evaluation"),
    "pss.prototypes.scorers:fuse_scores": ("fusion", "routing"),
    "pss.prototypes.tree:_fused_similarity": ("fusion", "routing"),
    "pss.projection.calibration:calibrated_scores": ("fusion", "routing"),
}

__all__ = ["REFERENCE", "DEPRECATED_ENTRY_POINTS", "get_reference", "deprecated"]


def _split_path(path: str) -> tuple[str, str]:
    module_name, sep, attr = path.partition(":")
    if not sep or not module_name or not attr:
        raise ValueError(
            f"reference path must be 'module:function', got {path!r}"
        )
    return module_name, attr


def get_reference(concept: str, scope: str) -> Callable[..., Any]:
    """Resolve and return the canonical implementation for a scope.

    Raises ``KeyError`` when the ``(concept, scope)`` pair is unregistered and
    when the registered module or attribute does not exist; raises ``TypeError``
    when the attribute is not callable.
    """
    key = (concept, scope)
    try:
        path = REFERENCE[key]
    except KeyError:
        raise KeyError(
            f"no reference implementation registered for "
            f"concept={concept!r}, scope={scope!r}"
        ) from None
    module_name, attr = _split_path(path)
    module = importlib.import_module(module_name)
    try:
        impl = getattr(module, attr)
    except AttributeError:
        raise KeyError(
            f"reference {path!r} for concept={concept!r}, scope={scope!r} "
            f"does not exist ({module_name!r} has no attribute {attr!r})"
        ) from None
    if not callable(impl):
        raise TypeError(
            f"reference {path!r} for concept={concept!r}, scope={scope!r} "
            f"is not callable"
        )
    return impl


def _impl_path(impl: str | Callable[..., Any]) -> str:
    if isinstance(impl, str):
        return impl
    module = getattr(impl, "__module__", None)
    qualname = getattr(impl, "__qualname__", None)
    if module and qualname:
        return f"{module}:{qualname}"
    raise TypeError(f"cannot derive an import path from {impl!r}")


def deprecated(
    concept: str,
    scope: str,
    impl: str | Callable[..., Any],
) -> None:
    """Warn when ``impl`` is not the registered reference for a scope.

    ``impl`` may be the duplicate function itself or its ``"module:function"``
    path.  Calling this with the reference implementation is a no-op, so the
    canonical path never warns.  This function only warns; it never raises on a
    duplicate, and it leaves numeric behaviour untouched.
    """
    key = (concept, scope)
    try:
        reference = REFERENCE[key]
    except KeyError:
        raise KeyError(
            f"no reference implementation registered for "
            f"concept={concept!r}, scope={scope!r}"
        ) from None
    impl_path = _impl_path(impl)
    if impl_path == reference:
        return
    warnings.warn(
        f"{impl_path} is a duplicate implementation; use the registered "
        f"reference {reference} for concept={concept!r}, scope={scope!r}.",
        DeprecationWarning,
        stacklevel=2,
    )
