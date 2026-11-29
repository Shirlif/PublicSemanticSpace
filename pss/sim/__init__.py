"""MuJoCo tabletop simulation and dataset pipeline (Phase 2).

Every public name here is backed by a module that imports MuJoCo.  Exports are
created lazily (PEP 562) so ``import pss.sim`` succeeds with the base install;
accessing a symbol then raises the real ``ModuleNotFoundError`` naming the
missing optional dependency.  The dependency-free ``pss.sim.dataset`` helpers
are still reachable through the generic submodule fallback.
"""

from __future__ import annotations

import importlib

_EXPORTS = {
    "CATEGORY_SPECS": ".scene",
    "SceneConfig": ".scene",
    "SensorRig": ".sensors",
    "build_scene": ".scene",
    "generate_category_sample": ".generator",
    "generate_dataset": ".generator",
    "generate_episode": ".generator",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    module_path = _EXPORTS.get(name)
    if module_path is not None:
        value = getattr(importlib.import_module(module_path, __name__), name)
        globals()[name] = value
        return value
    if name.startswith("_"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    # Fall back to a submodule (e.g. ``pss.sim.dataset``), which may be
    # dependency-free.  A genuine missing submodule becomes AttributeError.
    try:
        module = importlib.import_module(f".{name}", __name__)
    except ModuleNotFoundError as exc:
        if exc.name == f"{__name__}.{name}":
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
        raise
    globals()[name] = module
    return module


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
