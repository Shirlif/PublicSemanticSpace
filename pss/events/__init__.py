"""Contact-event layer: model, channels, scenarios, benchmark.

The core names below need only numpy.  Scenario/arm plugins that need the
simulation stack (mujoco) are imported for their registration side effects when
their dependency is available and skipped otherwise, so ``import pss.events``
works with the base install.  Only a missing *optional dependency* is tolerated;
a broken module (any other ``ModuleNotFoundError``) is re-raised so real code
errors are not hidden.
"""

from __future__ import annotations

import importlib

from .bench_api import (
    ARMS,
    SCENARIO_BUILDERS,
    ContactConfig,
    ContactScenario,
    build_scenario,
    evaluate_events,
    register_arm,
    register_scenario,
    run_bench,
    run_channel,
)
from .model import ContactEvent, ContactEvidence, ContactFrame
from .segmenter import Interval, segment_signal, temporal_iou

# Modules imported for side effects (channel/scenario registration).
# ``scenarios*`` and ``arms_fusion``-adjacent plugins may import pss.sim (mujoco);
# the base package stays importable when that optional stack is absent.
_OPTIONAL_DEPS = frozenset({"mujoco", "torch", "scipy", "PIL"})
_SIDE_EFFECT_MODULES = (
    "extractors",
    "scenarios",
    "arms_channels",
    "arms_fusion",
    "scenarios_conflict",
    "scenarios_active",
)

for _module_name in _SIDE_EFFECT_MODULES:
    try:
        globals()[_module_name] = importlib.import_module(f".{_module_name}", __name__)
    except ModuleNotFoundError as exc:
        missing = exc.name or ""
        if missing == f"{__name__}.{_module_name}" or missing.startswith(
            f"{__name__}.{_module_name}."
        ):
            # Optional module is simply not present in this checkout.
            continue
        if missing.split(".", 1)[0] in _OPTIONAL_DEPS:
            # Optional dependency (e.g. mujoco) is not installed.
            continue
        raise

__all__ = [
    "ARMS",
    "SCENARIO_BUILDERS",
    "ContactConfig",
    "ContactEvent",
    "ContactEvidence",
    "ContactFrame",
    "ContactScenario",
    "Interval",
    "build_scenario",
    "evaluate_events",
    "register_arm",
    "register_scenario",
    "run_bench",
    "run_channel",
    "segment_signal",
    "temporal_iou",
]


def __getattr__(name: str):
    """Lazily expose event submodules (e.g. ``pss.events.fusion``)."""
    if name.startswith("_"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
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
