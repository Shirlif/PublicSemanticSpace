"""Action readout head (Phase 8): rule controller + learned BC head.

Maps an entity state plus a goal into a primitive proposal. Both heads expose
the same ``propose_push_to`` interface.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ActionProposal:
    kind: str
    target: int
    params: dict
    confidence: float = 1.0


class ActionHead:
    def __init__(
        self,
        gain: float = 4.0,
        max_force: float = 5.0,
        min_force: float = 0.5,
        tolerance: float = 0.03,
    ):
        self.gain = float(gain)
        self.max_force = float(max_force)
        self.min_force = float(min_force)
        self.tolerance = float(tolerance)

    def propose_push_to(self, pos_xy, goal_xy, target: int = 0) -> ActionProposal | None:
        pos = np.asarray(pos_xy, dtype=float)
        goal = np.asarray(goal_xy, dtype=float)
        delta = goal - pos
        dist = float(np.linalg.norm(delta))
        if dist < self.tolerance:
            return None
        direction = delta / max(dist, 1e-9)
        force = float(np.clip(self.gain * dist, self.min_force, self.max_force))
        return ActionProposal(
            kind="push",
            target=int(target),
            params={"force": force, "direction": direction.tolist()},
            confidence=float(min(1.0, dist / 0.2)),
        )

    def propose_place_at(self, target: int, goal_xy) -> ActionProposal:
        return ActionProposal(
            kind="place",
            target=int(target),
            params={"target_xy": [float(goal_xy[0]), float(goal_xy[1])]},
            confidence=1.0,
        )


# The learned head imports torch and the MuJoCo scene builder.  Resolve it
# lazily so importing the rule head (and ``pss.heads``) needs only numpy.
_LAZY = {
    "LearnedActionHead": ".learned",
    "evaluate_head": ".learned",
    "load_learned_action_head": ".learned",
    "train_learned_action_head": ".learned",
}

__all__ = [
    "ActionHead",
    "ActionProposal",
    "LearnedActionHead",
    "evaluate_head",
    "load_learned_action_head",
    "train_learned_action_head",
]


def __getattr__(name: str):
    module_path = _LAZY.get(name)
    if module_path is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    value = getattr(importlib.import_module(module_path, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))
