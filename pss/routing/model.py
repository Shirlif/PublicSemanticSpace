"""Task specs, authority priors, scenario rows and route decisions.

The authority table is a **declaration**, fixed before the run.  It is not a
fitted quantity: the gate may only sharpen or damp it on the calibration split.
The table is also the object that R0 tests -- if the declared authority channel
is not the best single channel on a task, that is a finding, not a reason to
rewrite the table after seeing the result.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pss.events.model import ContactFrame

CHANNELS: tuple[str, ...] = ("force", "tactile", "geometry", "vision", "audio")
TASKS: tuple[str, ...] = ("contact", "distance", "material", "occlusion")

# Declared authority prior A(task, channel), from
# docs/plans/PSS-任务条件化路由实验计划.md section 2.2.  Numbers are relative
# authority, normalised over the *available* channels inside the gate.
AUTHORITY_PRIOR: dict[str, dict[str, float]] = {
    "contact": {
        "force": 0.50,
        "tactile": 0.20,
        "geometry": 0.20,
        "vision": 0.05,
        "audio": 0.05,
    },
    "distance": {
        "force": 0.00,
        "tactile": 0.00,
        "geometry": 0.70,
        "vision": 0.30,
        "audio": 0.00,
    },
    "material": {
        "force": 0.10,
        "tactile": 0.40,
        "geometry": 0.00,
        "vision": 0.10,
        "audio": 0.40,
    },
    "occlusion": {
        "force": 0.00,
        "tactile": 0.00,
        "geometry": 0.10,
        "vision": 0.90,
        "audio": 0.00,
    },
}

# Channels physically present for a task (section 4.2 of the plan).  A channel
# that is absent is *masked*, never given a zero weight and then renormalised
# together with the present channels.
AVAILABILITY: dict[str, tuple[str, ...]] = {
    "contact": ("force", "tactile", "geometry", "audio"),
    "distance": ("geometry", "vision"),
    "material": ("audio", "tactile", "force"),
    "occlusion": ("vision", "force"),
}

# Human-readable positive class for each task.
POSITIVE_CLASS: dict[str, str] = {
    "contact": "object-object contact >= 1 N",
    "distance": "surface gap <= 0.06 m (near)",
    "material": "hard material (hardness >= 0.65)",
    "occlusion": "both pair endpoints visible from the camera",
}

# What the task is, in one line (used in reports).
TASK_DESCRIPTION: dict[str, str] = {
    "contact": "contact onset/offset and presence; force is authoritative",
    "distance": "near/far plus left/right/above/below; geometry is authoritative",
    "material": "hard vs soft impact; audio/tactile are authoritative",
    "occlusion": "visibility / identity retention; vision is authoritative",
}


@dataclass(frozen=True)
class TaskSpec:
    """Static description of a task.

    ``authority`` is normalised on construction over ``available``; the
    unnormalised table stays available as ``raw_authority`` for provenance.
    """

    name: str
    positive: str
    available: tuple[str, ...]
    raw_authority: dict[str, float]
    description: str

    def __post_init__(self) -> None:
        if self.name not in TASKS:
            raise ValueError(f"unknown task {self.name!r}; known: {TASKS}")
        missing = set(self.available) - set(CHANNELS)
        if missing:
            raise ValueError(f"unknown channels {sorted(missing)}")
        if not self.available:
            raise ValueError("task needs at least one available channel")

    @property
    def authority(self) -> dict[str, float]:
        """Prior normalised over the available channels."""
        raw = {c: float(self.raw_authority.get(c, 0.0)) for c in self.available}
        total = float(sum(raw.values()))
        if total <= 0:
            return {c: 1.0 / len(self.available) for c in self.available}
        return {c: raw[c] / total for c in self.available}

    @property
    def authority_channel(self) -> str:
        return max(self.available, key=lambda c: self.raw_authority.get(c, 0.0))

    @property
    def authority_channels(self) -> tuple[str, ...]:
        """Channels that share the top declared authority.

        Material has two equal authorities (audio and tactile, 0.40 each); the
        routing diagnostic must read their **summed** weight, not the weight of
        whichever one happens to sort first.  A channel within half of the top
        prior counts as an authority.
        """
        values = {c: float(self.raw_authority.get(c, 0.0)) for c in self.available}
        top = max(values.values()) if values else 0.0
        if top <= 0:
            return tuple(self.available)
        return tuple(c for c in self.available if values[c] >= 0.5 * top)

    def assert_prior(self) -> None:
        """Fail loudly if no *available* channel has any declared authority.

        The plan's table includes channels that are masked out for a task
        (e.g. vision for contact).  That is intentional: the table is a prior
        over all channels, and availability decides which entries are live.
        Only a task whose live channels all have zero prior is an error.
        """
        live = sum(float(self.raw_authority.get(c, 0.0)) for c in self.available)
        if live <= 0:
            raise ValueError(f"task {self.name}: no available channel has positive prior")


def task_spec(name: str) -> TaskSpec:
    if name not in TASKS:
        raise KeyError(f"unknown task {name!r}; known: {TASKS}")
    return TaskSpec(
        name=name,
        positive=POSITIVE_CLASS[name],
        available=AVAILABILITY[name],
        raw_authority=dict(AUTHORITY_PRIOR[name]),
        description=TASK_DESCRIPTION[name],
    )


TASK_SPECS: dict[str, TaskSpec] = {name: task_spec(name) for name in TASKS}
for _spec in TASK_SPECS.values():
    _spec.assert_prior()


@dataclass
class TaskScenario:
    """One task episode.

    ``labels[pair]`` is a float array over ``frames``: 1 positive, 0 negative,
    ``NaN`` excluded (e.g. material frames outside the contact window).  The
    ``relations[pair]`` array carries the distance relation for near frames
    (0=left, 1=right, 2=above, 3=below, -1=not a near frame); it is an
    auxiliary metric, not part of the binary routing target.
    """

    scenario_id: str
    task: str
    frames: list[ContactFrame]
    pairs: tuple[tuple[str, str], ...]
    labels: dict[tuple[str, str], np.ndarray]
    metadata: dict = field(default_factory=dict)
    relations: dict[tuple[str, str], np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.task not in TASKS:
            raise ValueError(f"unknown task {self.task!r}")
        n = len(self.frames)
        for pair in self.pairs:
            if pair not in self.labels:
                raise ValueError(f"missing labels for pair {pair}")
            if len(self.labels[pair]) != n:
                raise ValueError(
                    f"label length {len(self.labels[pair])} != frames {n} for {pair}"
                )

    @property
    def spec(self) -> TaskSpec:
        return TASK_SPECS[self.task]

    @property
    def available(self) -> tuple[str, ...]:
        return self.spec.available

    @property
    def times(self) -> np.ndarray:
        return np.asarray([float(f.t) for f in self.frames], dtype=np.float64)

    @property
    def split(self) -> str:
        return str(self.metadata.get("split", "unknown"))

    def label_count(self) -> tuple[int, int]:
        """Number of positive and negative evaluated frames."""
        pos = neg = 0
        for y in self.labels.values():
            finite = np.isfinite(y)
            pos += int(np.sum(y[finite] >= 0.5))
            neg += int(np.sum(y[finite] < 0.5))
        return pos, neg


@dataclass
class RouteDecision:
    """A single routed observation, suitable for audit / event metadata."""

    task: str
    pair: tuple[str, str]
    t: float
    probability: float
    weights: dict[str, float]
    reliability: dict[str, float]
    authority: dict[str, float]
    available: tuple[str, ...]
    abstain: bool = False
    reason: str = ""
    threshold: float = 0.5
    metadata: dict = field(default_factory=dict)

    @property
    def authority_weight(self) -> float:
        # A vote has no authority prior; the audit metadata says so explicitly.
        if self.metadata.get("fusion") == "vote":
            return 0.0
        spec = TASK_SPECS[self.task]
        return float(sum(self.weights.get(c, 0.0) for c in spec.authority_channels))

    @property
    def decision(self) -> int:
        return int(self.probability >= self.threshold)

    def as_dict(self) -> dict:
        return {
            "task": self.task,
            "pair": list(self.pair),
            "t": float(self.t),
            "probability": float(self.probability),
            "decision": self.decision,
            "weights": {k: float(v) for k, v in self.weights.items()},
            "reliability": {k: float(v) for k, v in self.reliability.items()},
            "authority": {k: float(v) for k, v in self.authority.items()},
            "available": list(self.available),
            "abstain": bool(self.abstain),
            "reason": self.reason,
            "threshold": float(self.threshold),
            "metadata": self.metadata,
        }


__all__ = [
    "AUTHORITY_PRIOR",
    "AVAILABILITY",
    "CHANNELS",
    "POSITIVE_CLASS",
    "TASK_DESCRIPTION",
    "TASK_SPECS",
    "TASKS",
    "RouteDecision",
    "TaskScenario",
    "TaskSpec",
    "task_spec",
]
