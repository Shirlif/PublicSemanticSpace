"""Task-conditioned authority routing for PSS.

The contact-event coverage study showed that a *fixed* multi-channel fusion is
dominated by the authoritative channel on contact tasks.  This package tests
the alternative: decide **who has authority** from the declared task, then
modulate that prior by the current observation reliability::

    logits_c = A(task, c) / T + log R_c + b_c
    w = softmax(logits over available channels)
    p(y | e) = sum_c w_c * p_c(y | e_c)

Modules
-------
``model``
    Task specs, authority prior, availability, scenario rows, route decisions.
``channels``
    Task-specific per-channel evidence extractors (sim proxies).
``scenarios``
    MuJoCo task suite: contact / distance / material / occlusion.
``reliability``
    ``R_c`` from known sensor parameters and from online cues.
``gate``
    Authority gate: per-channel calibration, ``A/T/b/R`` -> weights, abstain.
``layer``
    PSS integration helpers (route metadata on events / audit records).
"""

from .gate import (
    AuthorityGate,
    GatePrediction,
    fit_channel_calibration,
    route_weights,
)
from .layer import DEFAULT_FUSION, DEFAULT_VOTE_MODE, TaskRoutingLayer, VotingLayer
from .model import (
    AUTHORITY_PRIOR,
    AVAILABILITY,
    CHANNELS,
    TASKS,
    RouteDecision,
    TaskScenario,
    TaskSpec,
    task_spec,
)
from .reliability import ReliabilityEstimator
from .vote import VotingFusion

__all__ = [
    "AUTHORITY_PRIOR",
    "AVAILABILITY",
    "CHANNELS",
    "DEFAULT_FUSION",
    "DEFAULT_VOTE_MODE",
    "TASKS",
    "AuthorityGate",
    "GatePrediction",
    "ReliabilityEstimator",
    "RouteDecision",
    "TaskRoutingLayer",
    "TaskScenario",
    "TaskSpec",
    "VotingFusion",
    "VotingLayer",
    "fit_channel_calibration",
    "route_weights",
    "task_spec",
]
