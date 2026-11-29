"""PSS integration for the authority router.

The layer is intentionally thin: it does not own perception or memory.  It
takes the per-frame evidence rows produced by the task suite, asks the fitted
gate for a ``RouteDecision``, and stamps that decision onto the PSS artefacts
(``ContactEvent.provenance``, ``ContactEvidence.metadata`` and an audit record).

Keeping this layer separate is what lets the routing experiment stay ``opt-in``:
no existing runtime path imports it, and no default changes until R3 passes.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Iterable

import numpy as np

from pss.events.model import ContactEvent, ContactEvidence

from .gate import AuthorityGate, FrameRow, GatePrediction
from .model import RouteDecision, TASK_SPECS
from .vote import VotingFusion

# The R4b comparison found that a plain vote transfers better than the
# authority gate under leave-one-task-out, at a ~0.007 in-task contact cost.
# The default path is therefore a vote; the authority gate stays opt-in.
DEFAULT_FUSION = "vote"
DEFAULT_VOTE_MODE = "uniform"


@dataclass
class TaskRoutingLayer:
    """Route evidence rows through per-task authority gates."""

    gates: dict[str, AuthorityGate]
    enabled: bool = True
    metadata: dict = field(default_factory=dict)

    def gate(self, task: str) -> AuthorityGate:
        if task not in self.gates:
            raise KeyError(f"no gate for task {task!r}; fitted: {sorted(self.gates)}")
        return self.gates[task]

    def predict(self, row: FrameRow) -> GatePrediction:
        if not self.enabled:
            raise RuntimeError("routing layer is disabled")
        return self.gate(row.task).predict(row)

    def route_rows(self, rows: Iterable[FrameRow]) -> list[list[RouteDecision]]:
        out: list[list[RouteDecision]] = []
        for row in rows:
            gate = self.gate(row.task)
            pred = gate.predict(row)
            out.append(
                [
                    RouteDecision(
                        task=row.task,
                        pair=row.pair,
                        t=float(pred.times[i]),
                        probability=float(pred.probability[i]),
                        weights=pred.weight_at(i),
                        reliability={c: float(v[i]) for c, v in pred.reliability.items()},
                        authority=dict(pred.authority),
                        available=pred.available,
                        abstain=bool(pred.abstain[i]),
                        reason=pred.reasons[i],
                        threshold=float(gate.threshold),
                        metadata={"scenario_id": row.scenario_id, "split": row.split},
                    )
                    for i in range(len(pred.times))
                ]
            )
        return out

    def audit_record(self, decision: RouteDecision) -> dict:
        return {
            "kind": "route_decision",
            "task": decision.task,
            "pair": list(decision.pair),
            "t": float(decision.t),
            "probability": float(decision.probability),
            "threshold": float(decision.threshold),
            "decision": int(decision.decision),
            "abstain": bool(decision.abstain),
            "reason": decision.reason,
            "weights": {k: float(v) for k, v in decision.weights.items()},
            "reliability": {k: float(v) for k, v in decision.reliability.items()},
            "authority": {k: float(v) for k, v in decision.authority.items()},
            "available": list(decision.available),
            "scenario_id": decision.metadata.get("scenario_id"),
        }


class VotingLayer:
    """Default PSS layer: multi-expert vote, no task authority prior.

    The vote is per task (the channel calibration is still fit per task or on a
    pooled train split), but every available channel gets a say.  ``uniform`` is
    the default: it matches the median in-task, and it keeps the material LOCO
    F1 at 1.000 where the median drops to 0.667.  ``median`` remains available
    as the robust-to-one-liar fallback; ``reliability`` is experimental (see
    R2's negative correlations for contact geometry and material tactile).
    """

    def __init__(
        self,
        votes: dict[str, VotingFusion],
        *,
        enabled: bool = True,
        fusion: str = DEFAULT_FUSION,
    ) -> None:
        self.votes = dict(votes)
        self.enabled = bool(enabled)
        self.fusion = str(fusion)

    def vote(self, task: str) -> VotingFusion:
        if task not in self.votes:
            raise KeyError(f"no vote for task {task!r}; fitted: {sorted(self.votes)}")
        return self.votes[task]

    def predict(self, row: FrameRow) -> np.ndarray:
        if not self.enabled:
            raise RuntimeError("voting layer is disabled")
        return self.vote(row.task).predict(row)

    def _weights(self, vote: VotingFusion, row: FrameRow, available: tuple[str, ...], index: int) -> dict[str, float]:
        if vote.mode == "reliability":
            rel = row.reliability(vote.reliability_mode)
            raw = {c: max(1e-6, float(rel[c][index])) for c in available}
            total = sum(raw.values())
            return {c: raw[c] / total for c in available}
        n = max(1, len(available))
        return {c: 1.0 / n for c in available}

    def route_rows(self, rows: Iterable[FrameRow]) -> list[list[RouteDecision]]:
        out: list[list[RouteDecision]] = []
        for row in rows:
            vote = self.vote(row.task)
            probs = vote.channel_probs(row)
            available = tuple(probs)
            if not available:
                raise ValueError(f"task {row.task}: no channel scores in row")
            rel = row.reliability(vote.reliability_mode)
            probability = vote.predict(row)
            decisions = []
            for i in range(len(probability)):
                decisions.append(
                    RouteDecision(
                        task=row.task,
                        pair=row.pair,
                        t=float(row.times[i]),
                        probability=float(probability[i]),
                        weights=self._weights(vote, row, available, i),
                        reliability={c: float(rel[c][i]) for c in available},
                        authority={},
                        available=available,
                        abstain=False,
                        reason="",
                        threshold=float(vote.threshold),
                        metadata={
                            "scenario_id": row.scenario_id,
                            "split": row.split,
                            "fusion": "vote",
                            "aggregation": vote.mode,
                        },
                    )
                )
            out.append(decisions)
        return out

    def audit_record(self, decision: RouteDecision) -> dict:
        return {
            "kind": "vote_decision",
            "fusion": "vote",
            "aggregation": decision.metadata.get("aggregation"),
            "task": decision.task,
            "pair": list(decision.pair),
            "t": float(decision.t),
            "probability": float(decision.probability),
            "threshold": float(decision.threshold),
            "decision": int(decision.decision),
            "weights": {k: float(v) for k, v in decision.weights.items()},
            "reliability": {k: float(v) for k, v in decision.reliability.items()},
            "available": list(decision.available),
            "scenario_id": decision.metadata.get("scenario_id"),
        }


def stamp_event(event: ContactEvent, decision: RouteDecision) -> ContactEvent:
    """Return a copy of a contact event carrying the route decision.

    The event's evidence entries get the routed channel weights so downstream
    audit can see *why* a channel was believed, not only that it fired.
    """
    routed = replace(event)
    routed.provenance = dict(event.provenance)
    routed.provenance["route"] = decision.as_dict()
    evidence: list[ContactEvidence] = []
    for ev in event.evidence:
        meta = dict(ev.metadata)
        meta["route_weight"] = float(decision.weights.get(ev.source, 0.0))
        meta["route_reliability"] = float(decision.reliability.get(ev.source, 0.0))
        evidence.append(replace(ev, metadata=meta))
    routed.evidence = evidence
    routed.version = int(event.version) + 1
    return routed


def route_authority_weight(decisions: list[RouteDecision]) -> float:
    """Mean weight on the declared authority channel over non-abstained frames."""
    if not decisions:
        return 0.0
    values = []
    for d in decisions:
        if d.abstain:
            continue
        spec = TASK_SPECS[d.task]
        values.append(float(d.weights.get(spec.authority_channel, 0.0)))
    return float(np.mean(values)) if values else 0.0


__all__ = [
    "DEFAULT_FUSION",
    "DEFAULT_VOTE_MODE",
    "TaskRoutingLayer",
    "VotingLayer",
    "route_authority_weight",
    "stamp_event",
]
