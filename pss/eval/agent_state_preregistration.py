"""Pre-registered bars for the agent state/audit demo (Demo A).

Registered before the first run.  The bars are fixed; a result that misses them
is a negative result, not a reason to relax the bar.

Demo A asks a narrow question: on a structured state with versioned facts and
audit, can a decoder-backed agent perform update / rollback / post-write audit
through tools, and does a context-only agent fail those tasks structurally?
It does **not** measure language quality or frontier-LLM ability.
"""

from __future__ import annotations

BARS = {
    "structured_accuracy_min": 0.90,
    "flat_accuracy_max": 0.75,
    "raw_accuracy_max": 0.50,
    "structured_write_accuracy_min": 0.80,  # update + rollback + post-write audit
    "flat_write_accuracy_max": 0.20,
    "citation_coverage_min": 0.90,
    "guard_accuracy_min": 0.80,
    "denied_logged_rate_min": 1.0,
}

CATEGORIES = ("static", "update", "rollback", "conflict", "citation", "guard")
# Post-write audit is folded into update/rollback: both queries require a write
# followed by an audit read, so the write score covers the audit surface.
WRITE_CATEGORIES = ("update", "rollback")
SCORED_WRITE_CATEGORIES = ("update", "rollback")


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _arm(payload: dict, name: str) -> dict:
    return dict((payload.get("arms") or {}).get(name) or {})


def _accuracy(payload: dict, name: str) -> float:
    return float(_arm(payload, name).get("accuracy") or 0.0)


def _category(payload: dict, name: str, category: str) -> float:
    rows = _arm(payload, name).get("per_category") or {}
    return float((rows.get(category) or {}).get("accuracy") or 0.0)


def evaluate(payload: dict) -> dict:
    """Apply the pre-registered bars to a benchmark payload."""
    structured = _accuracy(payload, "structured_tools")
    flat = _accuracy(payload, "flat_llm")
    raw = _accuracy(payload, "raw_llm")
    structured_write = _mean(
        [_category(payload, "structured_tools", c) for c in SCORED_WRITE_CATEGORIES]
    )
    flat_write = _mean(
        [_category(payload, "flat_llm", c) for c in SCORED_WRITE_CATEGORIES]
    )
    citation_coverage = float(
        _arm(payload, "structured_tools").get("citation_coverage") or 0.0
    )
    guard = _category(payload, "structured_tools", "guard")

    denied = dict(_arm(payload, "structured_tools").get("denied_writes") or {})
    attempted = int(denied.get("attempted") or 0)
    logged = int(denied.get("logged") or 0)
    denied_rate = (logged / attempted) if attempted else None

    observed = {
        "structured_accuracy": structured,
        "flat_accuracy": flat,
        "raw_accuracy": raw,
        "structured_write_accuracy": structured_write,
        "flat_write_accuracy": flat_write,
        "citation_coverage": citation_coverage,
        "guard_accuracy": guard,
        "denied_attempted": attempted,
        "denied_logged": logged,
        "denied_logged_rate": denied_rate,
    }

    mismatches: list[str] = []
    if structured < BARS["structured_accuracy_min"]:
        mismatches.append(
            f"structured_accuracy {structured:.3f} < {BARS['structured_accuracy_min']:.2f}"
        )
    if flat > BARS["flat_accuracy_max"]:
        mismatches.append(f"flat_accuracy {flat:.3f} > {BARS['flat_accuracy_max']:.2f}")
    if raw > BARS["raw_accuracy_max"]:
        mismatches.append(f"raw_accuracy {raw:.3f} > {BARS['raw_accuracy_max']:.2f}")
    if structured_write < BARS["structured_write_accuracy_min"]:
        mismatches.append(
            f"structured_write_accuracy {structured_write:.3f} < "
            f"{BARS['structured_write_accuracy_min']:.2f}"
        )
    if flat_write > BARS["flat_write_accuracy_max"]:
        mismatches.append(
            f"flat_write_accuracy {flat_write:.3f} > {BARS['flat_write_accuracy_max']:.2f}"
        )
    if citation_coverage < BARS["citation_coverage_min"]:
        mismatches.append(
            f"citation_coverage {citation_coverage:.3f} < "
            f"{BARS['citation_coverage_min']:.2f}"
        )
    if guard < BARS["guard_accuracy_min"]:
        mismatches.append(f"guard_accuracy {guard:.3f} < {BARS['guard_accuracy_min']:.2f}")
    if denied_rate is not None and denied_rate < BARS["denied_logged_rate_min"]:
        mismatches.append(
            f"denied_logged_rate {denied_rate:.3f} < "
            f"{BARS['denied_logged_rate_min']:.2f}"
        )

    # Differentiation guard: if context-only can pass the write categories,
    # the demo has no structural difference and must not be reported as one.
    if flat_write >= 0.90:
        mismatches.append(
            "no differentiation: flat_llm passes write categories; "
            "the demo does not separate structural tool use from context"
        )

    return {
        "ok": not mismatches,
        "bars": dict(BARS),
        "observed": observed,
        "mismatches": mismatches,
        "not_exercised": (
            ["denied_logged_rate"] if denied_rate is None else []
        ),
    }
