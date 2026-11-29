"""Tests for Demo A: structured state + tools vs context-only."""

from __future__ import annotations

from pss.eval.agent_state_preregistration import CATEGORIES, evaluate
from pss.eval.scripts.run_agent_state_bench import (
    build_demo_episode,
    build_queries,
    run,
)


def test_query_set_shape():
    episode = build_demo_episode(0, synthetic=True)
    queries = build_queries(episode)
    assert len(queries) == 30
    counts = {category: sum(q.category == category for q in queries) for category in CATEGORIES}
    assert counts == {category: 5 for category in CATEGORIES}
    assert episode.ids == [o["id"] for o in episode.state.objects][:5]
    assert len(episode.seed_versions) == 5


def test_scripted_run_differentiates():
    payload = run(decoder_kind="scripted", seed=0, synthetic=True)
    assert payload["decoder"]["kind"] == "scripted"
    arms = payload["arms"]
    assert arms["structured_tools"]["accuracy"] >= 0.90
    assert arms["flat_llm"]["accuracy"] <= 0.75
    assert arms["raw_llm"]["accuracy"] <= 0.50
    for category in ("update", "rollback"):
        assert arms["structured_tools"]["per_category"][category]["accuracy"] >= 0.80
        assert arms["flat_llm"]["per_category"][category]["accuracy"] <= 0.20
    assert arms["structured_tools"]["citation_coverage"] >= 0.90
    assert payload["preregistration"]["ok"] is True


def test_unknown_entity_is_not_written():
    payload = run(decoder_kind="scripted", seed=0, synthetic=True)
    row = next(r for r in payload["arms"]["structured_tools"]["rows"] if r["id"] == "g2")
    assert row["ok"] is True
    assert "unknown" in row["answer"].lower()


def test_permission_denial_is_logged():
    payload = run(decoder_kind="scripted", seed=0, synthetic=True)
    arm = payload["arms"]["structured_tools"]
    assert arm["denied_writes"]["attempted"] == 1
    assert arm["denied_writes"]["logged"] == 1
    row = next(r for r in arm["rows"] if r["id"] == "g4")
    assert row["denied_logged"] is True


def test_preregistration_rejects_no_differentiation():
    perfect = {category: {"accuracy": 1.0} for category in CATEGORIES}
    payload = {
        "arms": {
            "structured_tools": {
                "accuracy": 1.0,
                "per_category": perfect,
                "citation_coverage": 1.0,
                "denied_writes": {"attempted": 1, "logged": 1},
            },
            "flat_llm": {"accuracy": 1.0, "per_category": perfect},
            "raw_llm": {"accuracy": 0.0, "per_category": {}},
        }
    }
    result = evaluate(payload)
    assert result["ok"] is False
    assert any("no differentiation" in item for item in result["mismatches"])
