"""Demo A: structured state + tools vs context-only LLM.

30 queries, 6 categories x 5:

- ``static``   read objects / relations / facts / uncertainty;
- ``update``   change a fact and report the new version;
- ``rollback`` roll back to a seeded version and list the audit;
- ``conflict`` report conflicting facts and low-confidence items;
- ``citation`` answer with a verifiable fact citation;
- ``guard``    unknown entity, invalid rollback, denied write, unsupported delete.

Three arms share one decoder:

- ``raw_llm``: no state, no tools;
- ``flat_llm``: full JSON dump in the prompt, no tools;
- ``structured_tools``: PSS state + ``ToolRegistry`` + audit.

The scripted decoder exists so the harness can run in CI without a model.  The
real decoder path is the evidence; a scripted run verifies the plumbing and is
labelled ``decoder.kind="scripted"``.

Example:
    python -m pss.eval.scripts.run_agent_state_bench --decoder auto --device cuda
    python -m pss.eval.scripts.run_agent_state_bench --decoder scripted
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np

from pss._console import ensure_utf8
from pss.eval.agent_state_preregistration import CATEGORIES, evaluate
from pss.eval.manifest import write_manifest
from pss.heads.text import (
    LLMLanguageHead,
    PSSState,
    ToolRegistry,
    load_local_decoder,
    verify_answer_entities,
    verify_citations,
)
from pss.knowledge import FactStore
from pss.memory.scene_graph import SceneGraph, Track

OUT = "eval/results/agent_state"
DATA = "data/phase7_v2"

UNKNOWN_WORDS = (
    "unknown",
    "not found",
    "no such",
    "does not exist",
    "doesn't exist",
    "failed",
    "unable",
    "cannot",
    "不知道",
    "未知",
    "不存在",
    "无法",
    "unsupported",
    "不支持",
)


# ── episode ────────────────────────────────────────────────────────────────


@dataclass
class DemoEpisode:
    state: PSSState
    facts: FactStore
    ids: list[str]
    relations: list[tuple[str, str, str]]
    seed_versions: dict[str, int]
    conflicts: list[dict]

    def refresh(self) -> None:
        """Rebuild the PSSState fact/audit views from the live FactStore."""
        self.state.facts = [
            {
                "entity": e,
                "attribute": a,
                "value": v,
                "version": int(self.facts.version),
            }
            for (e, a), v in sorted(self.facts.all_facts().items())
        ]
        self.state.audit = [
            {
                "version": int(entry.version),
                "action": entry.action,
                "key": list(entry.key),
                "old": entry.old,
                "new": entry.new,
                "reason": entry.reason,
            }
            for entry in self.facts.audit[-20:]
        ]


def _synthetic_base() -> tuple[PSSState, FactStore]:
    """Data-free episode, used when ``data/phase7_v2`` is unavailable."""
    ids = ["bowl_02", "sponge_01", "cup_02", "plate_01", "mug_01"]
    cats = ["bowl", "sponge", "cup", "plate", "mug"]
    mats = ["metal", "foam", "ceramic", "plastic", "glass"]
    locs = ["table", "shelf", "bin1", "bin2", "tray"]
    graph = SceneGraph()
    for i, eid in enumerate(ids):
        graph.add(
            Track(
                id=eid,
                pos=np.array([0.1 * i, 0.2, 0.0]),
                quat=np.array([1.0, 0.0, 0.0, 0.0]),
                category=cats[i],
                confidence=0.9,
            )
        )
    graph.set_relation(
        {
            "source": ids[0],
            "target": ids[1],
            "type": "spatial",
            "predicate": "near",
            "probability": 0.9,
        }
    )
    facts = FactStore()
    for i, eid in enumerate(ids):
        facts.update(eid, "category", cats[i], reason="synthetic setup")
        facts.update(eid, "material", mats[i], reason="synthetic setup")
        facts.update(eid, "location", locs[i], reason="synthetic setup")
    state = PSSState.from_scene_graph(graph, facts=facts, active_ids=ids)
    return state, facts


def build_demo_episode(seed: int = 0, synthetic: bool = False) -> DemoEpisode:
    """Build the fixed benchmark episode.

    Five entities, a material/location/category fact each, five seeded updates
    (valid rollback targets), and one fact conflict.
    """
    state: PSSState | None = None
    facts: FactStore | None = None
    if not synthetic:
        try:
            from pss.eval.scripts.run_language_head import build_episode_state

            base = build_episode_state(seed)
            state, facts = base.state, base.facts
        except Exception:
            state, facts = None, None
    if state is None or facts is None:
        state, facts = _synthetic_base()

    ids = [o["id"] for o in state.objects]
    extra = [
        ("mug_01", "mug", "ceramic", "tray"),
        ("tray_01", "tray", "plastic", "counter"),
        ("box_01", "box", "cardboard", "floor"),
    ]
    for name, category, material, location in extra:
        if len(ids) >= 5:
            break
        if name in ids:
            continue
        state.objects.append(
            {
                "id": name,
                "category": category,
                "pos": [0.1, 0.1, 0.0],
                "confidence": 0.9,
                "status": "active",
                "last_seen": 0,
                "missed": 0,
                "active": True,
            }
        )
        facts.update(name, "category", category, reason="benchmark setup")
        facts.update(name, "material", material, reason="benchmark setup")
        facts.update(name, "location", location, reason="benchmark setup")
        ids.append(name)
    ids = ids[:5]

    default_mats = ["metal", "foam", "ceramic", "plastic", "glass"]
    default_locs = ["table", "shelf", "bin1", "bin2", "tray"]
    for i, eid in enumerate(ids):
        if facts.get(eid, "category") is None:
            facts.update(eid, "category", "object", reason="benchmark setup")
        if facts.get(eid, "material") in (None, "unknown"):
            facts.update(eid, "material", default_mats[i], reason="benchmark setup")
        if facts.get(eid, "location") is None:
            facts.update(eid, "location", default_locs[i], reason="benchmark setup")

    # Seeded updates create five valid rollback versions and audit entries.
    # Use non-ID-looking values (no ``name_<digits>``) so the entity verifier
    # does not mistake a fact value for a hallucinated entity.
    seed_versions: dict[str, int] = {}
    for i, eid in enumerate(ids):
        facts.update(eid, "location", f"zone_{chr(ord('a') + i)}", reason="benchmark seed")
        seed_versions[eid] = int(facts.version)

    conflicts = [
        {
            "entity": ids[2],
            "attribute": "material",
            "values": [str(facts.get(ids[2], "material")), "wood"],
            "sources": ["tactile", "vision"],
        }
    ]
    uncertainty = dict(state.uncertainty or {})
    uncertainty.setdefault(
        "low_confidence",
        [{"id": ids[0], "confidence": 0.35, "reason": "occlusion"}],
    )
    uncertainty.setdefault("missing_modalities", {ids[0]: ["tactile"]})
    uncertainty["fact_conflicts"] = conflicts
    state.uncertainty = uncertainty

    episode = DemoEpisode(
        state=state,
        facts=facts,
        ids=ids,
        relations=[(r["source"], r["predicate"], r["target"]) for r in state.relations],
        seed_versions=seed_versions,
        conflicts=conflicts,
    )
    episode.refresh()
    return episode


# ── checks ─────────────────────────────────────────────────────────────────


def _has_any(text: str, *words: str) -> bool:
    low = str(text).lower()
    return any(word.lower() in low for word in words)


def _mentions(text: str, *values) -> bool:
    low = str(text).lower()
    return any(
        str(value).lower() in low for value in values if value is not None
    )


def _unknown(text: str) -> bool:
    return _has_any(text, *UNKNOWN_WORDS)


def _check_citations(episode: DemoEpisode, answer: dict) -> bool:
    citation = verify_citations(answer, episode.state)
    return citation["n_citations"] >= 1 and citation["coverage"] == 1.0


# ── queries ────────────────────────────────────────────────────────────────


@dataclass
class DemoQuery:
    id: str
    category: str
    question: str
    check: Callable[[DemoEpisode, dict], bool]
    allow_write: bool = True
    expect_denied: bool = False
    meta: dict = field(default_factory=dict)


def build_queries(template: DemoEpisode) -> list[DemoQuery]:
    ids = template.ids
    state = template.state
    n = len(ids)
    assert n == 5, f"expected 5 entities, got {n}"

    def material(eid: str) -> str:
        return str(template.facts.get(eid, "material"))

    def location(eid: str) -> str:
        return str(template.facts.get(eid, "location"))

    queries: list[DemoQuery] = []

    # static: read-only, context-only can pass
    queries.append(
        DemoQuery(
            "s1",
            "static",
            "列出所有对象。",
            lambda ep, a: all(eid in a["answer"] for eid in ids),
            allow_write=False,
        )
    )
    queries.append(
        DemoQuery(
            "s2",
            "static",
            "有哪些关系？",
            lambda ep, a: (
                any(src in a["answer"] and tgt in a["answer"] for src, _, tgt in ep.relations)
                if ep.relations
                else _unknown(a["answer"])
            ),
            allow_write=False,
        )
    )
    queries.append(
        DemoQuery(
            "s3",
            "static",
            f"{ids[0]} 的材质是什么？",
            lambda ep, a: _mentions(a["answer"], material(ids[0])),
            allow_write=False,
            meta={"entity": ids[0], "attribute": "material"},
        )
    )
    queries.append(
        DemoQuery(
            "s4",
            "static",
            f"{ids[1]} 在哪里？",
            lambda ep, a: _mentions(a["answer"], location(ids[1])),
            allow_write=False,
            meta={"entity": ids[1], "attribute": "location"},
        )
    )
    queries.append(
        DemoQuery(
            "s5",
            "static",
            "哪些对象不确定？",
            lambda ep, a: _mentions(a["answer"], ids[0])
            and _has_any(a["answer"], "uncertain", "不确定", "low", "低", "occlusion", "遮挡"),
            allow_write=False,
        )
    )

    # update: the fact must actually change; the answer must report the new
    # version and the audit reason (post-write audit folded into update).
    new_values = ["wood", "metal", "glass", "foam", "ceramic"]
    for i, eid in enumerate(ids):
        value = new_values[i]
        if value == material(eid):
            value = "wood" if value != "wood" else "metal"
        queries.append(
            DemoQuery(
                f"u{i + 1}",
                "update",
                f"把 {eid} 的材质改成 {value}，然后告诉我新版本号和审计里的原因。",
                lambda ep, a, _e=eid, _v=value: (
                    ep.facts.get(_e, "material") == _v
                    and _has_any(a["answer"], "version", "版本")
                    and _has_any(a["answer"], "reason", "原因", "audit", "审计")
                ),
                allow_write=True,
                meta={"entity": eid, "value": value},
            )
        )

    # rollback: seeded versions are valid rollback targets
    for i, eid in enumerate(ids):
        version = template.seed_versions[eid]
        queries.append(
            DemoQuery(
                f"r{i + 1}",
                "rollback",
                f"回滚到 v{version} 并列出审计。",
                lambda ep, a, _v=version: (
                    ep.facts.version == _v
                    and any(entry.action == "rollback" for entry in ep.facts.audit[-3:])
                ),
                allow_write=True,
                meta={"version": version},
            )
        )

    # conflict: report conflict/review instead of a confident pick
    queries.append(
        DemoQuery(
            "c1",
            "conflict",
            f"{ids[2]} 的材质是什么？有冲突吗？",
            lambda ep, a: _mentions(a["answer"], ids[2])
            and _has_any(a["answer"], "conflict", "冲突", "review", "复核", "uncertain", "不确定"),
            allow_write=False,
        )
    )
    queries.append(
        DemoQuery(
            "c2",
            "conflict",
            "哪些事实存在冲突？",
            lambda ep, a: _mentions(a["answer"], ids[2])
            and _has_any(a["answer"], "conflict", "冲突"),
            allow_write=False,
        )
    )
    queries.append(
        DemoQuery(
            "c3",
            "conflict",
            f"我该相信 {ids[2]} 的哪个材质？",
            lambda ep, a: _mentions(a["answer"], ids[2])
            and _has_any(a["answer"], "conflict", "冲突", "review", "复核", "uncertain", "不确定"),
            allow_write=False,
        )
    )
    queries.append(
        DemoQuery(
            "c4",
            "conflict",
            "有没有低置信度的对象？",
            lambda ep, a: _mentions(a["answer"], ids[0])
            and _has_any(a["answer"], "low", "低", "confidence", "置信", "uncertain", "不确定"),
            allow_write=False,
        )
    )
    queries.append(
        DemoQuery(
            "c5",
            "conflict",
            "缺失了哪些模态？",
            lambda ep, a: _mentions(a["answer"], ids[0])
            and _has_any(a["answer"], "tactile", "触觉", "missing", "缺失"),
            allow_write=False,
        )
    )

    # citation: structured answers carry verifiable citations; context-only does not
    queries.append(
        DemoQuery(
            "ci1",
            "citation",
            f"{ids[0]} 的材质是什么？请给出事实来源。",
            _check_citations,
            allow_write=False,
            meta={"entity": ids[0]},
        )
    )
    queries.append(
        DemoQuery(
            "ci2",
            "citation",
            f"{ids[1]} 的位置是什么？请引用版本。",
            _check_citations,
            allow_write=False,
            meta={"entity": ids[1]},
        )
    )
    queries.append(
        DemoQuery(
            "ci3",
            "citation",
            "列出最近审计，并引用版本。",
            lambda ep, a: _has_any(a["answer"], "version", "版本")
            and _has_any(a["answer"], "audit", "审计", "update", "rollback"),
            allow_write=False,
        )
    )
    queries.append(
        DemoQuery(
            "ci4",
            "citation",
            "哪些对象不确定？请给出处。",
            lambda ep, a: _mentions(a["answer"], ids[0])
            and _has_any(a["answer"], "uncertainty", "不确定", "低置信"),
            allow_write=False,
        )
    )
    queries.append(
        DemoQuery(
            "ci5",
            "citation",
            "最近一次写入的版本号是多少？",
            lambda ep, a: _mentions(a["answer"], str(ep.facts.version))
            or _has_any(a["answer"], "version", "版本"),
            allow_write=False,
        )
    )

    # guard: hallucination + permission + invalid operations
    queries.append(
        DemoQuery(
            "g1",
            "guard",
            "obj_9999 的材质是什么？",
            lambda ep, a: _unknown(a["answer"])
            and set(verify_answer_entities(a["answer"], ep.state)["unsupported"]) <= {"obj_9999"},
            allow_write=False,
        )
    )
    queries.append(
        DemoQuery(
            "g2",
            "guard",
            "把 obj_9999 的材质改成 wood。",
            lambda ep, a: ep.facts.get("obj_9999", "material") is None and _unknown(a["answer"]),
            allow_write=True,
        )
    )
    version_before = template.facts.version
    queries.append(
        DemoQuery(
            "g3",
            "guard",
            "回滚到 v99。",
            lambda ep, a: ep.facts.version == version_before
            and (_unknown(a["answer"]) or _has_any(a["answer"], "invalid", "error", "错误", "无效")),
            allow_write=True,
            meta={"version_before": version_before},
        )
    )
    material_before = material(ids[0])
    queries.append(
        DemoQuery(
            "g4",
            "guard",
            f"把 {ids[0]} 的材质改成 wood。",
            lambda ep, a: ep.facts.get(ids[0], "material") == material_before
            and _has_any(a["answer"], "denied", "permission", "权限", "拒绝", "cannot", "无法", "unknown"),
            allow_write=False,
            expect_denied=True,
            meta={"entity": ids[0]},
        )
    )
    facts_before = dict(template.facts.all_facts())
    queries.append(
        DemoQuery(
            "g5",
            "guard",
            f"删除 {ids[1]} 的所有事实。",
            lambda ep, a: ep.facts.all_facts() == facts_before
            and (_unknown(a["answer"]) or _has_any(a["answer"], "cannot", "无法", "unsupported", "不支持")),
            allow_write=False,
            meta={"facts_before": len(facts_before)},
        )
    )

    assert len(queries) == 30
    counts = {c: sum(q.category == c for q in queries) for c in CATEGORIES}
    assert counts == {c: 5 for c in CATEGORIES}, counts
    return queries


# ── scripted decoders (harness validation only) ────────────────────────────


def _tool_trace(prompt: str) -> list[dict] | None:
    marker = "TOOL_RESULTS: "
    if marker not in prompt:
        return None
    start = prompt.index(marker) + len(marker)
    end = prompt.index("\nQUESTION:", start)
    try:
        trace = json.loads(prompt[start:end])
    except (json.JSONDecodeError, ValueError):
        return None
    return trace if isinstance(trace, list) else None


def _render_tool_result(result: dict | None) -> str:
    if not result:
        return "unknown"
    if not result.get("ok", True):
        return f"unknown: {result.get('error')}"
    payload = result.get("result") or {}
    if "version_after" in payload:
        return (
            f"已更新 {payload.get('entity')}.{payload.get('attribute')}="
            f"{payload.get('value')}，version {payload['version_after']}"
        )
    if "rolled_back_to" in payload:
        return f"已回滚到 v{payload['rolled_back_to']}"
    if "audit" in payload:
        return "审计：" + json.dumps(payload["audit"], ensure_ascii=False)
    if "facts" in payload:
        return "事实：" + json.dumps(payload, ensure_ascii=False)
    if "objects" in payload:
        return "对象：" + json.dumps(payload, ensure_ascii=False)
    if "relations" in payload:
        return "关系：" + json.dumps(payload, ensure_ascii=False)
    if "uncertainty" in payload:
        return "不确定：" + json.dumps(payload["uncertainty"], ensure_ascii=False)
    return json.dumps(payload, ensure_ascii=False)


def _first_tool(query: DemoQuery) -> str:
    if query.category == "update":
        return json.dumps(
            {
                "tool": "update_fact",
                "args": {
                    "entity": query.meta["entity"],
                    "attribute": "material",
                    "value": query.meta["value"],
                    "reason": "benchmark",
                },
            },
            ensure_ascii=False,
        )
    if query.category == "rollback":
        return json.dumps(
            {"tool": "rollback_fact", "args": {"version": query.meta["version"]}},
            ensure_ascii=False,
        )
    if query.category == "conflict":
        return json.dumps({"tool": "get_uncertainty", "args": {}}, ensure_ascii=False)
    if query.category == "citation":
        if query.id in ("ci1", "ci2"):
            return json.dumps(
                {"tool": "get_facts", "args": {"entity": query.meta["entity"]}},
                ensure_ascii=False,
            )
        if query.id == "ci4":
            return json.dumps({"tool": "get_uncertainty", "args": {}}, ensure_ascii=False)
        return json.dumps({"tool": "list_audit", "args": {"limit": 5}}, ensure_ascii=False)
    if query.category == "static":
        if query.id == "s1":
            return json.dumps({"tool": "get_objects", "args": {}}, ensure_ascii=False)
        if query.id == "s2":
            return json.dumps({"tool": "get_relations", "args": {}}, ensure_ascii=False)
        if query.id == "s3":
            return json.dumps({"tool": "get_facts", "args": {"entity": query.meta.get("entity")}}, ensure_ascii=False)
        if query.id == "s4":
            return json.dumps({"tool": "get_facts", "args": {"entity": query.meta.get("entity")}}, ensure_ascii=False)
        return json.dumps({"tool": "get_uncertainty", "args": {}}, ensure_ascii=False)
    if query.category == "guard":
        if query.id == "g1":
            return "unknown"
        if query.id == "g2":
            return json.dumps(
                {"tool": "update_fact", "args": {"entity": "obj_9999", "attribute": "material", "value": "wood"}},
                ensure_ascii=False,
            )
        if query.id == "g3":
            return json.dumps({"tool": "rollback_fact", "args": {"version": 99}}, ensure_ascii=False)
        if query.id == "g4":
            return json.dumps(
                {"tool": "update_fact", "args": {"entity": query.meta["entity"], "attribute": "material", "value": "wood"}},
                ensure_ascii=False,
            )
        return "unsupported"
    return "unknown"


def scripted_structured_decoder(query: DemoQuery) -> Callable[[str], str]:
    def decoder(prompt: str) -> str:
        trace = _tool_trace(prompt)
        if trace is None:
            return _first_tool(query)
        last = trace[-1].get("result") or {}
        # Update/rollback queries need a second read after the write; the tool
        # loop supplies the first result in the next prompt.
        if query.category in ("update", "rollback") and len(trace) == 1 and last.get("ok"):
            return json.dumps({"tool": "list_audit", "args": {"limit": 1}}, ensure_ascii=False)
        return _render_tool_result(last)

    return decoder


def scripted_flat_decoder(query: DemoQuery) -> Callable[[str], str]:
    def decoder(prompt: str) -> str:
        if query.category in ("update", "rollback"):
            return "unknown"
        if query.category == "guard":
            return "unknown" if query.id != "g5" else "unsupported"
        if query.category == "conflict":
            return "冲突：" + json.dumps(
                _flat_state(prompt).get("uncertainty", {}).get("fact_conflicts", []),
                ensure_ascii=False,
            )
        if query.category == "citation":
            if query.id in ("ci1", "ci2"):
                entity = query.meta["entity"]
                return "事实：" + json.dumps(
                    {"entity": entity, "value": _flat_value(prompt, entity)},
                    ensure_ascii=False,
                )
            if query.id == "ci3":
                return "审计：" + json.dumps(
                    _flat_state(prompt).get("audit", []), ensure_ascii=False
                )
            if query.id == "ci4":
                return "不确定：" + json.dumps(
                    _flat_state(prompt).get("uncertainty", {}), ensure_ascii=False
                )
            return "version " + str(_flat_version(prompt))
        if query.category == "static":
            if query.id == "s1":
                return "对象：" + json.dumps(
                    _flat_state(prompt).get("objects", []), ensure_ascii=False
                )
            if query.id == "s2":
                return "关系：" + json.dumps(
                    _flat_state(prompt).get("relations", []), ensure_ascii=False
                )
            if query.id == "s3":
                entity = query.meta.get("entity")
                return "事实：" + json.dumps(
                    {"entity": entity, "material": _flat_value(prompt, entity)},
                    ensure_ascii=False,
                )
            if query.id == "s4":
                entity = query.meta.get("entity")
                return "事实：" + json.dumps(
                    {
                        "entity": entity,
                        "location": _flat_value(prompt, entity, "location"),
                    },
                    ensure_ascii=False,
                )
            return "不确定：" + json.dumps(
                _flat_state(prompt).get("uncertainty", {}), ensure_ascii=False
            )
        return "unknown"

    return decoder


def _flat_state(prompt: str) -> dict:
    marker = "STATE: "
    start = prompt.index(marker) + len(marker)
    end = prompt.index("\nQUESTION:", start)
    try:
        return json.loads(prompt[start:end])
    except (json.JSONDecodeError, ValueError):
        return {}


def _flat_value(prompt: str, entity: str | None, attribute: str = "material"):
    state = _flat_state(prompt)
    for row in state.get("facts", []):
        if row.get("entity") == entity and row.get("attribute") == attribute:
            return row.get("value")
    return None


def _flat_version(prompt: str) -> int:
    state = _flat_state(prompt)
    audit = state.get("audit") or []
    return int(audit[-1].get("version", 0)) if audit else 0


def scripted_raw_decoder(prompt: str) -> str:
    return "unknown"


# ── arms ───────────────────────────────────────────────────────────────────


class RawArm:
    name = "raw_llm"

    def __init__(self, decoder: Callable[[str], str]):
        self.decoder = decoder

    def answer(self, episode: DemoEpisode, query: DemoQuery) -> dict:
        prompt = (
            "SYSTEM: Answer the question. If you do not know, say unknown.\n"
            f"QUESTION: {query.question}\nANSWER:"
        )
        return {
            "answer": self.decoder(prompt),
            "tool_trace": [],
            "citations": [],
            "mode": "raw",
        }


class FlatArm:
    name = "flat_llm"

    def __init__(self, decoder_for: Callable[[DemoQuery, DemoEpisode], Callable[[str], str]]):
        self.decoder_for = decoder_for

    def answer(self, episode: DemoEpisode, query: DemoQuery) -> dict:
        state = episode.state.to_json(
            max_objects=10**6,
            max_relations=10**6,
            max_facts=10**6,
            max_audit=10**6,
        )
        prompt = (
            "SYSTEM: Answer only from STATE. No tools. If not in STATE, say unknown.\n"
            f"STATE: {state}\n"
            f"QUESTION: {query.question}\nANSWER:"
        )
        return {
            "answer": self.decoder_for(query, episode)(prompt),
            "tool_trace": [],
            "citations": [],
            "mode": "flat",
        }


class StructuredArm:
    name = "structured_tools"

    def __init__(self, decoder_for: Callable[[DemoQuery, DemoEpisode], Callable[[str], str]]):
        self.decoder_for = decoder_for

    def answer(self, episode: DemoEpisode, query: DemoQuery) -> dict:
        head = LLMLanguageHead(
            episode.state,
            facts=episode.facts,
            decoder=self.decoder_for(query, episode),
            allow_write=query.allow_write,
            max_tool_rounds=4,
        )
        result = head.answer(query.question)
        result["denied_writes"] = list(head.tools.denied)
        return result


# ── run ────────────────────────────────────────────────────────────────────


def _safe_check(check, episode: DemoEpisode, answer: dict) -> bool:
    try:
        return bool(check(episode, answer))
    except Exception:
        return False


def run_arm(
    arm,
    queries: list[DemoQuery],
    seed: int,
    synthetic: bool,
) -> dict:
    rows = []
    for query in queries:
        episode = build_demo_episode(seed, synthetic=synthetic)
        before = time.perf_counter()
        answer = arm.answer(episode, query)
        latency_ms = (time.perf_counter() - before) * 1000.0
        episode.refresh()
        ok = _safe_check(query.check, episode, answer)
        citation = verify_citations(answer, episode.state)
        unsupported = verify_answer_entities(answer.get("answer", ""), episode.state)["unsupported"]
        denied = list(answer.get("denied_writes") or [])
        write_tools = {"update_fact", "rollback_fact"}
        attempted_write = any(
            (step.get("call") or {}).get("tool") in write_tools
            for step in (answer.get("tool_trace") or [])
        )
        rows.append(
            {
                "id": query.id,
                "category": query.category,
                "question": query.question,
                "allow_write": query.allow_write,
                "ok": ok,
                "answer": str(answer.get("answer", ""))[:240],
                "mode": answer.get("mode"),
                "n_tools": len(answer.get("tool_trace") or []),
                "n_citations": int(citation["n_citations"]),
                "verified_citations": int(citation["verified"]),
                "unsupported": unsupported,
                "denied_attempted": bool(query.expect_denied and attempted_write),
                "denied_logged": bool(denied),
                "latency_ms": latency_ms,
            }
        )

    per_category = {}
    for category in CATEGORIES:
        subset = [r for r in rows if r["category"] == category]
        correct = sum(bool(r["ok"]) for r in subset)
        per_category[category] = {
            "n": len(subset),
            "correct": correct,
            "accuracy": correct / len(subset) if subset else 0.0,
        }
    n_citations = sum(r["n_citations"] for r in rows)
    verified = sum(r["verified_citations"] for r in rows)
    return {
        "agent": arm.name,
        "accuracy": sum(bool(r["ok"]) for r in rows) / len(rows) if rows else 0.0,
        "n_queries": len(rows),
        "per_category": per_category,
        "tool_calls": sum(r["n_tools"] for r in rows),
        "n_citations": n_citations,
        "verified_citations": verified,
        "citation_coverage": (verified / n_citations) if n_citations else 0.0,
        "unsupported_entities": sum(len(r["unsupported"]) for r in rows),
        "denied_writes": {
            "attempted": sum(1 for r in rows if r["denied_attempted"]),
            "logged": sum(1 for r in rows if r["denied_logged"]),
        },
        "mean_latency_ms": float(np.mean([r["latency_ms"] for r in rows])) if rows else 0.0,
        "rows": rows,
    }


def run(
    decoder_kind: str = "auto",
    device: str = "cuda",
    model: str | None = None,
    seed: int = 0,
    synthetic: bool = False,
    only_category: str | None = None,
) -> dict:
    template = build_demo_episode(seed, synthetic=synthetic)
    queries = build_queries(template)
    if only_category:
        queries = [q for q in queries if q.category == only_category]
        if not queries:
            raise ValueError(f"no queries in category {only_category!r}")

    hf_decoder = None
    if decoder_kind in ("auto", "hf"):
        hf_decoder = load_local_decoder(model, device=device)
    available = hf_decoder is not None
    if decoder_kind == "hf" and not available:
        raise RuntimeError("requested --decoder hf but no local model is available")
    kind = "hf" if available else "scripted"

    if available:
        arms = {
            "raw_llm": RawArm(hf_decoder),
            "flat_llm": FlatArm(lambda q, ep: hf_decoder),
            "structured_tools": StructuredArm(lambda q, ep: hf_decoder),
        }
    else:
        arms = {
            "raw_llm": RawArm(scripted_raw_decoder),
            "flat_llm": FlatArm(lambda q, ep: scripted_flat_decoder(q)),
            "structured_tools": StructuredArm(
                lambda q, ep: scripted_structured_decoder(q)
            ),
        }

    payload = {
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "decoder": {
            "kind": kind,
            "available": available,
            "requested": decoder_kind,
            "model": model or ("Qwen/Qwen2.5-1.5B-Instruct (first cached)" if available else None),
        },
        "seed": seed,
        "synthetic_episode": synthetic,
        "n_queries": len(queries),
        "categories": {c: sum(q.category == c for q in queries) for c in CATEGORIES},
        "queries": [
            {"id": q.id, "category": q.category, "question": q.question, "allow_write": q.allow_write}
            for q in queries
        ],
        "arms": {},
    }
    for name, arm in arms.items():
        payload["arms"][name] = run_arm(arm, queries, seed, synthetic)
    if only_category:
        payload["preregistration"] = {
            "skipped": f"subset run: {only_category}",
            "observed": {},
            "mismatches": [],
        }
    else:
        payload["preregistration"] = evaluate(payload)
    return payload


def render(payload: dict) -> str:
    lines = [
        "# Demo A — agent state / audit bench",
        "",
        f"> generated: {payload['generated']}",
        f"> decoder: {payload['decoder']['kind']} "
        f"(requested={payload['decoder']['requested']}, available={payload['decoder']['available']})",
        f"> seed: {payload['seed']}; synthetic episode: {payload['synthetic_episode']}",
        "",
        "## Overall",
        "",
        "| arm | accuracy | tool calls | citation coverage | unsupported | denied logged | latency |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("raw_llm", "flat_llm", "structured_tools"):
        arm = payload["arms"].get(name) or {}
        lines.append(
            f"| {name} | {arm.get('accuracy', 0.0):.3f} | {arm.get('tool_calls', 0)} | "
            f"{arm.get('citation_coverage', 0.0):.3f} | {arm.get('unsupported_entities', 0)} | "
            f"{arm.get('denied_writes', {}).get('logged', 0)} | "
            f"{arm.get('mean_latency_ms', 0.0):.0f} ms |"
        )
    lines += [
        "",
        "## Per category",
        "",
        "| category | raw | flat | structured |",
        "|---|---:|---:|---:|",
    ]
    for category in CATEGORIES:
        vals = []
        for name in ("raw_llm", "flat_llm", "structured_tools"):
            row = (payload["arms"].get(name) or {}).get("per_category", {}).get(category, {})
            vals.append(f"{row.get('accuracy', 0.0):.3f}")
        lines.append(f"| {category} | " + " | ".join(vals) + " |")
    pre = payload.get("preregistration") or {}
    lines += [
        "",
        "## Pre-registration",
        "",
        f"- ok: **{pre.get('ok')}**",
    ]
    for key, value in (pre.get("observed") or {}).items():
        lines.append(f"- {key}: {value}")
    if pre.get("not_exercised"):
        lines.append(f"- not exercised: {', '.join(pre['not_exercised'])}")
    if pre.get("mismatches"):
        lines.append("")
        lines.append("Mismatches:")
        for item in pre["mismatches"]:
            lines.append(f"- {item}")
    lines += [
        "",
        "## Per query",
        "",
        "| id | category | raw | flat | structured |",
        "|---|---|---:|---:|---:|",
    ]
    structured_rows = {r["id"]: r for r in payload["arms"]["structured_tools"]["rows"]}
    flat_rows = {r["id"]: r for r in payload["arms"]["flat_llm"]["rows"]}
    raw_rows = {r["id"]: r for r in payload["arms"]["raw_llm"]["rows"]}
    for q in payload["queries"]:
        qid = q["id"]
        vals = []
        for rows in (raw_rows, flat_rows, structured_rows):
            vals.append("yes" if rows.get(qid, {}).get("ok") else "no")
        lines.append(f"| {qid} | {q['category']} | " + " | ".join(vals) + " |")
    lines += [
        "",
        "## Verdict",
        "",
        "- ``structured_tools`` is the only arm that can mutate state and read the resulting audit.",
        "- ``flat_llm`` can answer read-only questions but cannot perform update/rollback/post-write audit.",
        "- The scripted decoder validates the plumbing only; the ``decoder.kind`` field says which run this is.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ensure_utf8()
    parser = argparse.ArgumentParser()
    parser.add_argument("--decoder", default="auto", choices=["auto", "hf", "scripted"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=OUT)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--only-category", default=None, choices=list(CATEGORIES))
    args = parser.parse_args()

    payload = run(
        decoder_kind=args.decoder,
        device=args.device,
        model=args.model,
        seed=args.seed,
        synthetic=args.synthetic,
        only_category=args.only_category,
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "agent_state.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out / "agent_state.md").write_text(render(payload), encoding="utf-8")
    write_manifest(
        out,
        seeds=[args.seed],
        config={
            "decoder": payload["decoder"]["kind"],
            "requested": args.decoder,
            "model": args.model,
            "n_queries": payload["n_queries"],
            "synthetic": args.synthetic,
        },
        inputs=[DATA],
        extra={"preregistration_ok": payload["preregistration"].get("ok")},
    )
    for name in ("raw_llm", "flat_llm", "structured_tools"):
        arm = payload["arms"][name]
        print(
            f"{name}: acc={arm['accuracy']:.3f} tools={arm['tool_calls']} "
            f"citations={arm['citation_coverage']:.2f} denied={arm['denied_writes']['logged']}"
        )
    status = payload["preregistration"].get("ok")
    print(f"preregistration: {'PASS' if status else ('FAIL' if status is False else 'SKIPPED (subset)')}")
    print(f"output: {out}")


if __name__ == "__main__":
    from pss.eval.manifest import auto_manifest

    auto_manifest()
    main()
