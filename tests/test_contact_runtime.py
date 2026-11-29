from __future__ import annotations

import json

import pandas as pd

from pss.runtime.variants import build_runtime
from pss.sensors.adapters.contact import (
    BundleContactAdapter,
    contact_event_count,
    ingest_contact,
)


def _bundle(root):
    pd.DataFrame(
        [
            {
                "physics_step": 0,
                "t_s": 0.0,
                "instance_id": "cube_00",
                "contact_points": ["table"],
                "net_force_n": 1.5,
                "in_contact_with": ["table"],
                "grasped_by": "",
            },
            {
                "physics_step": 0,
                "t_s": 0.0,
                "instance_id": "cube_01",
                "contact_points": [],
                "net_force_n": 0.0,
                "in_contact_with": [],
                "grasped_by": "",
            },
        ]
    ).to_parquet(root / "gt.parquet", index=False)
    (root / "manifest.json").write_text(
        json.dumps({"spec": {"id": "test", "hash": "sha256:test"}}),
        encoding="utf-8",
    )
    return root


def test_contact_relations_enter_runtime(tmp_path):
    bundle = _bundle(tmp_path)
    frames = list(BundleContactAdapter(bundle).read())
    runtime = build_runtime("full", tier="oracle")
    added = ingest_contact(runtime, frames)
    assert added == 1
    assert contact_event_count(frames) == 1
    rel = runtime.state.relations[0]
    assert (rel.source, rel.predicate, rel.target) == ("cube_00", "in_contact_with", "table")


def test_no_relations_variant_ignores_contact(tmp_path):
    bundle = _bundle(tmp_path)
    frames = list(BundleContactAdapter(bundle).read())
    runtime = build_runtime("no_relations", tier="oracle")
    assert ingest_contact(runtime, frames) == 0
    assert runtime.state.relations == []
