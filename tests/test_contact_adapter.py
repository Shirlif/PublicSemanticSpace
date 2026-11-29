from __future__ import annotations

import json

import pandas as pd

from pss.sensors.adapters.contact import BundleContactAdapter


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


def test_contact_adapter_reads_gt_rows(tmp_path):
    BundleContactAdapter(_bundle(tmp_path)).read(tmp_path)
    frames = list(BundleContactAdapter(tmp_path).read())
    assert len(frames) == 2
    assert {f.modality for f in frames} == {"contact"}
    assert frames[0].payload["instance_id"] == "cube_00"
    assert frames[0].payload["net_force_n"] == 1.5


def test_contact_manifest_available():
    assert BundleContactAdapter.manifest.field("contact").available is True
