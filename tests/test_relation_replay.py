from __future__ import annotations

import json

import pandas as pd

from pss.detect.replay import replay_bundle
from pss.detect.session_replay import replay_session


def _tiny_bundle(root):
    rows = []
    for step in range(5):
        for j, (identity, pos) in enumerate(
            (("a", [0.0, 0.0, 0.0]), ("b", [1.0, 0.0, 0.0]))
        ):
            rows.append(
                {
                    "step": step,
                    "t_s": step / 10.0,
                    "camera": "overhead",
                    "det_id": f"{step}_{j}",
                    "bbox_xyxy": [0.0, 0.0, 1.0, 1.0],
                    "score": 0.9,
                    "class_pred": "cube",
                    "pose_xyz": pos,
                    "pose_quat": [1.0, 0.0, 0.0, 0.0],
                    "emb": [1.0, 0.0] if j == 0 else [0.0, 1.0],
                    "emb_ref": identity,
                }
            )
    pd.DataFrame(rows).to_parquet(root / "obs_detections.parquet", index=False)
    gt = pd.DataFrame(
        [
            {"physics_step": step, "instance_id": identity, "pose_xyz": pos}
            for step in range(5)
            for identity, pos in (
                ("a", [0.0, 0.0, 0.0]),
                ("b", [1.0, 0.0, 0.0]),
            )
        ]
    )
    gt.to_parquet(root / "gt.parquet", index=False)
    (root / "manifest.json").write_text(
        json.dumps({"spec": {"id": "test", "hash": "sha256:test"}}),
        encoding="utf-8",
    )
    return root


def _force_left_of(monkeypatch):
    monkeypatch.setattr(
        "pss.detect.replay._relation_config",
        lambda _: (["left_of"], 0.02),
    )


def test_replay_full_records_relations(tmp_path, monkeypatch):
    bundle = _tiny_bundle(tmp_path)
    _force_left_of(monkeypatch)
    _, full = replay_bundle(bundle, write=False, variant="full")
    assert "relations_n" in full.columns
    assert int(full["relations_n"].max()) > 0


def test_replay_no_relations_control_is_empty(tmp_path, monkeypatch):
    bundle = _tiny_bundle(tmp_path)
    _force_left_of(monkeypatch)
    _, null = replay_bundle(bundle, write=False, variant="no_relations")
    assert "relations_n" in null.columns
    assert int(null["relations_n"].abs().max()) == 0


def test_replay_written_trace_has_relations_n(tmp_path, monkeypatch):
    bundle = _tiny_bundle(tmp_path)
    _force_left_of(monkeypatch)
    _, _ = replay_bundle(bundle, write=True, variant="full")
    written = pd.read_parquet(tmp_path / "pss_trace.parquet")
    assert "relations_n" in written.columns
    assert int(written["relations_n"].max()) > 0


def test_session_replay_records_relations(tmp_path, monkeypatch):
    bundle = _tiny_bundle(tmp_path)
    monkeypatch.setattr(
        "pss.detect.session_replay._relation_config",
        lambda _: (["left_of"], 0.02),
    )
    _, report = replay_session([bundle], rollback_test=False, variant="full")
    full = pd.DataFrame(report["pss_trace"])
    assert "relations_n" in full.columns
    assert int(full["relations_n"].max()) > 0

    _, report_null = replay_session(
        [bundle], rollback_test=False, variant="no_relations"
    )
    null = pd.DataFrame(report_null["pss_trace"])
    assert "relations_n" in null.columns
    assert int(null["relations_n"].abs().max()) == 0
