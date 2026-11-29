from __future__ import annotations

import hashlib
import json

from pss.eval.manifest import build_manifest, describe_input, sha256_file, write_manifest


def test_sha256_file_matches_content(tmp_path):
    payload = b"hello provenance"
    p = tmp_path / "input.bin"
    p.write_bytes(payload)
    assert sha256_file(p) == hashlib.sha256(payload).hexdigest()
    assert sha256_file(tmp_path / "missing.bin") is None


def test_describe_input_records_missing_file(tmp_path):
    entry = describe_input(tmp_path / "nope.json")
    assert entry["exists"] is False
    assert entry["sha256"] is None
    assert entry["bytes"] is None


def test_write_manifest_roundtrip(tmp_path):
    inp = tmp_path / "rows.json"
    inp.write_text('{"rows": []}', encoding="utf-8")
    out = tmp_path / "out"

    path = write_manifest(
        out,
        seeds=[0, 1, 2],
        config={"width": 96, "height": 72},
        inputs=[inp],
        extra={"stages": ["r0"], "n_rows": 0},
        cwd=tmp_path,
    )

    assert path == out / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["schema"] == 1
    assert manifest["seeds"] == [0, 1, 2]
    assert manifest["config"] == {"width": 96, "height": 72}
    assert manifest["extra"] == {"stages": ["r0"], "n_rows": 0}
    assert manifest["inputs"][0]["sha256"] == sha256_file(inp)
    assert manifest["inputs"][0]["exists"] is True
    assert manifest["git"]["commit"] is None  # tmp_path is not a git checkout
    assert manifest["python"]["version"]


def test_build_manifest_keeps_absolute_git_state_when_asked(tmp_path):
    # The repository root is a git checkout; asking for its state must not fail.
    manifest = build_manifest(seeds=[0])
    assert isinstance(manifest["git"], dict)
    assert "commit" in manifest["git"]
