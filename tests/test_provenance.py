from __future__ import annotations

from pss.isaac.runner import _source_provenance


def test_source_provenance_shape():
    provenance = _source_provenance()
    assert isinstance(provenance["pss_commit"], str)
    assert provenance["pss_commit"]
    assert isinstance(provenance["pss_dirty"], bool)
    assert isinstance(provenance["pss_dirty_key_files"], list)
    hashes = provenance["source_sha256"]
    assert "pss/isaac/skills.py" in hashes
    assert "scripts/run_s4.py" in hashes
    for value in hashes.values():
        assert value is None or (len(value) == 64 and all(c in "0123456789abcdef" for c in value))
