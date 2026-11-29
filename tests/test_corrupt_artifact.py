"""Corrupt runtime artifacts fail fast unless the fallback is explicitly allowed.

Missing artifacts keep the existing ``FileNotFoundError`` behavior (covered by
``test_runtime_fallback.py``).  This module covers the other half: a file that
exists but cannot be parsed raises ``RuntimeError`` naming the path and the
original exception; ``PSS_ALLOW_FALLBACK=1`` warns and restores the legacy
fallback.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import pytest

import pss.runtime.layers as layers
import pss.runtime.perception as perception_mod

TORCH_LOADERS = [
    ("RELATION_CKPT", "_load_relation_head", "relation_head.pt"),
    ("ACTIVE_CKPT", "_load_active_policy", "active_policy.pt"),
    ("WRITE_CKPT", "_load_write_policy", "write_policy.pt"),
]


@pytest.mark.parametrize("constant,loader,filename", TORCH_LOADERS)
def test_layer_loader_fails_fast_on_corrupt_checkpoint(
    monkeypatch, tmp_path, constant, loader, filename
):
    monkeypatch.delenv(layers.FALLBACK_ENV, raising=False)
    path = tmp_path / filename
    path.write_bytes(b"this is not a torch checkpoint")
    monkeypatch.setattr(layers, constant, path)

    with pytest.raises(RuntimeError) as excinfo:
        getattr(layers, loader)()

    message = str(excinfo.value)
    assert str(path.resolve()) in message
    assert "could not be loaded" in message
    assert layers.FALLBACK_ENV in message
    assert excinfo.value.__cause__ is not None


@pytest.mark.parametrize("constant,loader,filename", TORCH_LOADERS)
def test_layer_loader_warns_and_falls_back_on_corrupt_checkpoint(
    monkeypatch, tmp_path, constant, loader, filename
):
    monkeypatch.setenv(layers.FALLBACK_ENV, "1")
    path = tmp_path / filename
    path.write_bytes(b"this is not a torch checkpoint")
    monkeypatch.setattr(layers, constant, path)

    with pytest.warns(RuntimeWarning, match="could not be loaded"):
        result = getattr(layers, loader)()

    assert result is None


def test_relation_rules_fail_fast_on_corrupt_json(monkeypatch, tmp_path):
    monkeypatch.delenv(layers.FALLBACK_ENV, raising=False)
    path = tmp_path / "rules.json"
    path.write_text("{not valid json", encoding="utf-8")
    monkeypatch.setattr(layers, "RULES_CKPT", path)

    with pytest.raises(RuntimeError) as excinfo:
        layers._load_relation_rules()

    message = str(excinfo.value)
    assert str(path.resolve()) in message
    assert "JSONDecodeError" in message
    assert excinfo.value.__cause__ is not None


def test_relation_rules_warn_and_return_hand_written_with_env(monkeypatch, tmp_path):
    monkeypatch.setenv(layers.FALLBACK_ENV, "1")
    path = tmp_path / "rules.json"
    path.write_text("{not valid json", encoding="utf-8")
    monkeypatch.setattr(layers, "RULES_CKPT", path)

    from pss.reasoning.relations.rules import RelationRuleSet

    with pytest.warns(RuntimeWarning, match="could not be loaded"):
        rules = layers._load_relation_rules()

    assert isinstance(rules, RelationRuleSet)
    assert rules.source == "hand"


# ---------------------------------------------------------------------------
# perception.py


def _weights_service(allow_fallback: bool = False) -> perception_mod.PerceptionService:
    service = object.__new__(perception_mod.PerceptionService)
    service.config = perception_mod.PerceptionConfig(allow_fallback=allow_fallback)
    return service


def _models():
    return SimpleNamespace(weights=None, vision=SimpleNamespace(image_size=8))


def _stub_builders(monkeypatch):
    good = SimpleNamespace(out_dim=6, image_size=8)
    monkeypatch.setattr(perception_mod, "build_vision_encoder", lambda *a, **k: good)
    monkeypatch.setattr(perception_mod, "build_tactile_encoder", lambda *a, **k: good)


def test_perception_weights_fail_fast_on_corrupt_metrics(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(perception_mod.FALLBACK_ENV, raising=False)
    metrics = tmp_path / "prototypes" / "metrics.json"
    metrics.parent.mkdir()
    metrics.write_text("{not valid json", encoding="utf-8")

    with pytest.raises(RuntimeError) as excinfo:
        _weights_service()._load_weights(str(tmp_path / "proj"))

    message = str(excinfo.value)
    assert str(metrics.resolve()) in message
    assert "JSONDecodeError" in message
    assert excinfo.value.__cause__ is not None


def test_perception_weights_warn_on_corrupt_metrics_with_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(perception_mod.FALLBACK_ENV, "1")
    metrics = tmp_path / "prototypes" / "metrics.json"
    metrics.parent.mkdir()
    metrics.write_text("{not valid json", encoding="utf-8")

    with pytest.warns(RuntimeWarning, match="could not be parsed"):
        weights = _weights_service()._load_weights(str(tmp_path / "proj"))

    assert weights is None


def test_perception_service_fails_fast_on_corrupt_projection(monkeypatch, tmp_path):
    _stub_builders(monkeypatch)
    monkeypatch.delenv(perception_mod.FALLBACK_ENV, raising=False)
    projection = tmp_path / "proj"
    projection.mkdir()
    projection_weights = projection / "vision.pt"
    projection_weights.write_bytes(b"not a torch state dict")

    def broken_load(*args, **kwargs):
        raise ValueError("invalid projection payload")

    monkeypatch.setattr(perception_mod, "load_perception_models", broken_load)

    with pytest.raises(RuntimeError) as excinfo:
        perception_mod.PerceptionService(
            config=perception_mod.PerceptionConfig(projection_dir=str(projection)),
            device="cpu",
        )

    message = str(excinfo.value)
    assert str(projection_weights.resolve()) in message
    assert "invalid projection payload" in message
    assert excinfo.value.__cause__ is not None


def test_perception_service_warns_and_falls_back_on_corrupt_projection(
    monkeypatch, tmp_path
):
    _stub_builders(monkeypatch)
    monkeypatch.setenv(perception_mod.FALLBACK_ENV, "1")
    projection = tmp_path / "proj"
    projection.mkdir()
    (projection / "vision.pt").write_bytes(b"not a torch state dict")

    calls = {"n": 0}

    def flaky_load(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("invalid projection payload")
        return _models()

    monkeypatch.setattr(perception_mod, "load_perception_models", flaky_load)

    with pytest.warns(RuntimeWarning, match="falling back"):
        service = perception_mod.PerceptionService(
            config=perception_mod.PerceptionConfig(projection_dir=str(projection)),
            device="cpu",
        )

    assert service.fallback is True
    assert "ValueError" in service.error
    assert service.models is not None


def test_perception_corrupt_metrics_propagates_exact_path(monkeypatch, tmp_path):
    """A corrupt metrics file must name itself, not the projection directory."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(perception_mod.FALLBACK_ENV, raising=False)
    _stub_builders(monkeypatch)
    projection = tmp_path / "proj"
    projection.mkdir()
    (projection / "vision.pt").write_bytes(b"projection-stub")
    metrics = tmp_path / "prototypes" / "metrics.json"
    metrics.parent.mkdir()
    metrics.write_text("{not valid json", encoding="utf-8")
    monkeypatch.setattr(
        perception_mod, "load_perception_models", lambda *a, **k: _models()
    )

    with pytest.raises(RuntimeError) as excinfo:
        perception_mod.PerceptionService(
            config=perception_mod.PerceptionConfig(projection_dir=str(projection)),
            device="cpu",
        )

    message = str(excinfo.value)
    assert str(metrics.resolve()) in message
    # The outer loader must not rewrite the path to vision.pt.
    assert "vision.pt" not in message


def test_existing_corrupt_artifact_does_not_warn_without_env(monkeypatch, tmp_path):
    monkeypatch.delenv(layers.FALLBACK_ENV, raising=False)
    path = tmp_path / "rules.json"
    path.write_text("{not valid json", encoding="utf-8")
    monkeypatch.setattr(layers, "RULES_CKPT", path)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(RuntimeError):
            layers._load_relation_rules()

    assert not [w for w in caught if layers.FALLBACK_ENV in str(w.message)]
