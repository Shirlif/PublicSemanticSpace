"""Fail-fast vs opt-in fallback for runtime checkpoints.

Two paths per loader:

* missing artifact + no opt-in -> ``FileNotFoundError`` naming the absolute
  path and ``PSS_ALLOW_FALLBACK``;
* missing artifact + ``PSS_ALLOW_FALLBACK=1`` -> the old fallback value plus a
  ``RuntimeWarning``.

Artifacts that exist keep their old behavior.  The tests monkeypatch the
checkpoint constants to ``tmp_path`` so they do not read the repository's
gitignored weights and never need MuJoCo; torch is only imported by the
perception module itself.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

import pss.runtime.layers as layers
import pss.runtime.perception as perception_mod

LAYER_LOADERS = [
    ("RELATION_CKPT", "_load_relation_head", "relation_head.pt"),
    ("ACTIVE_CKPT", "_load_active_policy", "active_policy.pt"),
    ("WRITE_CKPT", "_load_write_policy", "write_policy.pt"),
    ("RULES_CKPT", "_load_relation_rules", "rules.json"),
]


# ---------------------------------------------------------------------------
# layers.py


@pytest.mark.parametrize("constant,loader,filename", LAYER_LOADERS)
def test_layer_loader_fails_fast_when_artifact_missing(
    monkeypatch, tmp_path, constant, loader, filename
):
    monkeypatch.delenv(layers.FALLBACK_ENV, raising=False)
    missing = tmp_path / filename
    monkeypatch.setattr(layers, constant, missing)

    with pytest.raises(FileNotFoundError) as excinfo:
        getattr(layers, loader)()

    message = str(excinfo.value)
    assert str(missing.resolve()) in message
    assert layers.FALLBACK_ENV in message
    assert "fallback" in message.lower()


@pytest.mark.parametrize("constant,loader,filename", LAYER_LOADERS)
def test_layer_loader_uses_legacy_fallback_with_env(
    monkeypatch, tmp_path, constant, loader, filename
):
    monkeypatch.setenv(layers.FALLBACK_ENV, "1")
    monkeypatch.setattr(layers, constant, tmp_path / filename)

    with pytest.warns(RuntimeWarning, match=layers.FALLBACK_ENV):
        result = getattr(layers, loader)()

    if constant == "RULES_CKPT":
        from pss.reasoning.relations.rules import RelationRuleSet

        assert isinstance(result, RelationRuleSet)
    else:
        assert result is None


def test_relation_rules_artifact_still_loads(monkeypatch, tmp_path):
    rules_path = tmp_path / "rules.json"
    rules_path.write_text(
        json.dumps(
            {
                "near_dist": 0.2,
                "contact_pad": 0.03,
                "bin_half": 0.04,
                "bin_z": 0.015,
                "version": 7,
                "source": "learned",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv(layers.FALLBACK_ENV, raising=False)
    monkeypatch.setattr(layers, "RULES_CKPT", rules_path)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rules = layers._load_relation_rules()

    assert rules.version == 7
    assert rules.source == "learned"
    assert rules.near_dist == pytest.approx(0.2)
    assert not [w for w in caught if layers.FALLBACK_ENV in str(w.message)]


def test_entity_layer_fails_fast_when_defaults_missing(monkeypatch, tmp_path):
    monkeypatch.delenv(layers.FALLBACK_ENV, raising=False)
    monkeypatch.setattr(layers, "RELATION_CKPT", tmp_path / "relation_head.pt")

    with pytest.raises(FileNotFoundError, match=layers.FALLBACK_ENV):
        layers.EntityLayer()


def test_relation_fact_layer_fails_fast_when_rules_missing(monkeypatch, tmp_path):
    monkeypatch.delenv(layers.FALLBACK_ENV, raising=False)
    monkeypatch.setattr(layers, "RULES_CKPT", tmp_path / "rules.json")

    with pytest.raises(FileNotFoundError, match=layers.FALLBACK_ENV):
        layers.RelationFactLayer()


def test_layers_restore_hand_written_defaults_with_env(monkeypatch, tmp_path):
    monkeypatch.setenv(layers.FALLBACK_ENV, "1")
    for constant, _, filename in LAYER_LOADERS:
        monkeypatch.setattr(layers, constant, tmp_path / filename)

    with pytest.warns(RuntimeWarning):
        entity = layers.EntityLayer()
        facts = layers.RelationFactLayer()

    components = layers.components(entity, facts)
    assert components["relation_head"] is False
    assert components["active_policy"] is False
    assert components["write_policy"] is False
    assert components["fallback"]["relation_head"] == "symbolic records only"
    assert components["fallback"]["write_policy"] == "write-all"


# ---------------------------------------------------------------------------
# perception.py


def _weights_service(allow_fallback: bool) -> perception_mod.PerceptionService:
    service = object.__new__(perception_mod.PerceptionService)
    service.config = perception_mod.PerceptionConfig(allow_fallback=allow_fallback)
    return service


def _models():
    return SimpleNamespace(weights=None, vision=SimpleNamespace(image_size=8))


def _stub_perception(monkeypatch):
    good = SimpleNamespace(out_dim=6, image_size=8)
    monkeypatch.setattr(perception_mod, "build_vision_encoder", lambda *a, **k: good)
    monkeypatch.setattr(perception_mod, "build_tactile_encoder", lambda *a, **k: good)
    monkeypatch.setattr(
        perception_mod, "load_perception_models", lambda *a, **k: _models()
    )


def test_load_weights_fails_fast_when_metrics_missing(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(perception_mod.FALLBACK_ENV, raising=False)
    service = _weights_service(allow_fallback=False)

    with pytest.raises(FileNotFoundError) as excinfo:
        service._load_weights(str(tmp_path / "proj"))

    message = str(excinfo.value)
    assert str((tmp_path / "prototypes" / "metrics.json").resolve()) in message
    assert perception_mod.FALLBACK_ENV in message


def test_load_weights_falls_back_with_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(perception_mod.FALLBACK_ENV, "1")
    service = _weights_service(allow_fallback=False)

    with pytest.warns(RuntimeWarning, match=perception_mod.FALLBACK_ENV):
        weights = service._load_weights(str(tmp_path / "proj"))

    assert weights is None


def test_load_weights_uses_existing_metrics(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(perception_mod.FALLBACK_ENV, raising=False)
    metrics_dir = tmp_path / "prototypes"
    metrics_dir.mkdir()
    (metrics_dir / "metrics.json").write_text(
        json.dumps({"weights": {"vision": 0.8, "tactile": 0.2}}), encoding="utf-8"
    )
    service = _weights_service(allow_fallback=False)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        weights = service._load_weights(str(tmp_path / "proj"))

    assert weights == {"vision": 0.8, "tactile": 0.2}
    assert not [w for w in caught if perception_mod.FALLBACK_ENV in str(w.message)]


def test_perception_service_fails_fast_when_projection_missing(monkeypatch, tmp_path):
    _stub_perception(monkeypatch)
    monkeypatch.delenv(perception_mod.FALLBACK_ENV, raising=False)
    missing = tmp_path / "missing_projection"

    with pytest.raises(FileNotFoundError) as excinfo:
        perception_mod.PerceptionService(
            config=perception_mod.PerceptionConfig(projection_dir=str(missing)),
            device="cpu",
        )

    message = str(excinfo.value)
    assert str((missing / "vision.pt").resolve()) in message
    assert perception_mod.FALLBACK_ENV in message


def test_perception_service_falls_back_with_env(monkeypatch, tmp_path):
    _stub_perception(monkeypatch)
    monkeypatch.setenv(perception_mod.FALLBACK_ENV, "1")

    with pytest.warns(RuntimeWarning, match=perception_mod.FALLBACK_ENV):
        service = perception_mod.PerceptionService(
            config=perception_mod.PerceptionConfig(
                projection_dir=str(tmp_path / "missing_projection")
            ),
            device="cpu",
        )

    assert service.fallback is True
    assert "FileNotFoundError" in service.error
    assert service.models is not None


def test_perception_service_loads_existing_artifacts(monkeypatch, tmp_path):
    _stub_perception(monkeypatch)
    monkeypatch.delenv(perception_mod.FALLBACK_ENV, raising=False)
    projection = tmp_path / "proj"
    projection.mkdir()
    (projection / "vision.pt").write_bytes(b"projection-stub")
    metrics_dir = tmp_path / "prototypes"
    metrics_dir.mkdir()
    (metrics_dir / "metrics.json").write_text(
        json.dumps({"weights": {"vision": 0.8}}), encoding="utf-8"
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        service = perception_mod.PerceptionService(
            config=perception_mod.PerceptionConfig(projection_dir=str(projection)),
            device="cpu",
        )

    assert service.fallback is False
    assert service.error == ""
    assert service.models.weights == {"vision": 0.8}
    assert not [w for w in caught if perception_mod.FALLBACK_ENV in str(w.message)]


# ---------------------------------------------------------------------------
# import contract: the runtime package must not pull torch/mujoco

BLOCKED_IMPORT_SCRIPT = r"""
import importlib.abc
import sys


class _BlockHeavyStacks(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"torch", "mujoco"}:
            raise ModuleNotFoundError(
                f"blocked optional dependency: {fullname}", name=fullname
            )
        return None


sys.meta_path.insert(0, _BlockHeavyStacks())

import pss.runtime
from pss.runtime import (
    CognitiveState,
    EntityLayer,
    PSSRuntime,
    RelationFactLayer,
    UncertaintyService,
)

for symbol in (
    PSSRuntime,
    EntityLayer,
    RelationFactLayer,
    CognitiveState,
    UncertaintyService,
):
    assert callable(symbol), symbol
assert "torch" not in sys.modules
assert "mujoco" not in sys.modules
print("runtime-import-ok")
"""


def test_import_pss_runtime_without_torch_or_mujoco():
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(root), env.get("PYTHONPATH", "")) if part
    )
    proc = subprocess.run(
        [sys.executable, "-c", BLOCKED_IMPORT_SCRIPT],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "runtime-import-ok" in proc.stdout

