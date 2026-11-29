"""Import-contract tests for the base dependency graph.

The package must import with only numpy + PyYAML installed.  We enforce that in
a subprocess with ``sys.meta_path`` blockers for the optional training (torch)
and simulation (mujoco) stacks, then check in the normal environment that the
historical public import paths still resolve to the same objects.

``pss.runtime`` is intentionally not asserted here: it currently pulls
``pss.runtime.layers`` -> ``pss.memory.Tracker`` (which imports torch through
``pss.memory.perception``).  That dependency lives outside this change.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]

_BLOCKER = textwrap.dedent(
    """
    import importlib.abc
    import sys


    class _BlockOptionalStack(importlib.abc.MetaPathFinder):
        blocked = {"torch", "mujoco"}

        def find_spec(self, fullname, path=None, target=None):
            if fullname.split(".", 1)[0] in self.blocked:
                raise ModuleNotFoundError(
                    f"No module named {fullname!r} (blocked for import smoke test)",
                    name=fullname,
                )
            return None


    sys.meta_path.insert(0, _BlockOptionalStack())
    """
)


def _run_with_optional_stack_blocked(script: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(_REPO_ROOT), env.get("PYTHONPATH", "")])
    )
    return subprocess.run(
        [sys.executable, "-c", _BLOCKER + textwrap.dedent(script)],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        env=env,
    )


def test_packages_import_without_torch_or_mujoco():
    """`import pss.memory/heads/events/sim` survives the base install."""
    result = _run_with_optional_stack_blocked(
        """
        import pss.memory
        import pss.heads
        import pss.events
        import pss.sim
        print("imports-ok")
        """
    )
    assert result.returncode == 0, result.stderr
    assert "imports-ok" in result.stdout


def test_dependency_light_symbols_resolve_without_optional_stack():
    """PEP 562 lazy exports keep the historical symbol imports working."""
    result = _run_with_optional_stack_blocked(
        """
        from pss.memory import AttentionScheduler, SceneGraph, Track, WorkingMemory
        from pss.heads import ActionHead, CallableAdapter, TextHead, ValueHead
        from pss.events import (
            ARMS,
            ContactConfig,
            ContactEvent,
            build_scenario,
            run_bench,
            segment_signal,
        )
        from pss.sim import dataset

        assert hasattr(dataset, "load_sample")
        print("symbols-ok")
        """
    )
    assert result.returncode == 0, result.stderr
    assert "symbols-ok" in result.stdout


def test_missing_optional_dependency_is_not_swallowed():
    """Accessing a symbol that needs mujoco raises the real error."""
    result = _run_with_optional_stack_blocked(
        """
        import pss.sim

        try:
            pss.sim.CATEGORY_SPECS
        except ModuleNotFoundError as exc:
            assert exc.name == "mujoco", exc.name
            print("mujoco-surfaced")
        else:
            raise AssertionError("CATEGORY_SPECS should require mujoco")
        """
    )
    assert result.returncode == 0, result.stderr
    assert "mujoco-surfaced" in result.stdout


def test_learned_heads_report_training_stack_missing():
    """A torch-backed learned head raises ModuleNotFoundError(torch/mujoco)."""
    result = _run_with_optional_stack_blocked(
        """
        try:
            from pss.heads.action import LearnedActionHead  # noqa: F401
        except ModuleNotFoundError as exc:
            assert (exc.name or "").split(".", 1)[0] in {"torch", "mujoco"}, exc.name
            print("training-stack-surfaced")
        else:
            raise AssertionError("LearnedActionHead should require the training stack")
        """
    )
    assert result.returncode == 0, result.stderr
    assert "training-stack-surfaced" in result.stdout


def test_key_symbols_import_in_normal_environment():
    """With the optional stacks installed, all historical imports still work."""
    from pss.events import ARMS, ContactConfig, build_scenario, run_bench
    from pss.heads import ActionHead, CallableAdapter, TextHead, ValueHead
    from pss.memory import AttentionScheduler, SceneGraph, Track, WorkingMemory

    assert ActionHead is not None
    assert ValueHead is not None
    assert TextHead is not None
    assert CallableAdapter is not None
    assert SceneGraph is not None and Track is not None
    assert AttentionScheduler is not None and WorkingMemory is not None
    assert ARMS is not None and ContactConfig is not None
    assert callable(build_scenario) and callable(run_bench)

    pytest.importorskip("torch")
    from pss.memory import Tracker, TrackerConfig

    assert Tracker is not None and TrackerConfig is not None


def test_lazy_exports_are_the_defining_objects():
    """Lazy re-exports must not create wrapper classes or copies."""
    from pss.heads import ActionHead, ValueHead
    from pss.heads.action import ActionHead as DirectActionHead
    from pss.heads.value import ValueHead as DirectValueHead
    from pss.memory import SceneGraph, Track
    from pss.memory.scene_graph import SceneGraph as DirectSceneGraph
    from pss.memory.scene_graph import Track as DirectTrack

    assert ActionHead is DirectActionHead
    assert ValueHead is DirectValueHead
    assert SceneGraph is DirectSceneGraph
    assert Track is DirectTrack
