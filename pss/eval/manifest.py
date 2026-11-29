"""Provenance manifest for experiment outputs.

A result file without its code state is a number you cannot reproduce.  This
module writes a ``manifest.json`` next to any result directory so that every
reported number can be traced back to the commit, seeds, config and inputs
that produced it.

Design constraints:

* no imports from the rest of ``pss`` -- the manifest must be usable from any
  runner, including ones that cannot import torch/mujoco;
* missing git (tarball checkout) is recorded as ``null`` rather than failing;
* inputs are hashed by content, so a re-generated cache is detectable.

Usage from a runner::

    from pss.eval.manifest import write_manifest

    write_manifest(
        out,
        seeds=seeds,
        config={"width": args.width, "height": args.height},
        inputs=[cache_path],
        extra={"stages": stages, "n_rows": len(rows)},
    )

Legacy runners that write ``eval/results/<run>/`` themselves can call
``auto_manifest()`` once at entry: it snapshots the result directory and writes
a ``mode="auto"`` manifest for every new/changed top-level directory at exit.
An explicit manifest written by the runner is never overwritten.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import platform
import subprocess
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

MANIFEST_NAME = "manifest.json"
MANIFEST_SCHEMA = 1


def _git(args: Iterable[str], cwd: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout.strip() or None


def _git_state(cwd: Path) -> dict[str, Any]:
    commit = _git(["rev-parse", "HEAD"], cwd)
    if commit is None:
        return {"commit": None, "dirty": None, "branch": None}
    status = _git(["status", "--porcelain"], cwd)
    return {
        "commit": commit,
        "dirty": bool(status) if status is not None else None,
        "branch": _git(["rev-parse", "--abbrev-ref", "HEAD"], cwd),
    }


def sha256_file(path: str | Path) -> str | None:
    """Content hash of ``path``; ``None`` if it does not exist."""
    p = Path(path)
    if not p.is_file():
        return None
    digest = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe_input(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    return {
        "path": str(p),
        "exists": p.exists(),
        "bytes": p.stat().st_size if p.is_file() else None,
        "sha256": sha256_file(p),
    }


def _package_versions(names: Iterable[str]) -> dict[str, str | None]:
    from importlib import metadata

    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def build_manifest(
    *,
    seeds: Iterable[int] | None = None,
    config: Mapping[str, Any] | None = None,
    inputs: Iterable[str | Path] | None = None,
    extra: Mapping[str, Any] | None = None,
    cwd: str | Path | None = None,
    packages: Iterable[str] = ("numpy", "scipy", "scikit-learn", "torch", "mujoco"),
) -> dict[str, Any]:
    """Collect the provenance record for one experiment run."""
    root = Path(cwd) if cwd is not None else Path(__file__).resolve().parents[2]
    return {
        "schema": MANIFEST_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": _git_state(root),
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "packages": _package_versions(packages),
        "seeds": list(seeds) if seeds is not None else None,
        "config": dict(config) if config is not None else None,
        "inputs": [describe_input(p) for p in (inputs or ())],
        "extra": dict(extra) if extra is not None else None,
    }


def write_manifest(
    out_dir: str | Path,
    *,
    seeds: Iterable[int] | None = None,
    config: Mapping[str, Any] | None = None,
    inputs: Iterable[str | Path] | None = None,
    extra: Mapping[str, Any] | None = None,
    cwd: str | Path | None = None,
    packages: Iterable[str] = ("numpy", "scipy", "scikit-learn", "torch", "mujoco"),
    filename: str = MANIFEST_NAME,
) -> Path:
    """Write ``manifest.json`` into ``out_dir`` and return its path."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(
        seeds=seeds,
        config=config,
        inputs=inputs,
        extra=extra,
        cwd=cwd,
        packages=packages,
    )
    path = out / filename
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _parse_seeds(argv: list[str]) -> list[int] | None:
    """Seeds from ``--seed N`` / ``--seeds a b c`` (``=`` forms included)."""
    seeds: list[int] = []

    def _add(parts: Iterable[str]) -> None:
        for part in parts:
            text = str(part).strip()
            if not text:
                continue
            try:
                seeds.append(int(text))
            except ValueError:
                continue

    index = 0
    while index < len(argv):
        token = str(argv[index])
        if token == "--seed" and index + 1 < len(argv):
            _add(argv[index + 1 : index + 2])
            index += 2
            continue
        if token.startswith("--seed="):
            _add([token.split("=", 1)[1]])
        elif token == "--seeds":
            index += 1
            while index < len(argv) and not str(argv[index]).startswith("-"):
                _add(str(argv[index]).replace(",", " ").split())
                index += 1
            continue
        elif token.startswith("--seeds="):
            _add(token.split("=", 1)[1].replace(",", " ").split())
        index += 1
    # Preserve order, drop duplicates.
    return list(dict.fromkeys(seeds)) or None


def _snapshot_results(root: Path) -> dict[str, tuple[int, int]]:
    """mtime_ns + size for each top-level directory under ``root``."""
    snapshot: dict[str, tuple[int, int]] = {}
    if not root.is_dir():
        return snapshot
    for entry in root.iterdir():
        if not entry.is_dir():
            continue
        try:
            stat = entry.stat()
        except OSError:
            continue
        snapshot[entry.name] = (stat.st_mtime_ns, stat.st_size)
    return snapshot


def auto_manifest(*, argv: list[str] | None = None):
    """Write ``mode="auto"`` manifests for new/changed result dirs at exit.

    Call once at process entry.  ``eval/results/`` is snapshotted relative to
    the current working directory; at ``atexit`` every top-level directory that
    appeared or changed gets ``manifest.json`` unless one already exists.
    Input hashes are not collected (``inputs=[]``), hence the ``auto`` marker.

    Returns the finalizer (also registered with :mod:`atexit`) so tests and
    long-lived tools can flush deterministically.  Any failure is warned about
    and swallowed: provenance must never change a runner's exit code.
    """
    argv_list = list(sys.argv[1:] if argv is None else argv)
    try:
        root = Path("eval/results").resolve()
        before = _snapshot_results(root)
    except Exception as exc:  # pragma: no cover - filesystem edge
        warnings.warn(
            f"auto_manifest: could not snapshot eval/results: "
            f"{type(exc).__name__}: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return lambda: None

    finished = {"done": False}

    def finalize() -> None:
        if finished["done"]:
            return
        finished["done"] = True
        try:
            if not root.is_dir():
                return
            after = _snapshot_results(root)
            changed = sorted(
                name for name, signature in after.items()
                if before.get(name) != signature
            )
            for name in changed:
                target = root / name / MANIFEST_NAME
                if target.exists():
                    # An explicit runner-written manifest wins.
                    continue
                manifest = build_manifest(
                    seeds=_parse_seeds(argv_list),
                    config={"argv": argv_list},
                    inputs=[],
                )
                manifest["mode"] = "auto"
                target.write_text(
                    json.dumps(manifest, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
        except Exception as exc:
            warnings.warn(
                f"auto_manifest: could not write manifest: "
                f"{type(exc).__name__}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )

    atexit.register(finalize)
    return finalize


__all__ = [
    "MANIFEST_NAME",
    "MANIFEST_SCHEMA",
    "auto_manifest",
    "build_manifest",
    "describe_input",
    "sha256_file",
    "write_manifest",
]
