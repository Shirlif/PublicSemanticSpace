"""S6: generate detections, replay every seed session, write the memory scorecard.

Each seed is a continuous session of sub-episode bundles.  PSS state persists
across the sub-episodes of one session and is reset between seeds.  The
scorecard reports per-seed values plus mean/std/95% CI, and keeps
``old_forgetting`` separate from ``edited_accuracy`` (design section 11 item 6).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pss.detect.oracle import detect_oracle, write_detections
from pss.detect.session_replay import replay_session
from pss.metrics.memory import compute_memory_metrics

METRICS = ("edited_accuracy", "old_forgetting", "forgetting_rate", "id_retention", "rollback_exactness")


def _ci95(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return 1.96 * math.sqrt(variance / len(values))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", default="bundles/dev/s6_memory")
    parser.add_argument("--out", default="scorecards")
    args = parser.parse_args()
    root = Path(args.session)
    seed_dirs = sorted(p for p in root.glob("*/seed*") if p.is_dir())
    if not seed_dirs:
        seed_dirs = sorted(p for p in root.glob("seed*") if p.is_dir())
    if not seed_dirs:
        raise FileNotFoundError(f"no S6 session under {root}")

    per_seed = []
    spec_hashes = set()
    for seed_dir in seed_dirs:
        bundles = sorted(p for p in seed_dir.glob("ep*") if p.is_dir())
        if not bundles:
            continue
        for bundle in bundles:
            write_detections(bundle, detect_oracle(bundle))
            manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
            if manifest.get("spec", {}).get("hash"):
                spec_hashes.add(manifest["spec"]["hash"])
        trace, report = replay_session(bundles)
        metrics = compute_memory_metrics(
            trace, rollback_exactness=report.get("rollback_exactness", 0.0)
        )
        seed = int(seed_dir.name.replace("seed", ""))
        per_seed.append(
            {
                "seed": seed,
                "session": str(seed_dir),
                "episodes": report.get("episodes"),
                "tracks": report.get("tracks"),
                "rollback_changed_state": report.get("rollback_changed_state"),
                **{name: float(metrics.get(name, 0.0)) for name in METRICS},
                "samples": metrics.get("samples"),
                "edited_samples": metrics.get("edited_samples"),
            }
        )

    aggregate = {}
    for name in METRICS:
        values = [float(row[name]) for row in per_seed]
        aggregate[name] = {
            "mean": sum(values) / len(values),
            "std": (sum((v - sum(values) / len(values)) ** 2 for v in values) / (len(values) - 1)) ** 0.5
            if len(values) > 1
            else 0.0,
            "ci95": _ci95(values),
            "min": min(values),
            "max": max(values),
        }

    payload = {
        "suite": "S6",
        "device_class": "dev",
        "detector_tier": "oracle",
        "spec_hashes": sorted(spec_hashes),
        "seeds": [row["seed"] for row in per_seed],
        "n_sessions": len(per_seed),
        "metrics": aggregate,
        "per_seed": per_seed,
        "note": "oracle detections; PSS state persists within a session and resets between seeds",
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "S6.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    lines = [
        "# S6 long-horizon memory (dev)",
        "",
        f"- sessions: {len(per_seed)}  seeds: {[row['seed'] for row in per_seed]}",
        f"- spec hashes: {', '.join(sorted(spec_hashes)) or 'n/a'}",
        "",
        "| metric | mean | std | 95% CI | min | max |",
        "|---|---|---|---|---|---|",
    ]
    for name in METRICS:
        m = aggregate[name]
        lines.append(
            f"| {name} | {m['mean']:.4f} | {m['std']:.4f} | +/-{m['ci95']:.4f} | "
            f"{m['min']:.4f} | {m['max']:.4f} |"
        )
    lines += [
        "",
        "`old_forgetting` is reported separately from `edited_accuracy` (design section 11 item 6).",
        "S6 uses oracle detections; PSS state persists across sub-episodes and objects are",
        "physically relocated between them.",
        "",
        "## bundles",
        "",
    ]
    for row in per_seed:
        lines.append(f"- seed {row['seed']}: `{row['session']}`")
    (out / "S6.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
