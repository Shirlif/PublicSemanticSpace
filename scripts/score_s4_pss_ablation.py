"""Aggregate S4-PSS per-episode reports into a 9-variant ablation scorecard.

Each episode is produced by ``scripts/run_s4_pss.py --variant V --seed K`` and
written as a JSON report.  This script groups by variant, reports success rate
with a 95% interval, and computes paired deltas vs ``full`` on the shared seeds.

Usage::

    python scripts/score_s4_pss_ablation.py --dir scorecards/s4_pss_ablation
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

VARIANTS = (
    "full",
    "no_entity",
    "no_relations",
    "no_memory",
    "no_active_set",
    "no_uncertainty",
    "no_audit",
    "flat_context",
    "no_tools",
)


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _paired_bootstrap(a: list[float], b: list[float], *, n_boot: int = 5000, seed: int = 0):
    """Paired bootstrap CI for mean(a) - mean(b); lists must be seed-aligned."""
    if len(a) != len(b) or not a:
        return None
    rng = np.random.default_rng(seed)
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    diffs = a_arr - b_arr
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boot = diffs[idx].mean(axis=1)
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="scorecards/s4_pss_ablation")
    parser.add_argument("--out", default="scorecards/S4_pss_ablation")
    parser.add_argument("--variant", default="full")
    args = parser.parse_args()

    root = Path(args.dir)
    episodes: list[dict] = []
    for path in sorted(root.glob("*.json")):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        report.setdefault("variant", path.stem.rsplit("_seed", 1)[0])
        report.setdefault("seed", int(path.stem.rsplit("_seed", 1)[-1]))
        report["_report"] = str(path)
        episodes.append(report)
    if not episodes:
        raise SystemExit(f"no episode reports under {root}")

    by_variant: dict[str, list[dict]] = {}
    for ep in episodes:
        by_variant.setdefault(str(ep["variant"]), []).append(ep)

    base_rows = by_variant.get(args.variant, [])
    base_by_seed = {int(ep["seed"]): float(bool(ep.get("task_success"))) for ep in base_rows}

    results: dict[str, dict] = {}
    for variant in VARIANTS:
        rows = by_variant.get(variant)
        if not rows:
            results[variant] = {"n": 0, "missing": True}
            continue
        successes = [float(bool(ep.get("task_success"))) for ep in rows]
        n = len(successes)
        k = int(sum(successes))
        lo, hi = _wilson(k, n)
        seeds = sorted(int(ep["seed"]) for ep in rows)
        paired = [
            (int(ep["seed"]), float(bool(ep.get("task_success"))))
            for ep in rows
            if int(ep["seed"]) in base_by_seed
        ]
        delta = None
        delta_ci = None
        if variant != args.variant and len(paired) == len(base_by_seed) and paired:
            a = [v for _, v in paired]
            b = [base_by_seed[s] for s, _ in paired]
            delta = float(np.mean(a) - np.mean(b))
            delta_ci = _paired_bootstrap(a, b)
        results[variant] = {
            "n": n,
            "seeds": seeds,
            "successes": k,
            "success_rate": float(np.mean(successes)),
            "success_ci95_wilson": [lo, hi],
            "steps_mean": float(np.mean([float(ep.get("steps") or 0) for ep in rows])),
            "delta_vs_full": delta,
            "delta_ci95": list(delta_ci) if delta_ci else None,
            "bundles": [ep.get("bundle") for ep in rows],
            "reports": [ep["_report"] for ep in rows],
        }

    spec_hashes = sorted({str(ep.get("spec_hash")) for ep in episodes if ep.get("spec_hash")})
    device_classes = sorted({str(ep.get("device_class")) for ep in episodes if ep.get("device_class")})
    payload = {
        "suite": "S4-PSS-ablation",
        "device_class": device_classes[0] if len(device_classes) == 1 else device_classes,
        "detector_tier": "oracle",
        "spec_hashes": spec_hashes,
        "variants": [v for v in VARIANTS if v in by_variant],
        "n_episodes": len(episodes),
        "results": results,
        "note": (
            "dev only; oracle GT boxes/poses, no GT ids; paired bootstrap on shared seeds; "
            "flat_context/no_tools are expected to fail selection/planning by construction"
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.with_suffix(".json")).write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    lines = [
        "# S4-PSS 9-variant ablation (dev)",
        "",
        f"- episodes: {len(episodes)}  seeds per variant: "
        f"{sorted({len(v) for v in by_variant.values()})}",
        f"- spec hashes: {', '.join(spec_hashes) or 'n/a'}",
        "- oracle GT boxes/poses (no GT ids); success = GT cup in bin AND all skills ok.",
        "",
        "| variant | n | success | 95% CI (Wilson) | delta vs full | delta 95% CI | steps |",
        "|---|---|---|---|---|---|---|",
    ]
    for variant in VARIANTS:
        r = results.get(variant, {})
        if r.get("missing") or r.get("n", 0) == 0:
            lines.append(f"| {variant} | 0 | - | - | - | - | - |")
            continue
        lo, hi = r["success_ci95_wilson"]
        delta = "-" if r["delta_vs_full"] is None else f"{r['delta_vs_full']:+.3f}"
        dci = (
            "-"
            if r["delta_ci95"] is None
            else f"[{r['delta_ci95'][0]:+.3f}, {r['delta_ci95'][1]:+.3f}]"
        )
        lines.append(
            f"| {variant} | {r['n']} | {r['success_rate']:.3f} | "
            f"[{lo:.3f}, {hi:.3f}] | {delta} | {dci} | {r['steps_mean']:.0f} |"
        )
    lines += [
        "",
        "Bundles: `bundles/dev/s4_pss_pick_place/<hash8>/<variant>/seed<k>/`.",
        "Per-episode reports: `scorecards/s4_pss_ablation/<variant>_seed<k>.json`.",
        "dev caveat: 3 seeds, not the official 9 x 50 x 3; deltas are preliminary.",
    ]
    (out.with_suffix(".md")).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
