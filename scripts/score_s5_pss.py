"""Aggregate S5-PSS per-episode reports into a per-fault recovery scorecard.

Each episode is produced by ``scripts/run_s5_pss.py --fault K --seed S``.
The main table is ``variant=full`` on ``base_fixed``; other variants are
reported separately so the main table is never mixed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

FAULTS = (
    "occlusion_insert",
    "object_relocate",
    "object_remove",
    "grasp_slip",
    "camera_dropout",
    "lighting_shock",
    "twin_swap",
    "joint_limit",
    "base_disturb",
    "path_blocked",
)


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="scorecards/s5_pss")
    parser.add_argument("--out", default="scorecards/S5_pss")
    parser.add_argument("--main-variant", default="full")
    args = parser.parse_args()

    root = Path(args.dir)
    episodes: list[dict] = []
    for path in sorted(root.glob("*.json")):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        report["_report"] = str(path)
        episodes.append(report)
    if not episodes:
        raise SystemExit(f"no episode reports under {root}")

    def group(rows: list[dict]) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for fault in FAULTS:
            fault_rows = [r for r in rows if r.get("fault") == fault]
            if not fault_rows:
                out[fault] = {"n": 0, "missing": True}
                continue
            values = [float(bool(r.get("recovery"))) for r in fault_rows]
            k = int(sum(values))
            n = len(values)
            lo, hi = _wilson(k, n)
            out[fault] = {
                "n": n,
                "recoveries": k,
                "recovery_rate": float(np.mean(values)),
                "recovery_ci95_wilson": [lo, hi],
                "attempts_mean": float(np.mean([float(r.get("attempts") or 0) for r in fault_rows])),
                "seeds": sorted(int(r["seed"]) for r in fault_rows),
                "bundles": [r.get("bundle") for r in fault_rows],
                "reports": [r["_report"] for r in fault_rows],
            }
        return out

    main_rows = [r for r in episodes if r.get("variant") == args.main_variant]
    main = group(main_rows)
    by_variant = {
        variant: group([r for r in episodes if r.get("variant") == variant])
        for variant in sorted({str(r.get("variant")) for r in episodes})
    }
    spec_hashes = sorted({str(r.get("spec_hash")) for r in episodes if r.get("spec_hash")})
    payload = {
        "suite": "S5-PSS",
        "base_mode": "base_fixed",
        "device_class": "dev",
        "detector_tier": "oracle",
        "spec_hashes": spec_hashes,
        "main_variant": args.main_variant,
        "n_episodes": len(episodes),
        "per_fault": main,
        "by_variant": by_variant,
        "note": (
            "PSS in the loop (not scripted baseline); oracle GT boxes/poses; "
            "base_disturb/path_blocked are event-only on base_fixed; "
            "recovery = goal still reached after injection"
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    lines = [
        "# S5-PSS fault recovery (dev, base_fixed)",
        "",
        f"- main variant: `{args.main_variant}`  episodes: {len(main_rows)}  "
        f"spec hashes: {', '.join(spec_hashes) or 'n/a'}",
        "- PSS in the loop; recovery = goal still reached after injection.",
        "- `base_disturb` / `path_blocked` are event-only on `base_fixed` (ADR-001).",
        "",
        "| fault | n | recovery | 95% CI (Wilson) | attempts |",
        "|---|---|---|---|---|",
    ]
    for fault in FAULTS:
        r = main.get(fault, {})
        if r.get("missing") or r.get("n", 0) == 0:
            lines.append(f"| {fault} | 0 | - | - | - |")
            continue
        lo, hi = r["recovery_ci95_wilson"]
        lines.append(
            f"| {fault} | {r['n']} | {r['recovery_rate']:.3f} | "
            f"[{lo:.3f}, {hi:.3f}] | {r['attempts_mean']:.1f} |"
        )
    if len(by_variant) > 1:
        lines += ["", "## Ablation variants (appendix)", "", "| variant | fault | n | recovery |", "|---|---|---|---|"]
        for variant, faults in by_variant.items():
            if variant == args.main_variant:
                continue
            for fault in FAULTS:
                r = faults.get(fault, {})
                if r.get("missing") or r.get("n", 0) == 0:
                    continue
                lines.append(f"| {variant} | {fault} | {r['n']} | {r['recovery_rate']:.3f} |")
    lines += [
        "",
        "Bundles: `bundles/dev/s4_pss_pick_place/<hash8>/<variant>/<fault>/seed<k>/`.",
        "Per-episode reports: `scorecards/s5_pss/<fault>_<variant>_seed<k>.json`.",
        "dev caveat: 3 seeds per fault; official 3 seeds x 20 episodes per fault.",
    ]
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
