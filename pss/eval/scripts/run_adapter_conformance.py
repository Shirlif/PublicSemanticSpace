"""Run adapter conformance on one bundle (P3-8)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pss.sensors.adapters.contact import BundleContactAdapter
from pss.sensors.adapters.demo_platform import DemoPlatformVisionAdapter
from pss.sensors.adapters.proprio import BundleProprioAdapter
from pss.sensors.adapters.vision import BundleVisionAdapter
from pss.sensors.conformance import run_conformance

ADAPTERS = {
    "vision": BundleVisionAdapter,
    "proprio": BundleProprioAdapter,
    "contact": BundleContactAdapter,
    "demo": DemoPlatformVisionAdapter,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--adapter", choices=("all", *ADAPTERS), default="all")
    ap.add_argument("--out", default="reports/experiments/p3_conformance")
    ap.add_argument("--variant", default="full")
    ap.add_argument("--max-diff", type=float, default=0.01)
    args = ap.parse_args()

    names = list(ADAPTERS) if args.adapter == "all" else [args.adapter]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for name in names:
        result = run_conformance(
            args.bundle,
            ADAPTERS[name],
            variant=args.variant,
            max_diff=args.max_diff,
        )
        results.append(result)
        print(
            f"{name}: passed={result.passed} frames={result.frames} "
            f"metric={result.metric} diff={result.metric_diff}"
        )
        (out / f"{name}_conformance.json").write_text(
            json.dumps(result.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    (out / "conformance.json").write_text(
        json.dumps([r.to_dict() for r in results], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"output: {out}")


if __name__ == "__main__":
    main()
