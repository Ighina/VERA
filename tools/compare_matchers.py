#!/usr/bin/env python3
"""
Put the matcher variants of a scoring run side by side.

Every recall number in this project is conditional on when the matcher decides
two differently-worded statements describe the same error.  That decision is a
hyperparameter, so the honest way to report a result is with its sensitivity to
it — this prints exactly that table.

Reads the per-matcher archives ``output/benchmark/scores_<mode>_<variant>.json``
written by ``run.py score``:

    python run.py score --mode reference                          # embedding @0.72
    python run.py score --mode reference --match-threshold 0.62
    python run.py score --mode reference --matcher llm --judge-provider claude
    python tools/compare_matchers.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def _load(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _fmt(value: Any, ci: Dict[str, Any] | None = None) -> str:
    if not isinstance(value, (int, float)):
        return "—"
    out = f"{value:.3f}"
    if ci:
        out += f" [{ci['lo']:.3f}, {ci['hi']:.3f}]"
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--mode", default="reference", choices=["reference", "gold"])
    args = parser.parse_args()

    bench = Path(args.output_dir) / "benchmark"
    files = sorted(bench.glob(f"scores_{args.mode}_*.json"))
    if not files:
        print(f"No per-matcher archives in {bench} for mode '{args.mode}'.")
        print("Run `python run.py score` at least once (they are written from now on).")
        return 1

    reports = {p.stem.replace(f"scores_{args.mode}_", ""): _load(p) for p in files}
    arms: List[str] = sorted({
        arm for r in reports.values() for arm in (r.get("per_arm") or {})
    })
    metrics = next(
        (r.get("metrics") for r in reports.values() if r.get("metrics")), ["recall"]
    )

    print(f"# Matcher sensitivity — mode: {args.mode}\n")
    for metric in metrics:
        print(f"## {metric}\n")
        header = "| variant | " + " | ".join(f"`{a}`" for a in arms) + " | targets matched |"
        print(header)
        print("| --- |" + " ---: |" * (len(arms) + 1))
        for variant, report in sorted(reports.items()):
            per_arm = report.get("per_arm") or {}
            cells = []
            for arm in arms:
                entry = per_arm.get(arm) or {}
                cells.append(_fmt(entry.get(metric), (entry.get("ci") or {}).get(metric)))
            matched = sum((per_arm.get(a) or {}).get("n_matched", 0) for a in arms)
            total = report.get("n_targets", 0)
            print(f"| `{variant}` | " + " | ".join(cells) + f" | {matched}/{total} |")
        print()

    print("The spread across rows is the measurement's dependence on an alignment")
    print("hyperparameter. If it is wide, calibrate the matcher against human")
    print("judgement before quoting any single row as the result.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
