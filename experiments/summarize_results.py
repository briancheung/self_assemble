#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from statistics import mean, pstdev
from typing import Dict, List

PAPER_TARGETS = {
    "sal": 0.5191,
    "sgd": 0.5036,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize CIFAR-10 metrics.json files.")
    parser.add_argument("--output-root", type=str, required=True)
    parser.add_argument("--name-regex", type=str, default=".*")
    parser.add_argument("--method", choices=["sal", "sgd", "all"], default="all")
    parser.add_argument("--as-percent", action="store_true", default=False)
    parser.add_argument("--write-json", type=str, default="")
    return parser.parse_args()


def _safe_mean(xs: List[float]) -> float:
    return mean(xs) if xs else float("nan")


def _safe_std(xs: List[float]) -> float:
    return pstdev(xs) if len(xs) > 1 else 0.0


def main() -> None:
    args = parse_args()
    root = Path(args.output_root)
    matcher = re.compile(args.name_regex)

    rows = []
    for metrics_path in root.glob("*/metrics.json"):
        run_name = metrics_path.parent.name
        if not matcher.search(run_name):
            continue
        with metrics_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        method = payload.get("method", "")
        if args.method != "all" and method != args.method:
            continue

        best = float(payload.get("best_test_acc", float("nan")))
        final = float(payload.get("final_test_acc", float("nan")))
        history = payload.get("history", [])
        diverged = any(
            (
                (isinstance(h.get("train_loss"), float) and not math.isfinite(h.get("train_loss")))
                or (isinstance(h.get("test_loss"), float) and not math.isfinite(h.get("test_loss")))
            )
            for h in history
        )
        rows.append(
            {
                "run_name": run_name,
                "method": method,
                "best_test_acc": best,
                "final_test_acc": final,
                "diverged": diverged,
                "path": str(metrics_path),
            }
        )

    rows.sort(key=lambda x: x["run_name"])

    if not rows:
        print("No matching runs.")
        return

    by_method: Dict[str, List[Dict[str, object]]] = {}
    for row in rows:
        by_method.setdefault(row["method"], []).append(row)

    for method, group in sorted(by_method.items()):
        best_vals = [float(r["best_test_acc"]) for r in group if math.isfinite(float(r["best_test_acc"]))]
        final_vals = [float(r["final_test_acc"]) for r in group if math.isfinite(float(r["final_test_acc"]))]
        n_diverged = sum(1 for r in group if bool(r["diverged"]))

        best_mean = _safe_mean(best_vals)
        best_std = _safe_std(best_vals)
        final_mean = _safe_mean(final_vals)
        final_std = _safe_std(final_vals)

        scale = 100.0 if args.as_percent else 1.0
        print(f"\n[{method}] n={len(group)} diverged={n_diverged}")
        print(f"best_test_acc:  mean={best_mean * scale:.4f} std={best_std * scale:.4f}")
        print(f"final_test_acc: mean={final_mean * scale:.4f} std={final_std * scale:.4f}")

        if method in PAPER_TARGETS:
            target = PAPER_TARGETS[method]
            gap = (best_mean - target) * scale
            print(f"paper_target(best): {target * scale:.4f} gap={gap:+.4f}")

    print("\nRuns:")
    for row in rows:
        best = float(row["best_test_acc"])
        final = float(row["final_test_acc"])
        scale = 100.0 if args.as_percent else 1.0
        print(
            f"- {row['run_name']} [{row['method']}] "
            f"best={best * scale:.4f} final={final * scale:.4f} "
            f"diverged={row['diverged']}"
        )

    if args.write_json:
        out_path = Path(args.write_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"rows": rows}
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\nWrote summary JSON: {out_path}")


if __name__ == "__main__":
    main()
