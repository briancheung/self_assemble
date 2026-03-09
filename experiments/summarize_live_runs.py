#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from statistics import mean
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize live or completed grouped metrics.json runs.")
    parser.add_argument("--output-root", type=str, required=True)
    parser.add_argument("--name-regex", type=str, required=True)
    parser.add_argument("--baseline-regex", type=str, default="")
    parser.add_argument("--method", choices=["sal", "sgd", "all"], default="all")
    parser.add_argument("--as-percent", action="store_true", default=False)
    parser.add_argument("--write-json", type=str, default="")
    return parser.parse_args()


def extract_seed(run_name: str) -> int | None:
    match = re.search(r"(?:^|_)seed(\d+)(?:_|$)", run_name)
    if not match:
        return None
    return int(match.group(1))


def extract_job_id(run_name: str) -> int:
    match = re.search(r"job(\d+)", run_name)
    if not match:
        return -1
    return int(match.group(1))


def load_rows(root: Path, pattern: re.Pattern[str], method: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for metrics_path in root.glob("*/metrics.json"):
        run_name = metrics_path.parent.name
        if not pattern.search(run_name):
            continue
        try:
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue

        row_method = str(payload.get("method", ""))
        if method != "all" and row_method != method:
            continue

        history = payload.get("history", [])
        if not isinstance(history, list):
            history = []
        last = history[-1] if history else {}
        rows.append(
            {
                "run_name": run_name,
                "metrics_path": str(metrics_path),
                "method": row_method,
                "status": str(payload.get("status", "")),
                "seed": extract_seed(run_name),
                "job_id": extract_job_id(run_name),
                "epochs_logged": len(history),
                "last_epoch": int(last.get("epoch", 0) or 0),
                "last_test_acc": float(last.get("test_acc", float("nan"))),
                "best_test_acc": float(payload.get("best_test_acc", float("nan"))),
                "final_test_acc": float(payload.get("final_test_acc", float("nan"))),
                "history": history,
            }
        )

    rows.sort(key=lambda row: (row["seed"] is None, row["seed"], row["run_name"]))
    return rows


def baseline_index(rows: list[dict[str, Any]]) -> dict[int | None, list[dict[str, Any]]]:
    index: dict[int | None, list[dict[str, Any]]] = {}
    for row in rows:
        index.setdefault(row["seed"], []).append(row)
    for value in index.values():
        value.sort(key=lambda row: (row["job_id"], row["run_name"]))
    return index


def pick_baseline(
    current_row: dict[str, Any],
    indexed_baselines: dict[int | None, list[dict[str, Any]]],
) -> dict[str, Any] | None:
    seed = current_row["seed"]
    if seed in indexed_baselines:
        return indexed_baselines[seed][-1]
    if None in indexed_baselines and len(indexed_baselines[None]) == 1:
        return indexed_baselines[None][0]
    return None


def best_to_epoch(history: list[dict[str, Any]], epoch: int) -> float:
    vals = [
        float(row.get("test_acc", float("nan")))
        for row in history
        if int(row.get("epoch", 0) or 0) <= epoch and math.isfinite(float(row.get("test_acc", float("nan"))))
    ]
    if not vals:
        return float("nan")
    return max(vals)


def maybe_scale(value: float, scale: float) -> str:
    if not math.isfinite(value):
        return "nan"
    return f"{value * scale:.4f}"


def main() -> None:
    args = parse_args()
    root = Path(args.output_root)
    matcher = re.compile(args.name_regex)
    rows = load_rows(root, matcher, args.method)

    if not rows:
        print("No matching runs.")
        return

    baselines: list[dict[str, Any]] = []
    baseline_by_seed: dict[int | None, list[dict[str, Any]]] = {}
    if args.baseline_regex:
        baselines = load_rows(root, re.compile(args.baseline_regex), args.method)
        baseline_by_seed = baseline_index(baselines)

    scale = 100.0 if args.as_percent else 1.0
    deltas_last: list[float] = []
    deltas_best: list[float] = []

    summary_rows: list[dict[str, Any]] = []
    for row in rows:
        summary = {
            "run_name": row["run_name"],
            "status": row["status"],
            "seed": row["seed"],
            "epochs_logged": row["epochs_logged"],
            "last_epoch": row["last_epoch"],
            "last_test_acc": row["last_test_acc"],
            "best_test_acc": row["best_test_acc"],
            "final_test_acc": row["final_test_acc"],
            "metrics_path": row["metrics_path"],
        }

        baseline_row = pick_baseline(row, baseline_by_seed) if baseline_by_seed else None
        if baseline_row is not None and row["last_epoch"] > 0:
            baseline_history = baseline_row["history"]
            baseline_at_epoch = next(
                (
                    hist_row
                    for hist_row in baseline_history
                    if int(hist_row.get("epoch", 0) or 0) == row["last_epoch"]
                ),
                None,
            )
            baseline_last = (
                float(baseline_at_epoch.get("test_acc", float("nan"))) if baseline_at_epoch is not None else float("nan")
            )
            baseline_best = best_to_epoch(baseline_history, row["last_epoch"])
            delta_last = row["last_test_acc"] - baseline_last if math.isfinite(baseline_last) else float("nan")
            delta_best = row["best_test_acc"] - baseline_best if math.isfinite(baseline_best) else float("nan")
            if math.isfinite(delta_last):
                deltas_last.append(delta_last)
            if math.isfinite(delta_best):
                deltas_best.append(delta_best)
            summary.update(
                {
                    "baseline_run_name": baseline_row["run_name"],
                    "baseline_last_test_acc_at_epoch": baseline_last,
                    "baseline_best_test_acc_to_epoch": baseline_best,
                    "delta_last_test_acc": delta_last,
                    "delta_best_test_acc": delta_best,
                }
            )

        summary_rows.append(summary)

    current_last_vals = [float(row["last_test_acc"]) for row in summary_rows if math.isfinite(float(row["last_test_acc"]))]
    current_best_vals = [float(row["best_test_acc"]) for row in summary_rows if math.isfinite(float(row["best_test_acc"]))]

    print(f"runs={len(summary_rows)}")
    print(f"mean_last_test_acc={maybe_scale(mean(current_last_vals), scale)}")
    print(f"mean_best_test_acc={maybe_scale(mean(current_best_vals), scale)}")
    if deltas_last:
        print(f"mean_delta_last_test_acc={maybe_scale(mean(deltas_last), scale)}")
    if deltas_best:
        print(f"mean_delta_best_test_acc={maybe_scale(mean(deltas_best), scale)}")

    print("\nRuns:")
    for row in summary_rows:
        pieces = [
            f"{row['run_name']}",
            f"status={row['status']}",
            f"epoch={row['last_epoch']}",
            f"best={maybe_scale(float(row['best_test_acc']), scale)}",
            f"last={maybe_scale(float(row['last_test_acc']), scale)}",
        ]
        if row["seed"] is not None:
            pieces.insert(1, f"seed={row['seed']}")
        if "delta_last_test_acc" in row:
            pieces.append(f"delta_last={maybe_scale(float(row['delta_last_test_acc']), scale)}")
        if "delta_best_test_acc" in row:
            pieces.append(f"delta_best={maybe_scale(float(row['delta_best_test_acc']), scale)}")
        print("- " + " ".join(pieces))

    if args.write_json:
        out_path = Path(args.write_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"rows": summary_rows}, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote summary JSON: {out_path}")


if __name__ == "__main__":
    main()
