#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import os
from dataclasses import replace
from pathlib import Path
from statistics import mean, pstdev
from typing import List

from sal.runner import RunConfig, train_sal
from sal.utils import write_json


def _parse_float_list(raw: str) -> List[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_int_list(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep downstream width ratios for SAL on CIFAR-10.")
    parser.add_argument("--ratios", type=str, default="1.0,2.0,4.0,5.0,7.5,8.0,10.0")
    parser.add_argument("--seeds", type=str, default="0")

    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--train-subset", type=int, default=None)
    parser.add_argument("--test-subset", type=int, default=None)

    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--hidden-width", type=int, default=200)
    parser.add_argument("--init-mode", choices=["random", "sgd_like"], default="random")
    parser.add_argument("--init-dist", choices=["gaussian", "orthogonal"], default="gaussian")
    parser.add_argument("--forward-init-dist", choices=["gaussian", "orthogonal"], default=None)
    parser.add_argument("--feedback-init-dist", choices=["gaussian", "orthogonal"], default=None)
    parser.add_argument("--init-scale", type=float, default=1.0)
    parser.add_argument("--forward-init-scale", type=float, default=None)
    parser.add_argument("--feedback-init-scale", type=float, default=None)
    parser.add_argument("--sgd-like-alpha", type=float, default=0.0)

    parser.add_argument("--base-lr", type=float, default=0.005)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--loss-type", choices=["ce", "mse"], default="ce")
    parser.add_argument("--downstream-activation", choices=["linear", "relu_jacobian"], default="linear")
    parser.add_argument("--output-activation", choices=["linear", "relu"], default="linear")
    parser.add_argument("--sal-update-variant", choices=["equation", "pseudocode"], default="equation")

    parser.add_argument("--lr-w-ratio", type=float, default=1.0)
    parser.add_argument("--lr-v-ratio", type=float, default=0.5)
    parser.add_argument("--lr-bar-w-ratio", type=float, default=2.0)
    parser.add_argument("--lr-bar-v-ratio", type=float, default=1.0)
    parser.add_argument("--update-clip", type=float, default=None)
    parser.add_argument("--weight-clip", type=float, default=None)
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--warmup-w-scale", type=float, default=1.0)
    parser.add_argument("--warmup-v-scale", type=float, default=1.0)
    parser.add_argument("--warmup-bar-w-scale", type=float, default=1.0)
    parser.add_argument("--warmup-bar-v-scale", type=float, default=1.0)

    parser.add_argument("--run-name", type=str, default="width_sweep")
    parser.add_argument("--output-dir", type=str, default="")
    parser.add_argument("--data-root", type=str, default="")
    parser.add_argument("--log-every", type=int, default=50)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ratios = _parse_float_list(args.ratios)
    seeds = _parse_int_list(args.seeds)

    project_root = Path(__file__).resolve().parents[1]
    default_data_root = os.environ.get("DATA_ROOT", str(project_root / "data"))
    default_output_root = os.environ.get("OUTPUT_ROOT", str(project_root / "outputs"))
    output_root = Path(args.output_dir or default_output_root)

    base_config = RunConfig(
        seed=0,
        device=args.device,
        data_root=args.data_root or default_data_root,
        output_dir=str(output_root),
        run_name="",
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        train_subset=args.train_subset,
        test_subset=args.test_subset,
        depth=args.depth,
        hidden_width=args.hidden_width,
        downstream_width=args.hidden_width,
        init_mode=args.init_mode,
        init_dist=args.init_dist,
        forward_init_dist=args.forward_init_dist,
        feedback_init_dist=args.feedback_init_dist,
        init_scale=args.init_scale,
        forward_init_scale=args.forward_init_scale,
        feedback_init_scale=args.feedback_init_scale,
        sgd_like_alpha=args.sgd_like_alpha,
        base_lr=args.base_lr,
        weight_decay=args.weight_decay,
        momentum=0.0,
        loss_type=args.loss_type,
        downstream_activation=args.downstream_activation,
        output_activation=args.output_activation,
        sal_update_variant=args.sal_update_variant,
        lr_w_ratio=args.lr_w_ratio,
        lr_v_ratio=args.lr_v_ratio,
        lr_bar_w_ratio=args.lr_bar_w_ratio,
        lr_bar_v_ratio=args.lr_bar_v_ratio,
        update_clip=args.update_clip,
        weight_clip=args.weight_clip,
        log_every=args.log_every,
        warmup_epochs=args.warmup_epochs,
        warmup_w_scale=args.warmup_w_scale,
        warmup_v_scale=args.warmup_v_scale,
        warmup_bar_w_scale=args.warmup_bar_w_scale,
        warmup_bar_v_scale=args.warmup_bar_v_scale,
    )

    rows = []
    run_group_dir = output_root / args.run_name
    run_group_dir.mkdir(parents=True, exist_ok=True)

    for ratio in ratios:
        per_seed = []
        downstream_width = max(1, int(round(args.hidden_width * ratio)))
        print(f"\n=== ratio={ratio:.3f} downstream_width={downstream_width} ===")

        for seed in seeds:
            run_name = f"{args.run_name}_ratio{ratio:g}_seed{seed}"
            cfg = replace(base_config, seed=seed, downstream_width=downstream_width, run_name=run_name)
            result = train_sal(cfg)
            per_seed.append(
                {
                    "seed": seed,
                    "best_test_acc": float(result["best_test_acc"]),
                    "final_test_acc": float(result["final_test_acc"]),
                    "run_name": run_name,
                }
            )

        best_vals = [x["best_test_acc"] for x in per_seed]
        final_vals = [x["final_test_acc"] for x in per_seed]

        rows.append(
            {
                "ratio": ratio,
                "downstream_width": downstream_width,
                "n_seeds": len(seeds),
                "best_test_acc_mean": mean(best_vals),
                "best_test_acc_std": pstdev(best_vals) if len(best_vals) > 1 else 0.0,
                "final_test_acc_mean": mean(final_vals),
                "final_test_acc_std": pstdev(final_vals) if len(final_vals) > 1 else 0.0,
                "per_seed": per_seed,
            }
        )

    rows_sorted = sorted(rows, key=lambda x: x["ratio"])
    write_json(run_group_dir / "summary.json", {"rows": rows_sorted})

    csv_path = run_group_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "ratio",
                "downstream_width",
                "n_seeds",
                "best_test_acc_mean",
                "best_test_acc_std",
                "final_test_acc_mean",
                "final_test_acc_std",
            ],
        )
        writer.writeheader()
        for row in rows_sorted:
            writer.writerow({k: row[k] for k in writer.fieldnames})

    print(f"\nWrote sweep summary: {run_group_dir / 'summary.json'}")
    print(f"Wrote sweep CSV: {csv_path}")


if __name__ == "__main__":
    main()
