#!/usr/bin/env python
from __future__ import annotations

import argparse
import os
from pathlib import Path

from sal.runner import RunConfig, train_sal, train_sgd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CIFAR-10 MLP with SAL or SGD.")
    parser.add_argument("--method", choices=["sal", "sgd"], required=True)

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--input-normalization", choices=["standard", "none"], default="standard")
    parser.add_argument("--train-subset", type=int, default=None)
    parser.add_argument("--test-subset", type=int, default=None)

    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--hidden-width", type=int, default=200)
    parser.add_argument("--downstream-width", type=int, default=200)
    parser.add_argument("--downstream-layout", choices=["aligned", "hidden"], default="aligned")
    parser.add_argument("--upstream-bias", action="store_true", default=False)
    parser.add_argument("--init-mode", choices=["random", "sgd_like"], default="random")
    parser.add_argument("--init-dist", choices=["gaussian", "orthogonal"], default="gaussian")
    parser.add_argument("--forward-init-dist", choices=["gaussian", "orthogonal"], default=None)
    parser.add_argument("--feedback-init-dist", choices=["gaussian", "orthogonal"], default=None)
    parser.add_argument("--init-scale", type=float, default=1.0)
    parser.add_argument("--forward-init-scale", type=float, default=None)
    parser.add_argument("--feedback-init-scale", type=float, default=None)
    parser.add_argument("--bar-w-init-scale", type=float, default=None)
    parser.add_argument("--bar-v-init-scale", type=float, default=None)
    parser.add_argument("--sgd-like-alpha", type=float, default=0.0)
    parser.add_argument("--sgd-like-alpha-v", type=float, default=None)
    parser.add_argument("--sgd-like-alpha-bar-w", type=float, default=None)
    parser.add_argument("--sgd-like-alpha-bar-v", type=float, default=None)
    parser.add_argument("--feedback-renorm", choices=["none", "fro_init"], default="none")

    parser.add_argument("--base-lr", type=float, default=0.005)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--momentum", type=float, default=0.0)

    parser.add_argument("--loss-type", choices=["ce", "mse"], default="ce")
    parser.add_argument("--downstream-activation", choices=["linear", "relu_jacobian"], default="linear")
    parser.add_argument("--output-activation", choices=["linear", "relu"], default="linear")
    parser.add_argument("--forward-modulation", choices=["off", "one_step"], default="off")
    parser.add_argument("--modulation-strength", type=float, default=1.0)
    parser.add_argument("--forward-modulation-steps", type=int, default=1)
    parser.add_argument("--sal-update-variant", choices=["equation", "pseudocode"], default="equation")

    parser.add_argument("--lr-w-ratio", type=float, default=1.0)
    parser.add_argument("--lr-v-ratio", type=float, default=0.5)
    parser.add_argument("--lr-bar-w-ratio", type=float, default=2.0)
    parser.add_argument("--lr-bar-v-ratio", type=float, default=1.0)
    parser.add_argument("--update-clip", type=float, default=None)
    parser.add_argument("--weight-clip", type=float, default=None)
    parser.add_argument("--stage1-epochs", type=int, default=0)
    parser.add_argument("--stage1-w-scale", type=float, default=1.0)
    parser.add_argument("--stage1-v-scale", type=float, default=1.0)
    parser.add_argument("--stage1-bar-w-scale", type=float, default=1.0)
    parser.add_argument("--stage1-bar-v-scale", type=float, default=1.0)
    parser.add_argument("--stage2-ramp-epochs", type=int, default=0)
    parser.add_argument("--stage2-w-start-scale", type=float, default=1.0)
    parser.add_argument("--stage2-v-start-scale", type=float, default=1.0)
    parser.add_argument("--stage2-bar-w-start-scale", type=float, default=1.0)
    parser.add_argument("--stage2-bar-v-start-scale", type=float, default=1.0)
    parser.add_argument("--stage3-epoch", type=int, default=0)
    parser.add_argument("--stage3-w-scale", type=float, default=1.0)
    parser.add_argument("--stage3-v-scale", type=float, default=1.0)
    parser.add_argument("--stage3-bar-w-scale", type=float, default=1.0)
    parser.add_argument("--stage3-bar-v-scale", type=float, default=1.0)
    parser.add_argument("--stage3-update-clip", type=float, default=None)
    parser.add_argument("--stage4-epoch", type=int, default=0)
    parser.add_argument("--stage4-w-scale", type=float, default=1.0)
    parser.add_argument("--stage4-v-scale", type=float, default=1.0)
    parser.add_argument("--stage4-bar-w-scale", type=float, default=1.0)
    parser.add_argument("--stage4-bar-v-scale", type=float, default=1.0)
    parser.add_argument("--stage4-update-clip", type=float, default=None)
    parser.add_argument("--stage4-sgd-like-alpha-bar-w", type=float, default=0.0)
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--warmup-w-scale", type=float, default=1.0)
    parser.add_argument("--warmup-v-scale", type=float, default=1.0)
    parser.add_argument("--warmup-bar-w-scale", type=float, default=1.0)
    parser.add_argument("--warmup-bar-v-scale", type=float, default=1.0)

    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--output-dir", type=str, default="")
    parser.add_argument("--data-root", type=str, default="")
    parser.add_argument("--log-every", type=int, default=50)

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    project_root = Path(__file__).resolve().parents[1]
    default_data_root = os.environ.get("DATA_ROOT", str(project_root / "data"))
    default_output_root = os.environ.get("OUTPUT_ROOT", str(project_root / "outputs"))

    config = RunConfig(
        seed=args.seed,
        device=args.device,
        data_root=args.data_root or default_data_root,
        output_dir=args.output_dir or default_output_root,
        run_name=args.run_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        input_normalization=args.input_normalization,
        train_subset=args.train_subset,
        test_subset=args.test_subset,
        depth=args.depth,
        hidden_width=args.hidden_width,
        downstream_width=args.downstream_width,
        downstream_layout=args.downstream_layout,
        upstream_bias=args.upstream_bias,
        init_mode=args.init_mode,
        init_dist=args.init_dist,
        forward_init_dist=args.forward_init_dist,
        feedback_init_dist=args.feedback_init_dist,
        init_scale=args.init_scale,
        forward_init_scale=args.forward_init_scale,
        feedback_init_scale=args.feedback_init_scale,
        bar_w_init_scale=args.bar_w_init_scale,
        bar_v_init_scale=args.bar_v_init_scale,
        sgd_like_alpha=args.sgd_like_alpha,
        sgd_like_alpha_v=args.sgd_like_alpha_v,
        sgd_like_alpha_bar_w=args.sgd_like_alpha_bar_w,
        sgd_like_alpha_bar_v=args.sgd_like_alpha_bar_v,
        feedback_renorm=args.feedback_renorm,
        base_lr=args.base_lr,
        weight_decay=args.weight_decay,
        momentum=args.momentum,
        loss_type=args.loss_type,
        downstream_activation=args.downstream_activation,
        output_activation=args.output_activation,
        forward_modulation=args.forward_modulation,
        modulation_strength=args.modulation_strength,
        forward_modulation_steps=args.forward_modulation_steps,
        sal_update_variant=args.sal_update_variant,
        lr_w_ratio=args.lr_w_ratio,
        lr_v_ratio=args.lr_v_ratio,
        lr_bar_w_ratio=args.lr_bar_w_ratio,
        lr_bar_v_ratio=args.lr_bar_v_ratio,
        update_clip=args.update_clip,
        weight_clip=args.weight_clip,
        stage1_epochs=args.stage1_epochs,
        stage1_w_scale=args.stage1_w_scale,
        stage1_v_scale=args.stage1_v_scale,
        stage1_bar_w_scale=args.stage1_bar_w_scale,
        stage1_bar_v_scale=args.stage1_bar_v_scale,
        stage2_ramp_epochs=args.stage2_ramp_epochs,
        stage2_w_start_scale=args.stage2_w_start_scale,
        stage2_v_start_scale=args.stage2_v_start_scale,
        stage2_bar_w_start_scale=args.stage2_bar_w_start_scale,
        stage2_bar_v_start_scale=args.stage2_bar_v_start_scale,
        stage3_epoch=args.stage3_epoch,
        stage3_w_scale=args.stage3_w_scale,
        stage3_v_scale=args.stage3_v_scale,
        stage3_bar_w_scale=args.stage3_bar_w_scale,
        stage3_bar_v_scale=args.stage3_bar_v_scale,
        stage3_update_clip=args.stage3_update_clip,
        stage4_epoch=args.stage4_epoch,
        stage4_w_scale=args.stage4_w_scale,
        stage4_v_scale=args.stage4_v_scale,
        stage4_bar_w_scale=args.stage4_bar_w_scale,
        stage4_bar_v_scale=args.stage4_bar_v_scale,
        stage4_update_clip=args.stage4_update_clip,
        stage4_sgd_like_alpha_bar_w=args.stage4_sgd_like_alpha_bar_w,
        log_every=args.log_every,
        warmup_epochs=args.warmup_epochs,
        warmup_w_scale=args.warmup_w_scale,
        warmup_v_scale=args.warmup_v_scale,
        warmup_bar_w_scale=args.warmup_bar_w_scale,
        warmup_bar_v_scale=args.warmup_bar_v_scale,
    )

    if args.method == "sal":
        result = train_sal(config)
    else:
        result = train_sgd(config)

    print(
        "Completed run:"
        f" method={result['method']}"
        f" run_name={result['run_name']}"
        f" best_test_acc={result['best_test_acc']:.4f}"
        f" final_test_acc={result['final_test_acc']:.4f}"
    )
    print(f"Metrics JSON: {Path(config.output_dir) / result['run_name'] / 'metrics.json'}")


if __name__ == "__main__":
    main()
