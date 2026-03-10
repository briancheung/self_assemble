from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import torch
from tqdm.auto import tqdm

from .data import build_cifar10_loaders
from .sal_mlp import LRRatios, SALMLP
from .sgd_mlp import SGDBaselineMLP
from .utils import choose_device, set_seed, write_json


@dataclass
class RunConfig:
    seed: int = 0
    device: str = "auto"
    data_root: str = "./data"
    output_dir: str = "./outputs"
    run_name: str = ""

    epochs: int = 50
    batch_size: int = 256
    num_workers: int = 4
    input_normalization: str = "standard"
    train_subset: Optional[int] = None
    test_subset: Optional[int] = None

    depth: int = 5
    hidden_width: int = 200
    downstream_width: int = 200
    downstream_layout: str = "aligned"
    upstream_bias: bool = False
    init_mode: str = "random"
    init_dist: str = "gaussian"
    forward_init_dist: Optional[str] = None
    feedback_init_dist: Optional[str] = None
    init_scale: float = 1.0
    forward_init_scale: Optional[float] = None
    feedback_init_scale: Optional[float] = None
    bar_w_init_scale: Optional[float] = None
    bar_v_init_scale: Optional[float] = None
    sgd_like_alpha: float = 0.0
    sgd_like_alpha_v: Optional[float] = None
    sgd_like_alpha_bar_w: Optional[float] = None
    sgd_like_alpha_bar_v: Optional[float] = None
    feedback_renorm: str = "none"

    base_lr: float = 0.005
    weight_decay: float = 5e-4
    momentum: float = 0.0

    loss_type: str = "ce"
    downstream_activation: str = "linear"
    output_activation: str = "linear"
    forward_modulation: str = "off"
    modulation_strength: float = 1.0
    forward_modulation_steps: int = 1

    lr_w_ratio: float = 1.0
    lr_v_ratio: float = 0.5
    lr_bar_w_ratio: float = 2.0
    lr_bar_v_ratio: float = 1.0
    update_clip: Optional[float] = None
    weight_clip: Optional[float] = None
    sal_update_variant: str = "equation"
    stage1_epochs: int = 0
    stage1_w_scale: float = 1.0
    stage1_v_scale: float = 1.0
    stage1_bar_w_scale: float = 1.0
    stage1_bar_v_scale: float = 1.0
    stage2_ramp_epochs: int = 0
    stage2_w_start_scale: float = 1.0
    stage2_v_start_scale: float = 1.0
    stage2_bar_w_start_scale: float = 1.0
    stage2_bar_v_start_scale: float = 1.0
    stage3_epoch: int = 0
    stage3_w_scale: float = 1.0
    stage3_v_scale: float = 1.0
    stage3_bar_w_scale: float = 1.0
    stage3_bar_v_scale: float = 1.0
    stage3_update_clip: Optional[float] = None
    stage4_epoch: int = 0
    stage4_w_scale: float = 1.0
    stage4_v_scale: float = 1.0
    stage4_bar_w_scale: float = 1.0
    stage4_bar_v_scale: float = 1.0
    stage4_update_clip: Optional[float] = None
    stage4_sgd_like_alpha_bar_w: float = 0.0
    warmup_epochs: int = 0
    warmup_w_scale: float = 1.0
    warmup_v_scale: float = 1.0
    warmup_bar_w_scale: float = 1.0
    warmup_bar_v_scale: float = 1.0

    log_every: int = 50


def _warmup_multiplier(epoch: int, warmup_epochs: int, start_scale: float) -> float:
    if warmup_epochs <= 0:
        return 1.0
    if warmup_epochs == 1:
        return start_scale
    progress = min(max((epoch - 1) / float(warmup_epochs - 1), 0.0), 1.0)
    return (1.0 - progress) * start_scale + progress


def _scheduled_lr_ratios(config: RunConfig, epoch: int) -> tuple[LRRatios, Dict[str, float], str]:
    if config.stage1_epochs > 0 and epoch <= config.stage1_epochs:
        scales = {
            "w": config.stage1_w_scale,
            "v": config.stage1_v_scale,
            "bar_w": config.stage1_bar_w_scale,
            "bar_v": config.stage1_bar_v_scale,
        }
        schedule_mode = "stage1"
    elif config.stage2_ramp_epochs > 0 and epoch <= config.stage1_epochs + config.stage2_ramp_epochs:
        ramp_epoch = epoch - config.stage1_epochs
        scales = {
            "w": _warmup_multiplier(ramp_epoch, config.stage2_ramp_epochs, config.stage2_w_start_scale),
            "v": _warmup_multiplier(ramp_epoch, config.stage2_ramp_epochs, config.stage2_v_start_scale),
            "bar_w": _warmup_multiplier(ramp_epoch, config.stage2_ramp_epochs, config.stage2_bar_w_start_scale),
            "bar_v": _warmup_multiplier(ramp_epoch, config.stage2_ramp_epochs, config.stage2_bar_v_start_scale),
        }
        schedule_mode = "stage2_ramp"
    elif config.stage4_epoch > 0 and epoch >= config.stage4_epoch:
        scales = {
            "w": config.stage4_w_scale,
            "v": config.stage4_v_scale,
            "bar_w": config.stage4_bar_w_scale,
            "bar_v": config.stage4_bar_v_scale,
        }
        schedule_mode = "stage4"
    elif config.stage3_epoch > 0 and epoch >= config.stage3_epoch:
        scales = {
            "w": config.stage3_w_scale,
            "v": config.stage3_v_scale,
            "bar_w": config.stage3_bar_w_scale,
            "bar_v": config.stage3_bar_v_scale,
        }
        schedule_mode = "stage3"
    else:
        scales = {
            "w": _warmup_multiplier(epoch, config.warmup_epochs, config.warmup_w_scale),
            "v": _warmup_multiplier(epoch, config.warmup_epochs, config.warmup_v_scale),
            "bar_w": _warmup_multiplier(epoch, config.warmup_epochs, config.warmup_bar_w_scale),
            "bar_v": _warmup_multiplier(epoch, config.warmup_epochs, config.warmup_bar_v_scale),
        }
        schedule_mode = "warmup" if config.warmup_epochs > 0 and epoch <= config.warmup_epochs else "base"
    return (
        LRRatios(
            w=config.lr_w_ratio * scales["w"],
            v=config.lr_v_ratio * scales["v"],
            bar_w=config.lr_bar_w_ratio * scales["bar_w"],
            bar_v=config.lr_bar_v_ratio * scales["bar_v"],
        ),
        scales,
        schedule_mode,
    )


def _scheduled_update_clip(config: RunConfig, epoch: int) -> Optional[float]:
    if config.stage4_epoch > 0 and epoch >= config.stage4_epoch and config.stage4_update_clip is not None:
        return config.stage4_update_clip
    if config.stage3_epoch > 0 and epoch >= config.stage3_epoch and config.stage3_update_clip is not None:
        return config.stage3_update_clip
    return config.update_clip


def _scheduled_coupling_alphas(config: RunConfig, epoch: int) -> Dict[str, float]:
    if config.stage4_epoch > 0 and epoch >= config.stage4_epoch:
        return {
            "v": 0.0,
            "bar_w": config.stage4_sgd_like_alpha_bar_w,
            "bar_v": 0.0,
        }
    return {"v": 0.0, "bar_w": 0.0, "bar_v": 0.0}


def _mean_sample_norms(values: List[torch.Tensor]) -> List[float]:
    return [float(t.norm(dim=1).mean().item()) for t in values]


def _resolve_run_name(config: RunConfig, method: str) -> str:
    if config.run_name:
        return config.run_name
    return f"{method}_cifar10_seed{config.seed}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def _build_result_payload(
    method: str,
    config: RunConfig,
    run_name: str,
    device: torch.device,
    history: List[Dict[str, object]],
    best_test_acc: float,
    status: str,
    *,
    init_metrics: Optional[Dict[str, object]] = None,
    diverged_epoch: Optional[int] = None,
) -> Dict[str, object]:
    result = {
        "method": method,
        "status": status,
        "config": config,
        "run_name": run_name,
        "device": str(device),
        "epoch": int(history[-1]["epoch"]) if history else 0,
        "epochs": config.epochs,
        "best_test_acc": max(best_test_acc, 0.0),
        "final_test_acc": history[-1]["test_acc"] if history else 0.0,
        "history": history,
    }
    if init_metrics is not None:
        result["init_metrics"] = init_metrics
    if diverged_epoch is not None:
        result["diverged_epoch"] = diverged_epoch
    return result


@torch.no_grad()
def _eval_sal(model: SALMLP, loader: torch.utils.data.DataLoader, device: torch.device, loss_type: str) -> Dict[str, float]:
    total_loss = 0.0
    total = 0
    correct = 0

    for x, y in loader:
        x = x.to(device=device, dtype=torch.float32, non_blocking=True)
        y = y.to(device=device, dtype=torch.long, non_blocking=True)

        logits = model.predict(x)
        _, loss = model.build_top_error(logits, y, loss_type)

        total_loss += float(loss.item()) * y.numel()
        correct += int((logits.argmax(dim=-1) == y).sum().item())
        total += y.numel()

    return {
        "loss": total_loss / max(total, 1),
        "acc": correct / max(total, 1),
    }


def _train_epoch_sal(
    model: SALMLP,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    config: RunConfig,
    ratios: LRRatios,
    update_clip: Optional[float],
) -> Dict[str, object]:
    if config.forward_modulation not in {"off", "one_step"}:
        raise ValueError("forward_modulation must be one of: off, one_step")
    if config.forward_modulation_steps < 1:
        raise ValueError("forward_modulation_steps must be >= 1")

    total_loss = 0.0
    total = 0
    correct = 0

    delta_acc = {
        "mean_abs_delta_w": 0.0,
        "mean_abs_delta_v": 0.0,
        "mean_abs_delta_bar_w": 0.0,
        "mean_abs_delta_bar_v": 0.0,
        "mean_abs_step_w": 0.0,
        "mean_abs_step_v": 0.0,
        "mean_abs_step_bar_w": 0.0,
        "mean_abs_step_bar_v": 0.0,
    }
    mean_h_norms: Optional[List[float]] = None
    mean_barh_norms: Optional[List[float]] = None
    n_steps = 0

    progress = tqdm(loader, leave=False, desc="train/sal")
    diverged = False
    for step, (x, y) in enumerate(progress, start=1):
        x = x.to(device=device, dtype=torch.float32, non_blocking=True)
        y = y.to(device=device, dtype=torch.long, non_blocking=True)

        h, preacts = model.forward_upstream_with_preact(x)
        logits = h[-1]
        top_error, loss = model.build_top_error(logits, y, config.loss_type)
        barh = model.run_downstream(h, top_error)

        if config.forward_modulation == "one_step":
            for _ in range(config.forward_modulation_steps):
                h, preacts = model.forward_upstream_with_preact(
                    x,
                    feedback=barh,
                    modulation_strength=config.modulation_strength,
                )
                logits = h[-1]
                top_error, loss = model.build_top_error(logits, y, config.loss_type)
                barh = model.run_downstream(h, top_error)

        if not torch.isfinite(loss):
            diverged = True
            break

        batch_h_norms = _mean_sample_norms(h)
        batch_barh_norms = _mean_sample_norms(barh)
        if mean_h_norms is None:
            mean_h_norms = [0.0] * len(batch_h_norms)
            mean_barh_norms = [0.0] * len(batch_barh_norms)
        for idx, value in enumerate(batch_h_norms):
            mean_h_norms[idx] += value
        for idx, value in enumerate(batch_barh_norms):
            mean_barh_norms[idx] += value

        step_delta = model.sal_step(
            h,
            preacts,
            barh,
            config.base_lr,
            ratios,
            config.weight_decay,
            update_clip=update_clip,
            weight_clip=config.weight_clip,
            update_variant=config.sal_update_variant,
        )

        total_loss += float(loss.item()) * y.numel()
        correct += int((logits.argmax(dim=-1) == y).sum().item())
        total += y.numel()
        n_steps += 1

        for k in delta_acc:
            delta_acc[k] += step_delta[k]

        if step % config.log_every == 0:
            progress.set_postfix(loss=f"{total_loss / total:.4f}", acc=f"{correct / total:.4f}")

    if diverged:
        return {
            "loss": float("nan"),
            "acc": correct / max(total, 1),
            **{k: float("nan") for k in delta_acc},
            "mean_h_norms": [],
            "mean_barh_norms": [],
            "diverged": 1.0,
        }

    if n_steps == 0:
        mean_h_norms = []
        mean_barh_norms = []
    else:
        assert mean_h_norms is not None
        assert mean_barh_norms is not None

    n_steps = max(n_steps, 1)
    for k in delta_acc:
        delta_acc[k] /= n_steps

    return {
        "loss": total_loss / max(total, 1),
        "acc": correct / max(total, 1),
        "diverged": 0.0,
        "mean_h_norms": [value / n_steps for value in mean_h_norms],
        "mean_barh_norms": [value / n_steps for value in mean_barh_norms],
        **delta_acc,
    }


def train_sal(config: RunConfig) -> Dict[str, object]:
    set_seed(config.seed)
    device = choose_device(config.device)
    run_name = _resolve_run_name(config, "sal")
    out_dir = Path(config.output_dir) / run_name

    data = build_cifar10_loaders(
        data_root=config.data_root,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        input_normalization=config.input_normalization,
        train_subset=config.train_subset,
        test_subset=config.test_subset,
        seed=config.seed,
    )

    model = SALMLP(
        input_dim=data.input_dim,
        num_classes=data.num_classes,
        depth=config.depth,
        upstream_hidden=config.hidden_width,
        downstream_hidden=config.downstream_width,
        downstream_activation=config.downstream_activation,
        output_activation=config.output_activation,
        downstream_layout=config.downstream_layout,
        upstream_bias=config.upstream_bias,
        init_mode=config.init_mode,
        init_dist=config.init_dist,
        init_scale=config.init_scale,
        forward_init_dist=config.forward_init_dist,
        feedback_init_dist=config.feedback_init_dist,
        forward_init_scale=config.forward_init_scale,
        feedback_init_scale=config.feedback_init_scale,
        bar_w_init_scale=config.bar_w_init_scale,
        bar_v_init_scale=config.bar_v_init_scale,
        sgd_like_alpha=config.sgd_like_alpha,
        sgd_like_alpha_v=config.sgd_like_alpha_v,
        sgd_like_alpha_bar_w=config.sgd_like_alpha_bar_w,
        sgd_like_alpha_bar_v=config.sgd_like_alpha_bar_v,
        feedback_renorm=config.feedback_renorm,
        device=device,
    )

    history: List[Dict[str, object]] = []
    best_test_acc = -1.0
    diverged_epoch: Optional[int] = None
    init_metrics = {
        "alignment": model.alignment_metrics(),
        "parameter_norms": model.parameter_norm_metrics(),
    }
    write_json(
        out_dir / "metrics.json",
        _build_result_payload(
            "sal",
            config,
            run_name,
            device,
            history,
            best_test_acc,
            "running",
            init_metrics=init_metrics,
        ),
    )
    for epoch in range(1, config.epochs + 1):
        ratios, warmup_scales, schedule_mode = _scheduled_lr_ratios(config, epoch)
        effective_update_clip = _scheduled_update_clip(config, epoch)
        coupling_alphas = _scheduled_coupling_alphas(config, epoch)
        if any(alpha > 0.0 for alpha in coupling_alphas.values()):
            # Keep the late-only blend directional so it changes alignment, not transport magnitude.
            model.blend_sgd_like_couplings(
                alpha_v=coupling_alphas["v"],
                alpha_bar_w=coupling_alphas["bar_w"],
                alpha_bar_v=coupling_alphas["bar_v"],
                renorm_feedback=True,
            )
        train_metrics = _train_epoch_sal(
            model,
            data.train_loader,
            device,
            config,
            ratios,
            effective_update_clip,
        )
        if train_metrics["diverged"] > 0:
            diverged_epoch = epoch
            print(f"[SAL][epoch {epoch:03d}] diverged (non-finite loss). stopping early.")
            break
        test_metrics = _eval_sal(model, data.test_loader, device, config.loss_type)
        alignment_metrics = model.alignment_metrics()
        row = {
            "epoch": float(epoch),
            "train_loss": train_metrics["loss"],
            "train_acc": train_metrics["acc"],
            "test_loss": test_metrics["loss"],
            "test_acc": test_metrics["acc"],
            "mean_abs_delta_w": train_metrics["mean_abs_delta_w"],
            "mean_abs_delta_v": train_metrics["mean_abs_delta_v"],
            "mean_abs_delta_bar_w": train_metrics["mean_abs_delta_bar_w"],
            "mean_abs_delta_bar_v": train_metrics["mean_abs_delta_bar_v"],
            "mean_abs_step_w": train_metrics["mean_abs_step_w"],
            "mean_abs_step_v": train_metrics["mean_abs_step_v"],
            "mean_abs_step_bar_w": train_metrics["mean_abs_step_bar_w"],
            "mean_abs_step_bar_v": train_metrics["mean_abs_step_bar_v"],
            "mean_h_norms": train_metrics["mean_h_norms"],
            "mean_barh_norms": train_metrics["mean_barh_norms"],
            "effective_lr_ratios": {
                "w": ratios.w,
                "v": ratios.v,
                "bar_w": ratios.bar_w,
                "bar_v": ratios.bar_v,
            },
            "effective_update_clip": effective_update_clip,
            "effective_coupling_alphas": coupling_alphas,
            "schedule_mode": schedule_mode,
            "warmup_scales": warmup_scales,
            "alignment": alignment_metrics,
        }
        history.append(row)
        best_test_acc = max(best_test_acc, test_metrics["acc"])
        write_json(
            out_dir / "metrics.json",
            _build_result_payload(
                "sal",
                config,
                run_name,
                device,
                history,
                best_test_acc,
                "running",
                init_metrics=init_metrics,
            ),
        )
        print(
            f"[SAL][epoch {epoch:03d}] "
            f"train_acc={train_metrics['acc']:.4f} test_acc={test_metrics['acc']:.4f} "
            f"train_loss={train_metrics['loss']:.4f} test_loss={test_metrics['loss']:.4f}"
        )

    result = _build_result_payload(
        "sal",
        config,
        run_name,
        device,
        history,
        best_test_acc,
        "diverged" if diverged_epoch is not None else "completed",
        init_metrics=init_metrics,
        diverged_epoch=diverged_epoch,
    )
    write_json(out_dir / "metrics.json", result)
    return result


def _eval_sgd(model: SGDBaselineMLP, loader: torch.utils.data.DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device=device, dtype=torch.float32, non_blocking=True)
            y = y.to(device=device, dtype=torch.long, non_blocking=True)
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits, y)
            total_loss += float(loss.item()) * y.numel()
            correct += int((logits.argmax(dim=-1) == y).sum().item())
            total += y.numel()
    return {
        "loss": total_loss / max(total, 1),
        "acc": correct / max(total, 1),
    }


def _train_epoch_sgd(
    model: SGDBaselineMLP,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    log_every: int,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total = 0
    correct = 0

    progress = tqdm(loader, leave=False, desc="train/sgd")
    for step, (x, y) in enumerate(progress, start=1):
        x = x.to(device=device, dtype=torch.float32, non_blocking=True)
        y = y.to(device=device, dtype=torch.long, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item()) * y.numel()
        correct += int((logits.argmax(dim=-1) == y).sum().item())
        total += y.numel()

        if step % log_every == 0:
            progress.set_postfix(loss=f"{total_loss / total:.4f}", acc=f"{correct / total:.4f}")

    return {
        "loss": total_loss / max(total, 1),
        "acc": correct / max(total, 1),
    }


def train_sgd(config: RunConfig) -> Dict[str, object]:
    set_seed(config.seed)
    device = choose_device(config.device)
    run_name = _resolve_run_name(config, "sgd")
    out_dir = Path(config.output_dir) / run_name

    data = build_cifar10_loaders(
        data_root=config.data_root,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        input_normalization=config.input_normalization,
        train_subset=config.train_subset,
        test_subset=config.test_subset,
        seed=config.seed,
    )

    model = SGDBaselineMLP(
        input_dim=data.input_dim,
        num_classes=data.num_classes,
        depth=config.depth,
        hidden_width=config.hidden_width,
    ).to(device)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.base_lr,
        momentum=config.momentum,
        weight_decay=config.weight_decay,
    )

    history: List[Dict[str, float]] = []
    best_test_acc = -1.0
    write_json(
        out_dir / "metrics.json",
        _build_result_payload("sgd", config, run_name, device, history, best_test_acc, "running"),
    )
    for epoch in range(1, config.epochs + 1):
        train_metrics = _train_epoch_sgd(model, data.train_loader, optimizer, device, config.log_every)
        test_metrics = _eval_sgd(model, data.test_loader, device)

        row = {
            "epoch": float(epoch),
            "train_loss": train_metrics["loss"],
            "train_acc": train_metrics["acc"],
            "test_loss": test_metrics["loss"],
            "test_acc": test_metrics["acc"],
        }
        history.append(row)
        best_test_acc = max(best_test_acc, test_metrics["acc"])
        write_json(
            out_dir / "metrics.json",
            _build_result_payload("sgd", config, run_name, device, history, best_test_acc, "running"),
        )

        print(
            f"[SGD][epoch {epoch:03d}] "
            f"train_acc={train_metrics['acc']:.4f} test_acc={test_metrics['acc']:.4f} "
            f"train_loss={train_metrics['loss']:.4f} test_loss={test_metrics['loss']:.4f}"
        )

    result = _build_result_payload("sgd", config, run_name, device, history, best_test_acc, "completed")
    write_json(out_dir / "metrics.json", result)
    return result
