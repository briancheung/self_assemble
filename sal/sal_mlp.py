from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F


@dataclass
class LRRatios:
    w: float = 1.0
    v: float = 0.5
    bar_w: float = 2.0
    bar_v: float = 1.0


class SALMLP:
    """Manual SAL updates for a 5-layer style MLP (general depth >= 3)."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        depth: int,
        upstream_hidden: int,
        downstream_hidden: int,
        downstream_activation: str,
        output_activation: str,
        downstream_layout: str,
        upstream_bias: bool,
        init_mode: str,
        init_dist: str,
        init_scale: float,
        forward_init_dist: str | None,
        feedback_init_dist: str | None,
        forward_init_scale: float | None,
        feedback_init_scale: float | None,
        bar_w_init_scale: float | None,
        bar_v_init_scale: float | None,
        sgd_like_alpha: float,
        sgd_like_alpha_v: float | None,
        sgd_like_alpha_bar_w: float | None,
        sgd_like_alpha_bar_v: float | None,
        feedback_renorm: str,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if depth < 3:
            raise ValueError("depth must be >= 3 (input, at least one hidden, output)")
        if downstream_activation not in {"linear", "relu_jacobian"}:
            raise ValueError("downstream_activation must be one of: linear, relu_jacobian")
        if output_activation not in {"linear", "relu"}:
            raise ValueError("output_activation must be one of: linear, relu")
        if downstream_layout not in {"aligned", "hidden"}:
            raise ValueError("downstream_layout must be one of: aligned, hidden")
        if init_mode not in {"random", "sgd_like"}:
            raise ValueError("init_mode must be one of: random, sgd_like")
        if init_dist not in {"gaussian", "orthogonal"}:
            raise ValueError("init_dist must be one of: gaussian, orthogonal")
        if forward_init_dist is not None and forward_init_dist not in {"gaussian", "orthogonal"}:
            raise ValueError("forward_init_dist must be one of: gaussian, orthogonal")
        if feedback_init_dist is not None and feedback_init_dist not in {"gaussian", "orthogonal"}:
            raise ValueError("feedback_init_dist must be one of: gaussian, orthogonal")
        if not 0.0 <= sgd_like_alpha <= 1.0:
            raise ValueError("sgd_like_alpha must be in [0, 1]")
        for name, value in (
            ("sgd_like_alpha_v", sgd_like_alpha_v),
            ("sgd_like_alpha_bar_w", sgd_like_alpha_bar_w),
            ("sgd_like_alpha_bar_v", sgd_like_alpha_bar_v),
        ):
            if value is not None and not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if feedback_renorm not in {"none", "fro_init"}:
            raise ValueError("feedback_renorm must be one of: none, fro_init")

        self.device = device
        self.dtype = dtype
        self.downstream_activation = downstream_activation
        self.output_activation = output_activation
        self.downstream_layout = downstream_layout
        self.upstream_bias = upstream_bias
        self.init_mode = init_mode
        self.init_dist = init_dist
        self.forward_init_dist = forward_init_dist or init_dist
        self.feedback_init_dist = feedback_init_dist or init_dist
        self.forward_init_scale = init_scale if forward_init_scale is None else forward_init_scale
        self.feedback_init_scale = init_scale if feedback_init_scale is None else feedback_init_scale
        self.bar_w_init_scale = self.feedback_init_scale if bar_w_init_scale is None else bar_w_init_scale
        self.bar_v_init_scale = self.feedback_init_scale if bar_v_init_scale is None else bar_v_init_scale
        self.sgd_like_alpha = sgd_like_alpha
        if self.init_mode == "sgd_like":
            default_component_alpha = 1.0
        else:
            default_component_alpha = self.sgd_like_alpha
        self.sgd_like_alpha_v = default_component_alpha if sgd_like_alpha_v is None else sgd_like_alpha_v
        self.sgd_like_alpha_bar_w = (
            default_component_alpha if sgd_like_alpha_bar_w is None else sgd_like_alpha_bar_w
        )
        self.sgd_like_alpha_bar_v = (
            default_component_alpha if sgd_like_alpha_bar_v is None else sgd_like_alpha_bar_v
        )
        self.feedback_renorm = feedback_renorm

        self.upstream_dims = [input_dim] + [upstream_hidden] * (depth - 2) + [num_classes]
        if downstream_layout == "aligned":
            # Mirror upstream endpoints in downstream path.
            self.downstream_dims = [input_dim] + [downstream_hidden] * (depth - 2) + [num_classes]
        else:
            # Keep downstream hidden-width at every non-output level.
            self.downstream_dims = [downstream_hidden] * (depth - 1) + [num_classes]

        self.W: List[torch.Tensor] = []
        self.bW: List[torch.Tensor] = []
        self.V: List[torch.Tensor] = []
        self.barW: List[torch.Tensor] = []
        self.barV: List[torch.Tensor] = []

        for l in range(depth - 1):
            d_l = self.upstream_dims[l]
            d_next = self.upstream_dims[l + 1]
            b_l = self.downstream_dims[l]
            b_next = self.downstream_dims[l + 1]

            self.W.append(self._init_matrix(d_next, d_l, self.forward_init_scale, self.forward_init_dist))
            self.bW.append(torch.zeros((d_next,), device=self.device, dtype=self.dtype))
            self.V.append(self._init_matrix(b_l, d_l, self.feedback_init_scale, self.feedback_init_dist))
            self.barW.append(self._init_matrix(b_l, b_next, self.bar_w_init_scale, self.feedback_init_dist))
            self.barV.append(self._init_matrix(d_next, b_next, self.bar_v_init_scale, self.feedback_init_dist))

        if (
            self.sgd_like_alpha_v > 0.0
            or self.sgd_like_alpha_bar_w > 0.0
            or self.sgd_like_alpha_bar_v > 0.0
        ):
            self.blend_sgd_like_couplings(
                alpha_v=self.sgd_like_alpha_v,
                alpha_bar_w=self.sgd_like_alpha_bar_w,
                alpha_bar_v=self.sgd_like_alpha_bar_v,
            )

        self._v_fro_targets = [float(v.norm().item()) for v in self.V]
        self._bar_w_fro_targets = [float(w.norm().item()) for w in self.barW]
        self._bar_v_fro_targets = [float(v.norm().item()) for v in self.barV]

    def _init_matrix(self, out_dim: int, in_dim: int, init_scale: float, init_dist: str) -> torch.Tensor:
        if init_dist == "orthogonal":
            mat = torch.empty((out_dim, in_dim), device=self.device, dtype=self.dtype)
            torch.nn.init.orthogonal_(mat)
            return mat * init_scale
        std = init_scale / (in_dim**0.5)
        return torch.randn((out_dim, in_dim), device=self.device, dtype=self.dtype) * std

    def _rect_identity_like(self, mat: torch.Tensor) -> torch.Tensor:
        target = torch.zeros_like(mat)
        n = min(mat.shape[0], mat.shape[1])
        idx = torch.arange(n, device=mat.device)
        target[idx, idx] = 1.0
        return target

    def _barw_transpose_target(self, layer_idx: int) -> torch.Tensor:
        target = torch.zeros_like(self.barW[layer_idx])
        wt = self.W[layer_idx].T
        r = min(target.shape[0], wt.shape[0])
        c = min(target.shape[1], wt.shape[1])
        target[:r, :c] = wt[:r, :c]
        return target

    def _blend_sgd_like_couplings(self, alpha_v: float, alpha_bar_w: float, alpha_bar_v: float) -> None:
        # Approximate SGD/KP-like wiring: inter-stream couplings near identity,
        # and downstream recurrence initialized from upstream transpose where sizes overlap.
        for l in range(len(self.W)):
            self.V[l].mul_(1.0 - alpha_v).add_(alpha_v * self._rect_identity_like(self.V[l]))
            self.barV[l].mul_(1.0 - alpha_bar_v).add_(alpha_bar_v * self._rect_identity_like(self.barV[l]))
            self.barW[l].mul_(1.0 - alpha_bar_w).add_(alpha_bar_w * self._barw_transpose_target(layer_idx=l))

    @torch.no_grad()
    def blend_sgd_like_couplings(
        self,
        alpha_v: float,
        alpha_bar_w: float,
        alpha_bar_v: float,
        *,
        renorm_feedback: bool = False,
    ) -> None:
        self._blend_sgd_like_couplings(
            alpha_v=alpha_v,
            alpha_bar_w=alpha_bar_w,
            alpha_bar_v=alpha_bar_v,
        )
        if not renorm_feedback:
            return
        for idx in range(len(self.W)):
            if alpha_v > 0.0:
                self._renorm_to_fro(self.V[idx], self._v_fro_targets[idx])
            if alpha_bar_w > 0.0:
                self._renorm_to_fro(self.barW[idx], self._bar_w_fro_targets[idx])
            if alpha_bar_v > 0.0:
                self._renorm_to_fro(self.barV[idx], self._bar_v_fro_targets[idx])

    def _flattened_cosine(self, a: torch.Tensor, b: torch.Tensor) -> float:
        return float(F.cosine_similarity(a.reshape(-1), b.reshape(-1), dim=0).item())

    def _renorm_to_fro(self, mat: torch.Tensor, target: float) -> None:
        current = float(mat.norm().item())
        if current <= 0.0 or target <= 0.0:
            return
        mat.mul_(target / current)

    @torch.no_grad()
    def alignment_metrics(self) -> Dict[str, float | List[float]]:
        v_identity_cosines = [self._flattened_cosine(v, self._rect_identity_like(v)) for v in self.V]
        bar_v_identity_cosines = [self._flattened_cosine(v, self._rect_identity_like(v)) for v in self.barV]
        bar_w_transpose_cosines = [
            self._flattened_cosine(self.barW[l], self._barw_transpose_target(layer_idx=l))
            for l in range(len(self.barW))
        ]

        return {
            "mean_v_identity_cosine": float(sum(v_identity_cosines) / len(v_identity_cosines)),
            "mean_bar_v_identity_cosine": float(sum(bar_v_identity_cosines) / len(bar_v_identity_cosines)),
            "mean_bar_w_transpose_cosine": float(sum(bar_w_transpose_cosines) / len(bar_w_transpose_cosines)),
            "v_identity_cosines": v_identity_cosines,
            "bar_v_identity_cosines": bar_v_identity_cosines,
            "bar_w_transpose_cosines": bar_w_transpose_cosines,
        }

    @torch.no_grad()
    def parameter_norm_metrics(self) -> Dict[str, float | List[float]]:
        w_fro = [float(w.norm().item()) for w in self.W]
        v_fro = [float(v.norm().item()) for v in self.V]
        bar_w_fro = [float(w.norm().item()) for w in self.barW]
        bar_v_fro = [float(v.norm().item()) for v in self.barV]
        return {
            "mean_w_fro": float(sum(w_fro) / len(w_fro)),
            "mean_v_fro": float(sum(v_fro) / len(v_fro)),
            "mean_bar_w_fro": float(sum(bar_w_fro) / len(bar_w_fro)),
            "mean_bar_v_fro": float(sum(bar_v_fro) / len(bar_v_fro)),
            "w_fro": w_fro,
            "v_fro": v_fro,
            "bar_w_fro": bar_w_fro,
            "bar_v_fro": bar_v_fro,
        }

    def forward_upstream(self, x: torch.Tensor) -> List[torch.Tensor]:
        h, _ = self.forward_upstream_with_preact(x)
        return h

    def forward_upstream_with_preact(
        self,
        x: torch.Tensor,
        feedback: List[torch.Tensor] | None = None,
        modulation_strength: float = 1.0,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        h = [x]
        preacts: List[torch.Tensor] = []
        for layer_idx, w in enumerate(self.W):
            pre = h[-1] @ w.T
            if self.upstream_bias:
                pre = pre + self.bW[layer_idx]
            if feedback is not None:
                pre = pre + modulation_strength * (feedback[layer_idx + 1] @ self.barV[layer_idx].T)
            preacts.append(pre)
            is_last = layer_idx == len(self.W) - 1
            if is_last and self.output_activation == "linear":
                h.append(pre)
            else:
                h.append(F.relu(pre))
        return h, preacts

    def build_top_error(self, logits: torch.Tensor, y: torch.Tensor, loss_type: str) -> Tuple[torch.Tensor, torch.Tensor]:
        targets = F.one_hot(y, num_classes=logits.shape[-1]).to(dtype=logits.dtype)
        if loss_type == "ce":
            loss = F.cross_entropy(logits, y)
            top_error = targets - torch.softmax(logits, dim=-1)
        elif loss_type == "mse":
            diff = targets - logits
            loss = (diff * diff).mean()
            top_error = diff
        else:
            raise ValueError("loss_type must be one of: ce, mse")
        return top_error, loss

    def run_downstream(self, h: List[torch.Tensor], top_error: torch.Tensor) -> List[torch.Tensor]:
        barh: List[torch.Tensor] = [None] * len(h)  # type: ignore[list-item]
        barh[-1] = top_error
        for l in reversed(range(len(self.W))):
            pre = barh[l + 1] @ self.barW[l].T
            if self.downstream_activation == "linear":
                barh[l] = pre
            else:
                gate = ((h[l] @ self.V[l].T) > 0).to(dtype=pre.dtype)
                barh[l] = pre * gate
        return barh

    @torch.no_grad()
    def sal_step(
        self,
        h: List[torch.Tensor],
        preacts: List[torch.Tensor],
        barh: List[torch.Tensor],
        base_lr: float,
        ratios: LRRatios,
        weight_decay: float,
        update_clip: float | None = None,
        weight_clip: float | None = None,
        update_variant: str = "equation",
    ) -> Dict[str, float]:
        if update_variant not in {"equation", "pseudocode"}:
            raise ValueError("update_variant must be one of: equation, pseudocode")
        batch_size = float(h[0].shape[0])
        delta_w: List[torch.Tensor] = []
        delta_v: List[torch.Tensor] = []
        delta_bar_w: List[torch.Tensor] = []
        delta_bar_v: List[torch.Tensor] = []
        delta_bw: List[torch.Tensor] = []

        for l in range(len(self.W)):
            h_l = h[l]
            h_next = h[l + 1]
            bar_l = barh[l]
            bar_next = barh[l + 1]

            projected_up = bar_next @ self.barV[l].T
            dw = (projected_up.T @ h_l) / batch_size
            dv = (bar_l.T @ h_l) / batch_size
            projected_down = h_l @ self.V[l].T
            dbarw = (projected_down.T @ bar_next) / batch_size
            if update_variant == "equation":
                dbarv = (h_next.T @ bar_next) / batch_size
            else:
                # Pseudocode variant: use pre-activation of the next upstream layer.
                dbarv = (preacts[l].T @ bar_next) / batch_size
            dbw = projected_up.mean(dim=0)

            if weight_decay > 0.0:
                dw = dw - weight_decay * self.W[l]
                dv = dv - weight_decay * self.V[l]
                dbarw = dbarw - weight_decay * self.barW[l]
                dbarv = dbarv - weight_decay * self.barV[l]
                if self.upstream_bias:
                    dbw = dbw - weight_decay * self.bW[l]

            if update_clip is not None:
                dw = torch.clamp(dw, -update_clip, update_clip)
                dv = torch.clamp(dv, -update_clip, update_clip)
                dbarw = torch.clamp(dbarw, -update_clip, update_clip)
                dbarv = torch.clamp(dbarv, -update_clip, update_clip)
                dbw = torch.clamp(dbw, -update_clip, update_clip)

            delta_w.append(dw)
            delta_v.append(dv)
            delta_bar_w.append(dbarw)
            delta_bar_v.append(dbarv)
            delta_bw.append(dbw)

        eta_w = base_lr * ratios.w
        eta_v = base_lr * ratios.v
        eta_bar_w = base_lr * ratios.bar_w
        eta_bar_v = base_lr * ratios.bar_v

        for l in range(len(self.W)):
            self.W[l].add_(eta_w * delta_w[l])
            if self.upstream_bias:
                self.bW[l].add_(eta_w * delta_bw[l])
            self.V[l].add_(eta_v * delta_v[l])
            self.barW[l].add_(eta_bar_w * delta_bar_w[l])
            self.barV[l].add_(eta_bar_v * delta_bar_v[l])
            if weight_clip is not None:
                self.W[l].clamp_(-weight_clip, weight_clip)
                if self.upstream_bias:
                    self.bW[l].clamp_(-weight_clip, weight_clip)
                self.V[l].clamp_(-weight_clip, weight_clip)
                self.barW[l].clamp_(-weight_clip, weight_clip)
                self.barV[l].clamp_(-weight_clip, weight_clip)
            if self.feedback_renorm == "fro_init":
                self._renorm_to_fro(self.V[l], self._v_fro_targets[l])
                self._renorm_to_fro(self.barW[l], self._bar_w_fro_targets[l])
                self._renorm_to_fro(self.barV[l], self._bar_v_fro_targets[l])

        return {
            "mean_abs_delta_w": float(torch.stack([t.abs().mean() for t in delta_w]).mean().item()),
            "mean_abs_delta_v": float(torch.stack([t.abs().mean() for t in delta_v]).mean().item()),
            "mean_abs_delta_bar_w": float(torch.stack([t.abs().mean() for t in delta_bar_w]).mean().item()),
            "mean_abs_delta_bar_v": float(torch.stack([t.abs().mean() for t in delta_bar_v]).mean().item()),
            "mean_abs_step_w": float(abs(eta_w) * torch.stack([t.abs().mean() for t in delta_w]).mean().item()),
            "mean_abs_step_v": float(abs(eta_v) * torch.stack([t.abs().mean() for t in delta_v]).mean().item()),
            "mean_abs_step_bar_w": float(
                abs(eta_bar_w) * torch.stack([t.abs().mean() for t in delta_bar_w]).mean().item()
            ),
            "mean_abs_step_bar_v": float(
                abs(eta_bar_v) * torch.stack([t.abs().mean() for t in delta_bar_v]).mean().item()
            ),
        }

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_upstream(x)[-1]
