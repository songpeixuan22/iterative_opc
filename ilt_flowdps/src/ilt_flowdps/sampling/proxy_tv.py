"""Functional PixelILT Adam updates, differentiable through the clean endpoint."""

from dataclasses import replace
import math

import torch
from hopkins.resist import hard_resist, soft_resist
from hopkins.resist.models import gaussian_blur2d
from ilt.config import OptimizationConfig
from ilt.optimization.losses import boundary_weight_map, ilt_loss
from ilt.utils.metrics import binary_iou



def proxy_tv_config(steps):
    # Match the standalone benchmark's PixelILT profile. Each NFE runs the
    # requested fixed number of updates and starts a fresh optimizer/schedule.
    return replace(OptimizationConfig(), iterations=steps, early_stop=False, log_every=10,
                   mask_filter_sigma_px=10.0, border_margin_px=0,
                   boundary_radius_px=8, tv_weight=0.01)


def _safe_sqrt(value):
    # Adam's second moment can be exactly zero. Choose a finite derivative at
    # that point without changing the forward sqrt(0)=0 or epsilon placement.
    return torch.where(value > 0, value.clamp_min(torch.finfo(value.dtype).tiny).sqrt(),
                       torch.zeros_like(value))


def refine_proxy_tv(initial_mask, imaging, target, cfg, *, differentiable=False):
    """Return the soft candidate selected by PixelILT's hard-print IoU checks.

    Functional Adam preserves the update graph during SFT. Candidate indices
    are discrete; gradients follow the selected soft mask, not hard resist/IoU.
    """
    if cfg.iterations <= 0 or cfg.early_stop:
        raise ValueError("Differentiable Proxy-TV requires positive fixed iterations and no early stop")
    with torch.enable_grad():
        initial = initial_mask if differentiable else initial_mask.detach()
        logits = torch.logit(initial.clamp(1e-6, 1 - 1e-6)) / cfg.mask_beta_start
        logits = logits.requires_grad_(True)
        window = torch.ones_like(target)
        if cfg.border_margin_px > 0:
            margin = cfg.border_margin_px
            window[:margin, :] = window[-margin:, :] = 0
            window[:, :margin] = window[:, -margin:] = 0
        weights = boundary_weight_map(target, cfg.edge_weight, cfg.boundary_radius_px)
        threshold = imaging.config.resist_threshold

        def mask_at(value, beta):
            return torch.sigmoid(beta * gaussian_blur2d(value, cfg.mask_filter_sigma_px)) * window

        with torch.no_grad():
            best_iou = binary_iou(hard_resist(imaging((initial >= 0.5).float()), threshold), target)
        best_mask, best_step = initial, 0
        moment, variance = torch.zeros_like(logits), torch.zeros_like(logits)
        hardening = max(1, round(cfg.iterations * cfg.hardening_fraction))
        history = []
        for step in range(cfg.iterations):
            fraction = min(step / hardening, 1.0)
            mask_beta = cfg.mask_beta_start + fraction * (cfg.mask_beta_end - cfg.mask_beta_start)
            resist_beta = cfg.resist_beta_start + fraction * (cfg.resist_beta_end - cfg.resist_beta_start)
            mask = mask_at(logits, mask_beta)
            loss, _ = ilt_loss(mask, soft_resist(imaging(mask), threshold, resist_beta),
                               target, weights, cfg.tv_weight, cfg.binary_weight, cfg.area_weight)
            gradient, = torch.autograd.grad(loss, logits, create_graph=differentiable)
            norm = torch.linalg.vector_norm(gradient)
            gradient = gradient * (cfg.gradient_clip / (norm + 1e-6)).clamp(max=1.0)
            moment = moment.lerp(gradient, 0.1)
            variance = variance.mul(0.999).addcmul(gradient, gradient, value=0.001)
            completed = step + 1
            lr = cfg.minimum_learning_rate + (cfg.learning_rate - cfg.minimum_learning_rate) * (
                1 + math.cos(math.pi * step / cfg.iterations)) / 2
            denominator = _safe_sqrt(variance) / math.sqrt(1 - 0.999**completed) + 1e-8
            logits = logits.addcdiv(moment, denominator, value=-lr / (1 - 0.9**completed))
            if not differentiable:
                logits = logits.detach().requires_grad_(True)
                moment, variance = moment.detach(), variance.detach()

            if step % cfg.log_every == 0 or completed == cfg.iterations:
                candidate = mask_at(logits, mask_beta)
                with torch.no_grad():
                    iou = binary_iou(hard_resist(imaging((candidate >= 0.5).float()), threshold), target)
                if iou > best_iou:
                    best_iou, best_mask, best_step = iou, candidate, completed
                history.append(dict(step=completed, loss=float(loss.detach()), iou=iou))
        if not torch.isfinite(best_mask).all() or not torch.isfinite(loss):
            raise FloatingPointError("Non-finite Proxy-TV iterate")
        result = best_mask if differentiable else best_mask.detach()
        return result, loss.detach(), dict(steps=cfg.iterations, best_step=best_step, history=history)
