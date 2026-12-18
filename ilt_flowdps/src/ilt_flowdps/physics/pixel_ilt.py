from functools import partial
from dataclasses import dataclass
import math
from time import perf_counter

import torch
from hopkins.resist import hard_resist, soft_resist
from ilt.optimization.losses import boundary_weight_map, ilt_loss
from ilt.optimization.parameterization import FilteredMask
from ilt.utils.metrics import binary_iou
from tqdm import tqdm

from .regularizers import SPATIAL_PENALTIES


@dataclass(frozen=True)
class RelativeUpdateConfig:
    tolerance: float = 1e-4
    patience: int = 10
    min_steps: int = 350

    def __post_init__(self):
        if not math.isfinite(self.tolerance) or self.tolerance < 0:
            raise ValueError("Relative-update tolerance must be finite and non-negative.")
        if type(self.patience) is not int or self.patience <= 0:
            raise ValueError("Relative-update patience must be a positive integer.")
        if type(self.min_steps) is not int or self.min_steps < 0:
            raise ValueError("Relative-update minimum steps must be a non-negative integer.")


def _relative_update(current, previous):
    value = (torch.linalg.vector_norm(current - previous)
             / torch.linalg.vector_norm(previous).clamp_min(1e-12))
    if not torch.isfinite(value):
        raise FloatingPointError("Non-finite soft-mask relative update.")
    return float(value)


def _converged(history, config):
    recent = history[-config.early_stop_window:]
    start, end = recent[0]["loss"], recent[-1]["loss"]
    relative_loss = abs(start - end) / max(abs(start), 1e-12)
    ious = [row["iou"] for row in recent]
    return (relative_loss < config.early_stop_relative_loss
            and max(ious) - min(ious) < config.early_stop_iou_span
            and max(row["mask_change"] for row in recent) < config.early_stop_mask_change)


def optimize_mask(imaging, target, cfg, penalty, weight, *, label, on_step, show_progress,
                  wavelet_levels=3, relative_update=None, initial_mask=None, return_soft=False,
                  record_every=None, on_record=None, on_snapshot=None):
    """PixelILT schedule with a selectable differentiable mask penalty."""
    if record_every is not None and (type(record_every) is not int or record_every <= 0):
        raise ValueError("record_every must be a positive integer or None")
    timed = record_every is not None or on_record is not None or on_snapshot is not None
    diagnostic_seconds = 0.0
    previous_optimization = 0.0
    if timed and target.is_cuda:
        torch.cuda.synchronize(target.device)
    started, previous_time = perf_counter(), 0.0
    mask_model = FilteredMask(target, cfg.mask_filter_sigma_px, cfg.border_margin_px).to(target.device)
    if initial_mask is not None:
        if (initial_mask.shape != target.shape or not torch.isfinite(initial_mask).all()
                or (initial_mask < 0).any() or (initial_mask > 1).any()):
            raise ValueError("Initial mask must match the target shape and be finite in [0, 1].")
        # Invert the initial sigmoid before applying the upstream manufacturing
        # filter. Do not threshold away the FlowLPS soft endpoint.
        with torch.no_grad():
            seed = initial_mask.detach().to(target).clamp(1e-6, 1 - 1e-6)
            mask_model.logits.copy_(torch.logit(seed) / cfg.mask_beta_start)
    optimizer = torch.optim.Adam(mask_model.parameters(), lr=cfg.learning_rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.iterations, eta_min=cfg.minimum_learning_rate
    )
    weights = boundary_weight_map(target, cfg.edge_weight, cfg.boundary_radius_px)
    threshold = imaging.config.resist_threshold
    spatial_penalty = SPATIAL_PENALTIES[penalty]
    if penalty == "wavelet":
        spatial_penalty = partial(spatial_penalty, levels=wavelet_levels)
    hardening = max(1, round(cfg.iterations * cfg.hardening_fraction))
    history, previous, best_mask = [], None, None
    best_iou, best_step, convergence_hits = -1.0, 0, 0
    if initial_mask is not None:
        # Keep the original endpoint as a candidate: filtering and continuation
        # need not improve its hard-mask print IoU.
        with torch.no_grad():
            seed = initial_mask.detach().to(target)
            best_mask = seed.clone() if return_soft else (seed >= 0.5).float()
            best_iou = binary_iou(hard_resist(imaging((seed >= 0.5).float()), threshold), target)
    check_update = cfg.early_stop and relative_update is not None and relative_update.tolerance > 0
    previous_soft, update_ratio, update_hits = None, None, 0
    stop_reason = "maximum iterations reached"
    with tqdm(total=cfg.iterations, desc=label, unit="step", disable=not show_progress) as progress:
        for step in range(cfg.iterations):
            fraction = min(step / hardening, 1.0)
            mask_beta = cfg.mask_beta_start + fraction * (cfg.mask_beta_end - cfg.mask_beta_start)
            resist_beta = cfg.resist_beta_start + fraction * (cfg.resist_beta_end - cfg.resist_beta_start)
            optimizer.zero_grad(set_to_none=True)
            mask = mask_model(mask_beta)
            if check_update and previous_soft is None:
                previous_soft = mask.detach()
            printed = soft_resist(imaging(mask), threshold, resist_beta)
            loss, parts = ilt_loss(mask, printed, target, weights,
                                  weight if penalty == "tv" else 0.0,
                                  cfg.binary_weight, cfg.area_weight)
            if penalty != "tv":
                regularizer = spatial_penalty(mask)
                loss = loss + weight * regularizer
                parts[penalty] = regularizer.detach()
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(mask_model.parameters(), cfg.gradient_clip))
            optimizer.step()
            schedule.step()
            completed = step + 1
            update_converged = False
            with torch.no_grad():
                current_soft = mask_model(mask_beta) if check_update else None
                if check_update:
                    update_ratio = _relative_update(current_soft, previous_soft)
                    previous_soft = current_soft
                    # Only consecutive optimizer steps after continuation count;
                    # the criterion is independent of the logging interval.
                    eligible = (completed >= relative_update.min_steps and step >= hardening)
                    update_hits = (update_hits + 1 if eligible
                                   and update_ratio < relative_update.tolerance else 0)
                    update_converged = update_hits >= relative_update.patience

            if on_step is not None:
                on_step(completed)
            progress.update()
            scheduled = (completed % record_every == 0 if record_every is not None
                         else step % cfg.log_every == 0)
            if not scheduled and completed != cfg.iterations and not update_converged:
                continue

            with torch.no_grad():
                validated_soft = current_soft if current_soft is not None else mask_model(mask_beta)
                hard = (validated_soft >= 0.5).float()
                printed_hard = hard_resist(imaging(hard), threshold)
                iou = binary_iou(printed_hard, target)
                change = 1.0 if previous is None else float((hard != previous).float().mean())
                previous = hard
                if iou > best_iou:
                    best_iou, best_step = iou, completed
                    best_mask = validated_soft.clone() if return_soft else hard
            row = dict(step=completed, loss=float(loss.detach()), iou=iou, mask_change=change,
                       relative_update=update_ratio, relative_update_hits=update_hits,
                       mask_beta=mask_beta, resist_beta=resist_beta, gradient_norm=grad_norm,
                       learning_rate=optimizer.param_groups[0]["lr"],
                       **{name: float(value) for name, value in parts.items()})
            if timed:
                if target.is_cuda:
                    torch.cuda.synchronize(target.device)
                elapsed = perf_counter() - started
                row.update(elapsed_seconds=elapsed, interval_seconds=elapsed - previous_time,
                           best_iou=best_iou, best_step=best_step)
                if on_snapshot is not None:
                    optimization = elapsed - diagnostic_seconds
                    row.update(optimization_seconds=optimization,
                               interval_optimization_seconds=optimization - previous_optimization)
                    previous_optimization = optimization
                previous_time = elapsed
            history.append(row)
            snapshot_started = perf_counter() if on_snapshot is not None else None
            if on_snapshot is not None:
                on_snapshot(dict(row), hard.detach().clone(), printed_hard.detach())
            if on_record is not None:
                on_record(dict(row))
            if on_snapshot is not None:
                diagnostic_seconds += perf_counter() - snapshot_started
            if show_progress:
                progress.set_postfix(loss=f"{row['loss']:.5f}", iou=f"{iou:.5f}", refresh=False)
            if update_converged:
                stop_reason = (f"early convergence: soft-mask relative update {update_ratio:.6g} "
                               f"< {relative_update.tolerance:g} for {update_hits} consecutive steps")
                break
            if (cfg.early_stop and step >= max(cfg.early_stop_min_step, hardening)
                    and len(history) >= cfg.early_stop_window):
                convergence_hits = convergence_hits + 1 if _converged(history, cfg) else 0
                if convergence_hits >= cfg.early_stop_patience:
                    stop_reason = "early convergence: fixed-beta loss/IoU/mask-change plateau"
                    break
    timing = dict(steps=completed, stop_reason=stop_reason, best_step=best_step,
                  relative_update=update_ratio, relative_update_hits=update_hits)
    if timed:
        timing["elapsed_seconds"] = history[-1]["elapsed_seconds"]
    if on_snapshot is not None:
        timing.update(optimization_seconds=history[-1]["optimization_seconds"],
                      diagnostic_seconds=diagnostic_seconds, total_wall_seconds=perf_counter() - started)
    return best_mask, history, timing
