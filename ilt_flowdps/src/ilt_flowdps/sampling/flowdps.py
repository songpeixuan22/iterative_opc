from dataclasses import dataclass

import torch
from tqdm import tqdm
from torch.utils.checkpoint import checkpoint

from ..physics.lithography import to_mask


@dataclass(frozen=True)
class FlowConfig:
    steps: int = 250
    inner_steps: int = 1
    scale: float = 1.0
    max_guidance_rms: float = 1.0
    min_clean_weight: float = 0.10
    hardening_fraction: float = 0.30
    resist_beta_start: float = 8.0
    resist_beta_end: float = 40.0
    encoding: str = "signed"
    polarity: str = "feature-high"
    log_every: int = 10
    inner_solver: str = "gradient"

    def __post_init__(self):
        if self.inner_solver not in ("gradient", "proxy-tv"):
            raise ValueError("inner_solver must be 'gradient' or 'proxy-tv'")


def _endpoint_descent(endpoint, objective, beta, time_weight, config, *, differentiable=False):
    with torch.enable_grad():
        endpoint = (endpoint if differentiable else endpoint.detach()).requires_grad_(True)
        image = to_mask(endpoint, config.encoding, config.polarity)
        loss = objective(image, beta)
        (gradient,) = torch.autograd.grad(loss * image.numel(), endpoint,
                                          create_graph=differentiable)

    gradient = time_weight * gradient
    rms = gradient.square().mean().sqrt()
    if differentiable:
        # Clamp before sqrt so an exactly zero guidance gradient has a finite
        # derivative during SFT. This is the same RMS clipping map.
        divisor = (gradient.square().mean() / config.max_guidance_rms**2).clamp_min(1.0).sqrt()
    else:
        divisor = (rms / config.max_guidance_rms).clamp_min(1.0)
    gradient = gradient / divisor
    return gradient, loss.detach(), rms


def sample_flowdps(prior, objective, initial_noise, config, *, label, show_progress=True, on_step=None,
                   differentiable=False, checkpoint_prior=False, endpoint_refiner=None):
    with torch.set_grad_enabled(differentiable):
        return _sample_flowdps(prior, objective, initial_noise, config, label=label,
                               show_progress=show_progress, on_step=on_step,
                               differentiable=differentiable, checkpoint_prior=checkpoint_prior,
                               endpoint_refiner=endpoint_refiner)


def _sample_flowdps(prior, objective, initial_noise, config, *, label, show_progress, on_step,
                    differentiable, checkpoint_prior, endpoint_refiner):
    """Euler FlowDPS with the clean-endpoint Jacobian approximation."""
    state = initial_noise.clone()
    dt = 1.0 / config.steps
    history = []
    with tqdm(total=config.steps, desc=label, unit="step", disable=not show_progress) as progress:
        for step in range(config.steps):
            time = step * dt
            next_time = (step + 1) * dt
            fraction = min(time / config.hardening_fraction, 1.0)
            beta = config.resist_beta_start + fraction * (config.resist_beta_end - config.resist_beta_start)
            times = state.new_full((1,), time)
            velocity = (checkpoint(prior, state, times, use_reentrant=False)
                        if differentiable and checkpoint_prior else prior(state, times))
            clean = state + (1.0 - time) * velocity
            noise = state - time * velocity
            # FlowDPS Eq. 26 in noise-to-data time. Floor the clean coefficient
            # at the noise endpoint, where (1-t)/t^2 is singular.
            time_weight = (1.0 - time) / max(time, config.min_clean_weight) ** 2
            clean_step = dt * config.scale / (next_time * config.inner_steps)
            if endpoint_refiner is None and config.inner_solver == "proxy-tv":
                from .proxy_tv import proxy_tv_config, refine_proxy_tv
                mask, loss, tv = refine_proxy_tv(
                    to_mask(clean, config.encoding, config.polarity), objective.optics,
                    objective.target, proxy_tv_config(config.inner_steps),
                    **({"differentiable": True} if differentiable else {}))
                if config.encoding == "signed":
                    value = 1.0 - 2.0 * mask if config.polarity == "feature-low" else 2.0 * mask - 1.0
                else:
                    value = 1.0 - mask if config.polarity == "feature-low" else mask
                clean = value[None, None]
            elif endpoint_refiner is None:
                for _ in range(config.inner_steps):
                    gradient, loss, rms = _endpoint_descent(clean, objective, beta, time_weight, config,
                                                            differentiable=differentiable)
                    clean = clean - clean_step * gradient
            else:
                clean, loss = endpoint_refiner(clean, time)
            state = next_time * clean + (1.0 - next_time) * noise

            completed = step + 1
            if completed == 1 or completed % config.log_every == 0 or completed == config.steps:
                loss_value = float(loss)
                if endpoint_refiner is None and config.inner_solver == "gradient":
                    diagnostics = dict(guidance_rms_before_clip=float(rms))
                elif endpoint_refiner is None:
                    diagnostics = dict(inner_solver="proxy-tv", tv_steps=tv["steps"],
                                       tv_best_step=tv["best_step"])
                else:
                    diagnostics = dict(inner_solver="proxy-tv")
                if not torch.isfinite(state).all().item():
                    raise FloatingPointError(f"{label}: non-finite RF state at step {completed}")
                history.append(dict(step=completed, time=time, loss=loss_value, **diagnostics))
                if show_progress:
                    progress.set_postfix(loss=f"{loss_value:.5f}", refresh=False)
            progress.update()
            if on_step is not None:
                on_step(completed)
    return to_mask(state, config.encoding, config.polarity), history
