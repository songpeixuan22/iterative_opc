"""Read only the inference fields of a saved SFT run; no trainer dependency."""

from contextlib import contextmanager
from dataclasses import dataclass, field, fields, replace
import math

import torch

from ..physics.lithography import LithographyObjective
from ..sampling.flowdps import FlowConfig, sample_flowdps
from ..training.budget import InferenceBudget


@dataclass(frozen=True)
class ValidationConfig:
    device: str = "cpu"
    image_size: int = 800
    pairing: str = "number"
    seed: int = 42
    flow_steps: int = 15
    inner_steps: int = 10
    inner_solver: str = "proxy-tv"
    supervision_mode: str = "final"
    supervision_start_time: float = 0.5
    dps_scale: float = 1.0
    max_guidance_rms: float = 1.0
    min_clean_weight: float = 0.1
    inference_budget: InferenceBudget = field(default_factory=InferenceBudget)

    @classmethod
    def from_record(cls, raw, device):
        # Training paths, optimizer, teacher loss and supervision settings do
        # not change this inference trajectory. Require its defining fields.
        required = {"image_size", "pairing", "seed", "flow_steps", "inner_steps", "inner_solver"}
        if not required.issubset(raw):
            raise ValueError(f"Missing saved inference fields: {sorted(required - raw.keys())}")
        values = {item.name: raw[item.name] for item in fields(cls) if item.name in raw}
        values.update(device=device, inference_budget=InferenceBudget(**raw.get("inference_budget", {})))
        return cls(**values)

    def validate(self, *, training):
        for name in ("image_size", "flow_steps", "inner_steps"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.image_size % 16 or self.pairing not in ("number", "relative_path"):
            raise ValueError("Grid must be divisible by 16; pairing must be number/relative_path")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")
        if self.inner_solver != "proxy-tv":
            raise ValueError("This comparison requires the saved Proxy-TV SFT solver")
        if self.supervision_mode not in ("final", "late-tv"):
            raise ValueError("Unknown saved SFT supervision mode")
        if not math.isfinite(self.supervision_start_time) or not 0 <= self.supervision_start_time < 1:
            raise ValueError("supervision_start_time must be in [0, 1)")
        for name in ("dps_scale", "max_guidance_rms", "min_clean_weight"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.min_clean_weight > 1 or torch.device(self.device).type not in ("cpu", "cuda"):
            raise ValueError("min_clean_weight must be <=1; use CPU or one CUDA device")
        if training:
            if (self.supervision_mode == "late-tv"
                    and (self.flow_steps - 1) / self.flow_steps < self.supervision_start_time):
                raise ValueError("Saved training schedule has no supervised late endpoint")
            budget = self.inference_budget
            if budget.max_nfe is not None and self.flow_steps > budget.max_nfe:
                raise ValueError("Saved NFE exceeds training budget")
            if (budget.max_optical_updates is not None
                    and self.flow_steps * self.inner_steps > budget.max_optical_updates):
                raise ValueError("Saved optical updates exceed training budget")
            if budget.max_cg_iterations not in (None, 0):
                raise ValueError("ILT RF+Proxy-TV has no CG")


@torch.no_grad()
def sample_sft_mask(model, proxy, target, noise, config, *, on_endpoint=None):
    """Frozen RF/SFT + per-NFE Proxy-TV, including the original noise bridge."""
    from ilt.config import OptimizationConfig

    objective = LithographyObjective(
        proxy, target, replace(OptimizationConfig(), boundary_radius_px=8, tv_weight=0.01))
    flow = FlowConfig(steps=config.flow_steps, inner_steps=config.inner_steps,
                      inner_solver="proxy-tv", encoding="signed", polarity="feature-low",
                      scale=config.dps_scale, max_guidance_rms=config.max_guidance_rms,
                      min_clean_weight=config.min_clean_weight)
    refiner = None
    if on_endpoint is not None:
        from ..physics.lithography import to_mask
        from ..sampling.proxy_tv import proxy_tv_config, refine_proxy_tv

        def refiner(clean, time):
            mask, loss, _ = refine_proxy_tv(to_mask(clean, "signed", "feature-low"),
                                            proxy, target, proxy_tv_config(config.inner_steps))
            on_endpoint(mask, time)
            return (1.0 - 2.0 * mask)[None, None], loss

    return sample_flowdps(model, objective, noise, flow, label="sft-flowdps", show_progress=False,
                          endpoint_refiner=refiner)


@contextmanager
def evaluation_device(name):
    """Portable evaluation: no machine-specific GPU, power or pacing policy."""
    device = torch.device(name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Use CPU or one CUDA device")
    yield device
