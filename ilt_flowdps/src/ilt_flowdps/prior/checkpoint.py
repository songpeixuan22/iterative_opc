from pathlib import Path
from collections.abc import Mapping

import torch

from .unet import UNet2D


DEFAULT_RF_CHECKPOINT = Path(__file__).resolve().parents[3] / "checkpoints" / "rf_latest.pt"


def _specification(payload):
    if not isinstance(payload, Mapping):
        raise ValueError("Expected an ILT RF checkpoint dictionary")
    if "objective" in payload or "model_arch" in payload or "conditional" in payload:
        if payload.get("objective") != "rectified_flow" or payload.get("conditional") is not False:
            raise ValueError("Expected an unconditional ILT rectified_flow checkpoint")
        if payload.get("model_arch") != UNet2D.architecture:
            raise ValueError(f"Unsupported ILT model_arch: {payload.get('model_arch')!r}")
        return payload.get("base"), {"format": "legacy-ilt-rf", "stage": "rf"}

    # The standalone flow.train format identifies its process using stage and
    # objective_version rather than the legacy objective/model_arch fields.
    required = {"identity", "stage", "step", "base_channels", "image_size", "model", "ema"}
    identity = payload.get("identity")
    if not required.issubset(payload) or not isinstance(identity, Mapping):
        raise ValueError("Unrecognized ILT RF checkpoint format")
    if payload["stage"] not in ("rf", "reflow") or identity.get("objective_version") != 2:
        raise ValueError("Expected diffusion4ILT-flow RF/reflow objective_version=2")
    for key in ("stage", "base_channels", "image_size"):
        if identity.get(key) != payload[key]:
            raise ValueError(f"RF checkpoint identity disagrees with top-level {key}")
    if type(payload["step"]) is not int or payload["step"] < 0:
        raise ValueError("RF checkpoint step must be a non-negative integer")
    if not isinstance(payload["ema"], Mapping) or not payload["ema"]:
        raise ValueError("diffusion4ILT-flow checkpoint requires EMA weights")
    return payload["base_channels"], dict(format="diffusion4ilt-flow-v2", stage=payload["stage"],
                                         step=payload["step"], objective_version=2)


def load_prior(path: Path, device: torch.device, grid_size: int):
    """Load either supported ILT RF format, strictly checking the complete network."""
    path = Path(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    base, specification = _specification(payload)
    if type(base) is not int or base <= 0:
        raise ValueError("RF base channel count must be a positive integer")
    if (type(payload.get("image_size")) is not int or payload["image_size"] != grid_size
            or grid_size % 16):
        raise ValueError(f"RF grid {payload.get('image_size')} does not match optical grid {grid_size}")

    source = "ema" if payload.get("ema") else "model"
    model = UNet2D(base=base)
    model.load_state_dict(payload[source], strict=True)
    metadata = {key: payload.get(key) for key in ("base", "epoch", "global_step", "image_size", "model_arch")}
    metadata.update(path=str(path.resolve()), weights=source, base=base,
                    model_arch=UNet2D.architecture, **specification)
    if "training_phase" in payload:
        metadata["training_phase"] = payload["training_phase"]
    return model.eval().requires_grad_(False).to(device), metadata
