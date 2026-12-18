"""Supervise final or late-TV Proxy prints through a differentiable RF rollout."""

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter, time_ns

import torch
from torch.utils.data import DataLoader, Subset

from ..data import PairedPngDataset
from ..prior.checkpoint import DEFAULT_RF_CHECKPOINT, load_prior
from ..benchmark.validation_config import evaluation_device
from .budget import InferenceBudget
from .losses import printed_gradient_loss


@dataclass(frozen=True)
class SFTConfig:
    mask_dir: str = ""
    target_dir: str = ""
    output_dir: str = ""
    rf_checkpoint: str = ""
    proxy_checkpoint: str = ""
    device: str = "cuda:0"
    image_size: int = 800
    pairing: str = "number"
    batch_size: int = 1
    accumulation_steps: int = 1
    workers: int = 4
    max_updates: int = 1000
    learning_rate: float = 1e-5
    ema_decay: float = 0.995
    gradient_clip: float = 1.0
    validation_fraction: float = 0.05
    seed: int = 42
    flow_steps: int | None = None
    inner_steps: int = 1
    inner_solver: str = "flowdps"
    supervision_mode: str = "final"
    supervision_start_time: float = 0.5
    dps_scale: float = 1.0
    max_guidance_rms: float = 1.0
    min_clean_weight: float = 0.1
    teacher_weight: float = 0.0
    printed_gradient_weight: float = 0.0
    final_resist_beta: float = 40.0
    checkpoint_prior: bool = True
    allow_proxy_basis_mismatch: bool = False
    log_every: int = 10
    validate_every: int = 100
    save_every: int = 100
    inference_budget: InferenceBudget = field(default_factory=InferenceBudget)

    def validate(self, *, training):
        for name in ("image_size", "batch_size", "accumulation_steps", "max_updates",
                     "inner_steps", "log_every", "validate_every", "save_every"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.image_size % 16:
            raise ValueError("image_size must be divisible by 16")
        if self.pairing not in ("number", "relative_path"):
            raise ValueError("pairing must be 'number' or 'relative_path'")
        if self.inner_solver not in ("flowdps", "proxy-tv"):
            raise ValueError("inner_solver must be 'flowdps' or 'proxy-tv'")
        if self.supervision_mode not in ("final", "late-tv"):
            raise ValueError("supervision_mode must be 'final' or 'late-tv'")
        if not math.isfinite(self.supervision_start_time) or not 0 <= self.supervision_start_time < 1:
            raise ValueError("supervision_start_time must be finite and in [0, 1)")
        if self.supervision_mode == "late-tv" and self.inner_solver != "proxy-tv":
            raise ValueError("late-tv supervision requires inner_solver='proxy-tv'")
        if type(self.workers) is not int or self.workers < 0:
            raise ValueError("workers must be a non-negative integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")
        for name in ("learning_rate", "gradient_clip", "dps_scale", "max_guidance_rms",
                     "min_clean_weight", "final_resist_beta"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.min_clean_weight > 1 or not 0 <= self.ema_decay < 1:
            raise ValueError("min_clean_weight must be <=1; ema_decay must be in [0,1)")
        if not 0 <= self.validation_fraction < 1:
            raise ValueError("validation_fraction must be in [0,1)")
        if not math.isfinite(self.teacher_weight) or self.teacher_weight < 0:
            raise ValueError("teacher_weight must be finite and non-negative")
        if not math.isfinite(self.printed_gradient_weight) or self.printed_gradient_weight < 0:
            raise ValueError("printed_gradient_weight must be finite and non-negative")
        for name in ("checkpoint_prior", "allow_proxy_basis_mismatch"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be true or false")
        if not self.mask_dir or not self.target_dir:
            raise ValueError("Set mask_dir and target_dir in the config or CLI")
        if torch.device(self.device).type not in ("cpu", "cuda"):
            raise ValueError("SFT supports one CPU or CUDA device")
        if self.flow_steps is not None and (type(self.flow_steps) is not int or self.flow_steps <= 0):
            raise ValueError("flow_steps must be null or a positive integer")
        if training:
            if not self.output_dir:
                raise ValueError("Set output_dir for training")
            if self.flow_steps is None:
                raise ValueError("Inference budget is not chosen: set flow_steps / --flow-steps")
            if (self.supervision_mode == "late-tv"
                    and (self.flow_steps - 1) / self.flow_steps < self.supervision_start_time):
                raise ValueError("No RF evaluation meets supervision_start_time; increase flow_steps")
            b = self.inference_budget
            if b.max_nfe is not None and self.flow_steps > b.max_nfe:
                raise ValueError("flow_steps exceeds inference_budget.max_nfe")
            if b.max_optical_updates is not None and self.flow_steps * self.inner_steps > b.max_optical_updates:
                raise ValueError("FlowDPS optical updates exceed inference_budget.max_optical_updates")
            if b.max_cg_iterations not in (None, 0):
                raise ValueError("ILT FlowDPS has no CG; max_cg_iterations is reserved and must be null/0")


def _atomic_json(path, payload):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _atomic_checkpoint(path, payload):
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def split_indices(dataset, fraction, seed):
    if fraction > 0 and len(dataset) < 2:
        raise ValueError("At least two pairs are needed for a held-out validation split")
    count = max(1, int(len(dataset) * fraction)) if fraction > 0 else 0
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed)).tolist()
    return order[count:], order[:count]


def _flow_config(config):
    from ..sampling.flowdps import FlowConfig
    return FlowConfig(steps=config.flow_steps, inner_steps=config.inner_steps,
                      scale=config.dps_scale, max_guidance_rms=config.max_guidance_rms,
                      min_clean_weight=config.min_clean_weight, encoding="signed",
                      polarity="feature-low")


def sample_sft_mask(model, proxy, target, noise, config, *, training=False, on_endpoint=None):
    """Shared SFT/evaluation trajectory; no teacher mask is required for inference."""
    from ilt.config import OptimizationConfig
    from ..physics.lithography import LithographyObjective, to_mask
    from ..sampling.flowdps import sample_flowdps

    # Match the existing FlowDPS guidance objective and its regularizers.
    optical_config = replace(OptimizationConfig(), boundary_radius_px=8, tv_weight=0.01)
    objective = LithographyObjective(proxy, target, optical_config)
    refiner = None
    if config.inner_solver == "proxy-tv":
        from .proxy_tv import proxy_tv_config, refine_proxy_tv

        def refiner(clean, time):
            mask, loss, _ = refine_proxy_tv(
                to_mask(clean, "signed", "feature-low"), proxy, target,
                proxy_tv_config(config.inner_steps), differentiable=training)
            # At this point mask is the TV-refined clean endpoint. No linear
            # bridge/noise recombination has happened for this RF evaluation.
            if on_endpoint is not None:
                on_endpoint(mask, time)
            return (1.0 - 2.0 * mask)[None, None], loss

    return sample_flowdps(
        model, objective, noise, _flow_config(config), label="sft-flowdps", show_progress=False,
        differentiable=training, checkpoint_prior=training and config.checkpoint_prior,
        endpoint_refiner=refiner)


def sample_loss(model, proxy, target, teacher, noise, config, *, training):
    """Only network weights are trainable; optics retain mask/input derivatives."""
    from hopkins.resist import soft_resist
    from ilt.optimization.losses import boundary_weight_map

    weights = boundary_weight_map(target, 3.0, 8)

    def supervise(mask):
        printed = soft_resist(proxy(mask), proxy.config.resist_threshold, config.final_resist_beta)
        gradient = (printed_gradient_loss(printed, target) if config.printed_gradient_weight > 0
                    else printed.new_zeros(()))
        return ((weights * (printed - target).square()).mean(),
                (mask - (1.0 - teacher) * 0.5).square().mean(), gradient)

    supervised = []

    def on_endpoint(mask, time):
        if config.supervision_mode == "late-tv" and time >= config.supervision_start_time:
            supervised.append(supervise(mask))

    mask, _ = sample_sft_mask(model, proxy, target, noise, config, training=training,
                              on_endpoint=on_endpoint)
    if config.supervision_mode == "final":
        supervised.append(supervise(mask))
    if not supervised:
        raise ValueError("No supervised TV endpoints in this rollout")
    optical = torch.stack([item[0] for item in supervised]).mean()
    teacher_loss = torch.stack([item[1] for item in supervised]).mean()
    gradient_loss = torch.stack([item[2] for item in supervised]).mean()
    loss = optical + config.teacher_weight * teacher_loss
    if config.printed_gradient_weight > 0:
        loss = loss + config.printed_gradient_weight * gradient_loss
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite SFT loss")
    return loss, dict(optical_loss=float(optical.detach()), teacher_loss=float(teacher_loss.detach()),
                      printed_gradient_loss=float(gradient_loss.detach())), mask


@torch.no_grad()
def _update_ema(ema, model, decay):
    for destination, source in zip(ema.parameters(), model.parameters()):
        destination.lerp_(source, 1.0 - decay)
    for destination, source in zip(ema.buffers(), model.buffers()):
        destination.copy_(source)


def _validate(model, proxy, dataset, indices, config, device):
    if not indices:
        return None
    total, optical, gradient, iou = 0.0, 0.0, 0.0, 0.0
    model.eval()
    for index in indices:
        item = dataset[index]
        target, teacher = item["target"][0].to(device), item["image"][0].to(device)
        generator = torch.Generator(device=device).manual_seed((config.seed + 1000000 + index) % 2**63)
        noise = torch.randn((1, 1, *target.shape), device=device, generator=generator)
        with torch.no_grad():
            loss, parts, mask = sample_loss(model, proxy, target, teacher, noise,
                                            config, training=False)
            hard_printed = proxy((mask >= 0.5).float()) < proxy.config.resist_threshold
            truth = target > 0.5
            union = (hard_printed | truth).sum()
            sample_iou = ((hard_printed & truth).sum().float() / union.clamp_min(1)
                          if union.item() else target.new_tensor(1.0))
        total += float(loss)
        optical += parts["optical_loss"]
        gradient += parts["printed_gradient_loss"]
        iou += float(sample_iou)

    return dict(loss=total / len(indices), optical_loss=optical / len(indices),
                printed_gradient_loss=gradient / len(indices),
                hard_feature_iou=iou / len(indices), samples=len(indices))


def train(config, *, resume=None, proxy_override=None):
    """Single-device FP32 trainer. CUDA work is never started by data preflight."""
    config.validate(training=True)
    dataset = PairedPngDataset(config.mask_dir, config.target_dir, image_size=config.image_size,
                               pairing=config.pairing)
    for index in range(len(dataset)):
        dataset[index]  # Validate every pair before model/GPU initialization.
    fingerprint = dataset.fingerprint()
    train_ids, val_ids = split_indices(dataset, config.validation_fraction, config.seed)
    output = Path(config.output_dir).expanduser().resolve()
    for root in (Path(config.mask_dir).resolve(), Path(config.target_dir).resolve()):
        if output == root or root in output.parents or output in root.parents:
            raise ValueError("Output directory must be separate from both data directories")
    if resume:
        resume = Path(resume).expanduser().resolve()
        if resume.parent != output:
            raise ValueError("Resume checkpoint must belong to output_dir")
    elif output.exists() and any(output.iterdir()):
        raise ValueError(f"Output is not empty; choose a new directory or --resume: {output}")

    # Paths may change when the experiment is uploaded. Dataset content, split,
    # update grouping, and all numerical settings must remain identical.
    contract = asdict(config)
    for key in ("mask_dir", "target_dir", "output_dir", "rf_checkpoint", "proxy_checkpoint",
                "device", "workers", "max_updates", "log_every", "save_every"):
        contract.pop(key)
    contract.update(data_fingerprint=fingerprint, train_ids=[dataset.ids[i] for i in train_ids],
                    validation_ids=[dataset.ids[i] for i in val_ids],
                    device_type=torch.device(config.device).type, platform=os.name)
    selection_metric = "validation_hard_feature_iou" if val_ids else "training_group_sft_loss"
    contract["selection_metric"] = selection_metric
    if config.inner_solver == "proxy-tv":
        from .proxy_tv import proxy_tv_config
        contract["proxy_tv"] = asdict(proxy_tv_config(config.inner_steps))
    if config.printed_gradient_weight > 0:
        contract["printed_gradient_loss"] = dict(input="soft_resist_printed", operator="forward_difference",
                                               reduction="mean_xy_mse", boundary="valid", pixel_step=1)

    with evaluation_device(config.device) as device:
        if device.type == "cuda":
            torch.cuda.set_device(device)
        torch.manual_seed(config.seed)
        source = resume or Path(config.rf_checkpoint or DEFAULT_RF_CHECKPOINT).expanduser()
        model, source_metadata = load_prior(source, device, config.image_size)
        model.requires_grad_(True).train()
        ema = deepcopy(model).eval().requires_grad_(False)
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, betas=(0.9, 0.99))
        state = torch.load(source, map_location="cpu", weights_only=True) if resume else None

        if proxy_override is None:
            from hopkins_surrogate.api import DEFAULT_CHECKPOINT
            from ..physics.lithography import load_optics
            proxy_path = Path(config.proxy_checkpoint or DEFAULT_CHECKPOINT)
            proxy = load_optics(proxy_path, device,
                                allow_basis_mismatch=config.allow_proxy_basis_mismatch)["proxy"]
            from hopkins_surrogate.checkpoint import kernel_fingerprint
            actual = kernel_fingerprint(proxy.hybrid.kernel_model.base, proxy.num_orders)
            expected = proxy.checkpoint["kernel_ckpt"]["fingerprint"]
            optics_metadata = dict(checkpoint_sha256=_sha256(proxy_path), basis_matches=actual == expected,
                                   expected_basis=expected, actual_basis=actual, optics=asdict(proxy.config))
        else:
            proxy = proxy_override.to(device).eval().requires_grad_(False)
            optics_metadata = dict(test_proxy=type(proxy).__name__, optics=asdict(proxy.config))
        contract["optics"] = optics_metadata
        step, epoch, next_batch, best_score = 0, 0, 0, None
        if state is not None:
            saved_contract = dict(state.get("training_contract", {}))
            saved_contract.setdefault("printed_gradient_weight", 0.0)
            if state.get("training_phase") != "sft_flowdps" or saved_contract != contract:
                raise ValueError("SFT resume requires the same dataset, split, optics and training settings")
            # Preserve old zero-weight contracts so resumed checkpoints still
            # agree with their original run_config.json used by evaluation.
            contract = state["training_contract"]
            model.load_state_dict(state["model"], strict=True)
            ema.load_state_dict(state["ema"], strict=True)
            optimizer.load_state_dict(state["optimizer"])
            step, epoch, next_batch = state["step"], state["epoch"], state["next_batch"]
            best_score = state["best_score"]
            source_metadata = state["source_checkpoint"]
            torch.set_rng_state(state["cpu_rng"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(state["cuda_rng"], device)
            if config.max_updates < step:
                raise ValueError("max_updates is smaller than the resumed optimizer step")
        else:
            source_metadata["sha256"] = _sha256(source)
        output.mkdir(parents=True, exist_ok=True)
        if not resume:
            _atomic_json(output / "run_config.json", dict(config=asdict(config), contract=contract,
                         source_checkpoint=source_metadata, dtype="float32", batch_execution="serial_samples",
                         selection_metric=selection_metric))
        _atomic_json(output / "run_status.json", dict(status="running", step=step))
        device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
        print(f"SFT START | {device} ({device_name}) | FP32 | train={len(train_ids)} val={len(val_ids)} "
              f"| loader batch={config.batch_size}, accumulation={config.accumulation_steps}, serial samples "
              f"| rollout NFE={config.flow_steps}, optical updates={config.flow_steps * config.inner_steps} "
              f"| inner solver={config.inner_solver}, supervision={config.supervision_mode} "
              f"| teacher weight={config.teacher_weight:g}, printed gradient weight={config.printed_gradient_weight:g} "
              f"| output={output}", flush=True)
        start = perf_counter()
        history_name = f"history-resume-{step:08d}-{time_ns()}.jsonl" if resume else "history.jsonl"
        log = (output / history_name).open("a", encoding="utf-8", buffering=1)

        def save(name):
            payload = dict(stage="rf", training_phase="sft_flowdps", step=step,
                           base_channels=source_metadata["base"], image_size=config.image_size,
                           identity=dict(objective_version=2, stage="rf", base_channels=source_metadata["base"],
                                         image_size=config.image_size, training_phase="sft_flowdps"),
                           model=model.state_dict(), ema=ema.state_dict(), optimizer=optimizer.state_dict(),
                           epoch=epoch, next_batch=next_batch, best_score=best_score,
                           selection_metric=selection_metric,
                           training_contract=contract, source_checkpoint=source_metadata,
                           cpu_rng=torch.get_rng_state(),
                           cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)
            _atomic_checkpoint(output / name, payload)

        try:
            while step < config.max_updates:
                permutation = torch.randperm(len(train_ids), generator=torch.Generator().manual_seed(
                    (config.seed + epoch) % 2**63)).tolist()
                ordered = [train_ids[i] for i in permutation]
                batches = math.ceil(len(ordered) / config.batch_size)
                if next_batch >= batches:
                    epoch, next_batch = epoch + 1, 0
                    continue
                # Loader RNG is separate from the RF noise stream, including on resume.
                loader = DataLoader(Subset(dataset, ordered[next_batch * config.batch_size:]),
                                    batch_size=config.batch_size, shuffle=False, num_workers=config.workers,
                                    pin_memory=device.type == "cuda",
                                    generator=torch.Generator().manual_seed((config.seed + epoch) % 2**63))
                iterator = iter(loader)
                while next_batch < batches and step < config.max_updates:
                    group_batches = min(config.accumulation_steps, batches - next_batch)
                    group_samples = min(group_batches * config.batch_size,
                                        len(ordered) - next_batch * config.batch_size)
                    optimizer.zero_grad(set_to_none=True)
                    model.train()
                    totals = dict(loss=0.0, optical_loss=0.0, teacher_loss=0.0, printed_gradient_loss=0.0)
                    for _ in range(group_batches):
                        batch = next(iterator)
                        for offset in range(len(batch["image"])):
                            teacher = batch["image"][offset, 0].to(device)
                            target = batch["target"][offset, 0].to(device)
                            noise = torch.randn((1, 1, *target.shape), device=device)
                            loss, parts, _ = sample_loss(model, proxy, target, teacher,
                                                         noise, config, training=True)
                            (loss / group_samples).backward()
                            totals["loss"] += float(loss.detach()) / group_samples
                            for key in parts:
                                totals[key] += parts[key] / group_samples


                        next_batch += 1
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip,
                                                                     error_if_nonfinite=True))
                    optimizer.step()
                    _update_ema(ema, model, config.ema_decay)

                    step += 1
                    validation = (_validate(ema, proxy, dataset, val_ids, config, device)
                                  if step % config.validate_every == 0 or step == config.max_updates else None)
                    score = (validation["hard_feature_iou"] if validation
                             else (totals["loss"] if not val_ids else None))
                    row = dict(step=step, epoch=epoch, **totals, gradient_norm=grad_norm,
                               validation=validation, elapsed_seconds=perf_counter() - start,
                               inference_nfe=config.flow_steps,
                               inference_optical_updates=config.flow_steps * config.inner_steps)
                    log.write(json.dumps(row, allow_nan=False) + "\n")
                    if step == 1 or step % config.log_every == 0 or step == config.max_updates:
                        print(f"SFT update {step}/{config.max_updates} | optical={totals['optical_loss']:.6g} "
                              f"| printed_gradient={totals['printed_gradient_loss']:.6g} "
                              f"| grad={grad_norm:.6g} | validation={validation}", flush=True)
                    improved = score is not None and (best_score is None or (
                        score > best_score if val_ids else score < best_score))
                    if improved:
                        best_score = score
                        save("best.pt")
                    if improved or step % config.save_every == 0 or step == config.max_updates:
                        save("latest.pt")
                        _atomic_json(output / "run_status.json", dict(status="running", step=step))
            _atomic_json(output / "run_status.json", dict(status="complete", step=step))
        except BaseException as error:
            # Never save a half-accumulated update as resumable state. latest.pt
            # remains the last completed checkpoint; all history/partial files stay.
            _atomic_json(output / "run_status.json", dict(
                status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                step=step, error=f"{type(error).__name__}: {error}"))
            raise
        finally:
            log.close()
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mask-dir")
    parser.add_argument("--target-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--rf-checkpoint")
    parser.add_argument("--device")
    parser.add_argument("--pairing", choices=("number", "relative_path"))
    parser.add_argument("--flow-steps", type=int)
    parser.add_argument("--max-updates", type=int)
    parser.add_argument("--supervision-mode", choices=("final", "late-tv"))
    parser.add_argument("--printed-gradient-weight", type=float)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--check-data", action="store_true")
    args = parser.parse_args(argv)
    raw = json.loads(args.config.read_text(encoding="utf-8"))
    for key in ("mask_dir", "target_dir", "output_dir", "rf_checkpoint", "device", "pairing", "flow_steps",
                "max_updates", "supervision_mode", "printed_gradient_weight"):
        if getattr(args, key) is not None:
            raw[key] = getattr(args, key)
    raw["inference_budget"] = InferenceBudget(**raw.get("inference_budget", {}))
    config = SFTConfig(**raw)
    config.validate(training=not args.check_data)
    if args.check_data:
        dataset = PairedPngDataset(config.mask_dir, config.target_dir, image_size=config.image_size,
                                   pairing=config.pairing)
        for i in range(len(dataset)):
            dataset[i]
        train_ids, val_ids = split_indices(dataset, config.validation_fraction, config.seed)
        print(json.dumps(dict(pairs=len(dataset), training=len(train_ids), validation=len(val_ids),
                              data_fingerprint=dataset.fingerprint(), pairing=dataset.pairing,
                              pair_examples=[dict(sample_id=dataset.ids[i], mask=str(pair[0]), target=str(pair[1]))
                                             for i, pair in enumerate(dataset.pairs[:5])],
                              gpu_used=False), indent=2))
        return
    train(config, resume=args.resume)


if __name__ == "__main__":
    main()
