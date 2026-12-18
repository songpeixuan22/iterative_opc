"""CPU checks for differentiated FlowDPS, optimization state and resume."""

from copy import deepcopy
from contextlib import redirect_stdout
from dataclasses import dataclass, replace
import json
import io
import hashlib
from pathlib import Path
import unittest
import uuid
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from ilt_flowdps.prior.checkpoint import load_prior
from ilt_flowdps.prior.unet import UNet2D
from ilt_flowdps.sampling.flowdps import FlowConfig, _endpoint_descent
from ilt_flowdps.training.budget import InferenceBudget
from ilt_flowdps.training.sft import SFTConfig, main, sample_loss, train


@dataclass(frozen=True)
class ToyOpticsConfig:
    grid_size: int = 32
    resist_threshold: float = 0.3357889756677475


class ToyProxy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = ToyOpticsConfig()
        self.gain = torch.nn.Parameter(torch.tensor(0.85107421875), requires_grad=False)

    def forward(self, mask):
        return self.gain * (1.0 - mask).square()


class SFTTests(unittest.TestCase):
    def setUp(self):
        self.root = Path("work/sft_cpu_tests") / uuid.uuid4().hex
        self.root.mkdir(parents=True)

    def tensors(self):
        target = torch.zeros(32, 32)
        target[8:24, 12:20] = 1
        teacher = 1.0 - 2.0 * target
        noise = torch.randn((1, 1, 32, 32), generator=torch.Generator().manual_seed(12)) * 0.1
        return target, teacher, noise

    def test_full_rollout_gradient_matches_finite_difference_and_checkpointing(self):
        class Prior(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(0.05))

            def forward(self, x, time):
                return x * self.weight + 0.1

        model, proxy = Prior(), ToyProxy()
        target, teacher, noise = self.tensors()
        cfg = SFTConfig(flow_steps=2, dps_scale=0.001, max_guidance_rms=1000,
                        teacher_weight=0.2, printed_gradient_weight=0.3, checkpoint_prior=False)
        loss, _, mask = sample_loss(model, proxy, target, teacher, noise, cfg, training=True)
        loss.backward()
        gradient = model.weight.grad.clone()
        self.assertTrue(torch.isfinite(gradient))
        self.assertNotEqual(float(gradient), 0)
        with torch.no_grad():
            model.weight.add_(0.001)
        plus, _, _ = sample_loss(model, proxy, target, teacher, noise, cfg, training=False)
        with torch.no_grad():
            model.weight.sub_(0.002)
        minus, _, _ = sample_loss(model, proxy, target, teacher, noise, cfg, training=False)
        with torch.no_grad():
            model.weight.add_(0.001)
        finite_difference = (plus - minus) / 0.002
        torch.testing.assert_close(gradient, finite_difference, rtol=0.03, atol=2e-5)
        model.weight.grad = None
        other, _, checkpoint_mask = sample_loss(model, proxy, target, teacher, noise,
                                                replace(cfg, checkpoint_prior=True), training=True)
        other.backward()
        torch.testing.assert_close(model.weight.grad, gradient, rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(checkpoint_mask, mask, rtol=1e-5, atol=1e-7)
        self.assertIsNone(proxy.gain.grad)

    def test_zero_guidance_has_finite_derivative(self):
        endpoint = torch.zeros((1, 1, 32, 32), requires_grad=True)
        gradient, _, _ = _endpoint_descent(endpoint, lambda mask, beta: mask.sum() * 0,
                                            8, 1, FlowConfig(), differentiable=True)
        value = (endpoint - gradient).sum()
        value.backward()
        self.assertTrue(torch.isfinite(endpoint.grad).all())

    def fixture(self):
        masks, targets = self.root / "masks", self.root / "targets"
        masks.mkdir()
        targets.mkdir()
        for i in range(3):
            pixels = np.full((32, 32), 255, dtype=np.uint8)
            pixels[6+i:22+i, 10:20] = 0
            Image.fromarray(pixels).save(masks / f"mask_{i:05d}.png")
            Image.fromarray(pixels).save(targets / f"layout_{i:05d}.png")
        torch.manual_seed(4)
        model = UNet2D(base=4)
        checkpoint = self.root / "initial.pt"
        torch.save(dict(stage="rf", step=35000, image_size=32, base_channels=4,
                        identity=dict(stage="rf", objective_version=2, image_size=32, base_channels=4),
                        model=model.state_dict(), ema=deepcopy(model.state_dict())), checkpoint)
        return SFTConfig(mask_dir=str(masks), target_dir=str(targets), rf_checkpoint=str(checkpoint),
                         output_dir=str(self.root / "run"), device="cpu", image_size=32,
                         workers=0, batch_size=2, accumulation_steps=2, validation_fraction=0,
                         max_updates=2, flow_steps=2, dps_scale=0.001, max_guidance_rms=1000,
                         checkpoint_prior=True, validate_every=1, save_every=1)

    def test_optimizer_checkpoint_resume_and_inference_loading(self):
        cfg = replace(self.fixture(), printed_gradient_weight=0.1)
        proxy = ToyProxy()
        output = train(cfg, proxy_override=proxy)
        uninterrupted = torch.load(output / "latest.pt", weights_only=True)
        partial_cfg = replace(cfg, output_dir=str(self.root / "resumed"), max_updates=1)
        partial = train(partial_cfg, proxy_override=ToyProxy())
        train(replace(partial_cfg, max_updates=2), resume=partial / "latest.pt", proxy_override=ToyProxy())
        resumed = torch.load(partial / "latest.pt", weights_only=True)
        for name in uninterrupted["model"]:
            torch.testing.assert_close(uninterrupted["model"][name], resumed["model"][name], rtol=0, atol=0)
            torch.testing.assert_close(uninterrupted["ema"][name], resumed["ema"][name], rtol=0, atol=0)
        loaded, metadata = load_prior(output / "latest.pt", torch.device("cpu"), 32)
        self.assertEqual(metadata["training_phase"], "sft_flowdps")
        self.assertFalse(loaded.training)
        self.assertEqual(uninterrupted["training_contract"]["printed_gradient_weight"], 0.1)
        self.assertEqual(uninterrupted["training_contract"]["printed_gradient_loss"]["boundary"], "valid")
        row = json.loads((output / "history.jsonl").read_text().splitlines()[-1])
        self.assertGreater(row["printed_gradient_loss"], 0.)
        self.assertEqual(json.loads((output / "run_status.json").read_text())["status"], "complete")
        with self.assertRaisesRegex(ValueError, "same dataset"):
            train(replace(partial_cfg, max_updates=3, learning_rate=2e-5),
                  resume=partial / "latest.pt", proxy_override=ToyProxy())
        with self.assertRaisesRegex(ValueError, "same dataset"):
            train(replace(partial_cfg, max_updates=3, printed_gradient_weight=0.2),
                  resume=partial / "latest.pt", proxy_override=ToyProxy())

    def test_old_zero_weight_contract_resumes_without_changing_saved_contract(self):
        cfg = replace(self.fixture(), max_updates=1)
        output = train(cfg, proxy_override=ToyProxy())
        path = output / "latest.pt"
        payload = torch.load(path, weights_only=True)
        payload["training_contract"].pop("printed_gradient_weight")
        torch.save(payload, path)
        record_path = output / "run_config.json"
        record = json.loads(record_path.read_text())
        record["config"].pop("printed_gradient_weight")
        record["contract"].pop("printed_gradient_weight")
        record_path.write_text(json.dumps(record), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "same dataset"):
            train(replace(cfg, max_updates=2, printed_gradient_weight=0.1),
                  resume=path, proxy_override=ToyProxy())
        train(replace(cfg, max_updates=2), resume=path, proxy_override=ToyProxy())
        resumed = torch.load(path, weights_only=True)
        self.assertEqual(resumed["step"], 2)
        self.assertEqual(resumed["training_contract"], record["contract"])

    def test_budget_configuration_is_not_silently_ignored(self):
        cfg = SFTConfig(mask_dir="masks", target_dir="targets", output_dir="out")
        cfg.validate(training=False)
        with self.assertRaisesRegex(ValueError, "not chosen"):
            cfg.validate(training=True)
        with self.assertRaises(ValueError):
            replace(cfg, flow_steps=3, inference_budget=InferenceBudget(max_nfe=2)).validate(training=True)
        with self.assertRaisesRegex(ValueError, "no CG"):
            replace(cfg, flow_steps=2, inference_budget=InferenceBudget(max_cg_iterations=1)).validate(training=True)

    def test_preflight_does_not_load_a_network_or_require_a_budget(self):
        cfg = self.fixture()
        config_path = self.root / "check.json"
        config_path.write_text(json.dumps(dict(mask_dir=cfg.mask_dir, target_dir=cfg.target_dir,
                                               image_size=32, device="cuda:0")), encoding="utf-8")
        with patch("ilt_flowdps.training.sft.load_prior") as loader, redirect_stdout(io.StringIO()) as output:
            main(["--config", str(config_path), "--printed-gradient-weight", "0.1", "--check-data"])
        loader.assert_not_called()
        self.assertFalse(json.loads(output.getvalue())["gpu_used"])

    def test_validation_and_failure_preserve_the_last_completed_checkpoint(self):
        cfg = replace(self.fixture(), validation_fraction=0.34, max_updates=1, printed_gradient_weight=0.1)
        output = train(cfg, proxy_override=ToyProxy())
        row = json.loads((output / "history.jsonl").read_text().splitlines()[-1])
        self.assertEqual(row["validation"]["samples"], 1)
        self.assertTrue(0 <= row["validation"]["hard_feature_iou"] <= 1)
        self.assertGreater(row["validation"]["printed_gradient_loss"], 0)
        digest = hashlib.sha256((output / "latest.pt").read_bytes()).hexdigest()
        with patch("ilt_flowdps.training.sft.sample_loss", side_effect=RuntimeError("test interruption")):
            with self.assertRaisesRegex(RuntimeError, "test interruption"):
                train(replace(cfg, max_updates=2), resume=output / "latest.pt", proxy_override=ToyProxy())
        self.assertEqual(hashlib.sha256((output / "latest.pt").read_bytes()).hexdigest(), digest)
        self.assertEqual(json.loads((output / "run_status.json").read_text())["status"], "failed")

    def test_best_checkpoint_maximizes_validation_iou_instead_of_minimizing_loss(self):
        cfg = replace(self.fixture(), validation_fraction=0.34, max_updates=2)
        scores = [dict(loss=0.2, optical_loss=0.2, hard_feature_iou=0.8, samples=1),
                  dict(loss=0.1, optical_loss=0.1, hard_feature_iou=0.7, samples=1)]
        with patch("ilt_flowdps.training.sft._validate", side_effect=scores):
            output = train(cfg, proxy_override=ToyProxy())
        best = torch.load(output / "best.pt", weights_only=True)
        latest = torch.load(output / "latest.pt", weights_only=True)
        self.assertEqual(best["step"], 1)
        self.assertEqual(latest["step"], 2)
        self.assertEqual(best["best_score"], 0.8)
        self.assertEqual(best["selection_metric"], "validation_hard_feature_iou")


if __name__ == "__main__":
    unittest.main()
