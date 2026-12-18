"""CPU checks for the deployed RF + per-NFE Adam path."""

from dataclasses import replace
from unittest.mock import patch
import unittest

import torch
from ilt.optimization.parameterization import FilteredMask

from ilt_flowdps.benchmark.validation_config import ValidationConfig, sample_sft_mask
from ilt_flowdps.physics.pixel_ilt import optimize_mask
from ilt_flowdps.sampling.proxy_tv import proxy_tv_config, refine_proxy_tv


class Proxy(torch.nn.Module):
    config = type("Config", (), {"resist_threshold": 0.3357889756677475})()

    def __init__(self):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(0.85107421875), requires_grad=False)

    def forward(self, mask):
        return self.gain * (1 - mask)


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.target = torch.zeros(16, 16)
        self.target[4:12, 5:11] = 1
        self.proxy = Proxy()

    def test_portable_recording_matches_training_inference_at_multiple_budgets(self):
        from ilt_flowdps.training.sft import SFTConfig, sample_sft_mask as training_sample

        noise = torch.randn((1, 1, 16, 16), generator=torch.Generator().manual_seed(42))
        prior = lambda state, time: state * .01 + .02
        for nfe in (2, 4, 15):
            cfg = ValidationConfig(device="cpu", image_size=16, flow_steps=nfe, inner_steps=3)
            original, _ = sample_sft_mask(prior, self.proxy, self.target, noise, cfg)
            endpoints = []
            recorded, _ = sample_sft_mask(prior, self.proxy, self.target, noise, cfg,
                                          on_endpoint=lambda mask, time: endpoints.append(time))
            train_cfg = SFTConfig(device="cpu", image_size=16, flow_steps=nfe,
                                  inner_steps=3, inner_solver="proxy-tv")
            reference, _ = training_sample(prior, self.proxy, self.target, noise, train_cfg)
            torch.testing.assert_close(original, reference, rtol=0, atol=0)
            torch.testing.assert_close(recorded, reference, rtol=0, atol=0)
            self.assertEqual(len(endpoints), nfe)
            self.assertFalse(recorded.requires_grad)

    def test_functional_adam_matches_pixelilt_with_the_same_initial_logits(self):
        cfg = replace(proxy_tv_config(5), mask_filter_sigma_px=0.8, log_every=1,
                      mask_beta_end=1.8, resist_beta_end=8.0)
        seed = torch.full_like(self.target, 0.49)
        seed_model = FilteredMask(self.target, cfg.mask_filter_sigma_px, 0)
        with torch.no_grad():
            seed_model.logits.copy_(torch.logit(seed) / cfg.mask_beta_start)
        with patch("ilt_flowdps.physics.pixel_ilt.FilteredMask", return_value=seed_model):
            hard, history, timing = optimize_mask(
                self.proxy, self.target, cfg, "tv", cfg.tv_weight,
                label="cpu", on_step=None, show_progress=False)
        actual, loss, info = refine_proxy_tv(seed, self.proxy, self.target, cfg)
        self.assertGreater(info["best_step"], 0)
        self.assertEqual(info["best_step"], timing["best_step"])
        torch.testing.assert_close((actual >= 0.5).float(), hard, rtol=0, atol=0)
        for left, right in zip(info["history"], history):
            self.assertAlmostEqual(left["loss"], right["loss"], places=6)
            self.assertEqual(left["iou"], right["iou"])
        self.assertFalse(actual.requires_grad)
        self.assertFalse(loss.requires_grad)
        self.assertIsNone(self.proxy.gain.grad)

    def test_every_nfe_refines_clean_endpoint_then_recombines_noise(self):
        calls = []

        class Prior:
            def __call__(self, state, time):
                self_test.assertFalse(torch.is_grad_enabled())
                calls.append((state.clone(), float(time[0])))
                return state * 0.05 + 0.1

        def refine(mask, proxy, target, cfg):
            self.assertEqual(cfg.iterations, 10)
            return mask * 0.9 + 0.02, mask.new_tensor(0.), dict(steps=10, best_step=1)

        self_test = self
        config = ValidationConfig(flow_steps=3, inner_steps=10)
        noise = torch.randn(1, 1, 16, 16, generator=torch.Generator().manual_seed(7))
        with patch("ilt_flowdps.sampling.proxy_tv.refine_proxy_tv", side_effect=refine) as refiner:
            actual, _ = sample_sft_mask(Prior(), self.proxy, self.target, noise, config)
        self.assertEqual(len(calls), 3)
        self.assertEqual(refiner.call_count, 3)
        expected = noise.clone()
        for step, (state, time) in enumerate(calls):
            torch.testing.assert_close(state, expected, rtol=0, atol=0)
            self.assertAlmostEqual(time, step / 3, places=6)
            # The network receives an FP32 time tensor, while bridge weights
            # use the sampler's Python schedule, as in the original rollout.
            time = step * (1 / 3)
            velocity = state * 0.05 + 0.1
            clean = state + (1 - time) * velocity
            endpoint = (1 - (clean[0, 0] + 1) * 0.5).clamp(0, 1)
            endpoint = endpoint * 0.9 + 0.02
            next_time = (step + 1) * (1 / 3)
            expected = next_time * (1 - 2 * endpoint)[None, None] + (1 - next_time) * (state - time * velocity)
        torch.testing.assert_close(actual, (1 - (expected[0, 0] + 1) * 0.5).clamp(0, 1), rtol=1e-6, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
