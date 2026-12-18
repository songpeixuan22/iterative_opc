"""CPU checks for functional Adam and final/late-TV SFT supervision."""

from dataclasses import replace
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from hopkins.resist import soft_resist
from ilt.optimization.losses import boundary_weight_map

from ilt_flowdps.physics.pixel_ilt import optimize_mask
from ilt_flowdps.training.budget import InferenceBudget
from ilt_flowdps.training.losses import printed_gradient_loss
from ilt_flowdps.training.proxy_tv import proxy_tv_config, refine_proxy_tv
from ilt_flowdps.training.sft import SFTConfig, sample_loss


class Proxy(torch.nn.Module):
    config = type("Config", (), {"resist_threshold": 0.3357889756677475})()

    def __init__(self):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(0.85107421875), requires_grad=False)

    def forward(self, mask):
        return self.gain * (1.0 - mask)


class Prior(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.05))

    def forward(self, state, time):
        return self.weight * state + 0.1


class SFTProxyTVTests(unittest.TestCase):
    def setUp(self):
        self.proxy = Proxy()
        self.target = torch.zeros(16, 16)
        self.target[4:12, 5:11] = 1
        self.teacher = 1 - 2 * self.target
        self.noise = torch.randn(1, 1, 16, 16, generator=torch.Generator().manual_seed(3)) * 0.1

    def test_functional_adam_matches_standalone_pixel_tv(self):
        cfg = replace(proxy_tv_config(5), mask_filter_sigma_px=0.8, log_every=1,
                      mask_beta_end=1.8, resist_beta_end=8.0)
        seed = torch.full_like(self.target, 0.49)
        reference, history, timing = optimize_mask(
            self.proxy, self.target, cfg, "tv", cfg.tv_weight, initial_mask=seed,
            return_soft=True, label="cpu", on_step=None, show_progress=False)
        for training in (False, True):
            actual, _, info = refine_proxy_tv(seed, self.proxy, self.target, cfg,
                                              differentiable=training)
            self.assertGreater(info["best_step"], 0)
            self.assertEqual(info["best_step"], timing["best_step"])
            torch.testing.assert_close(actual, reference, rtol=2e-5, atol=2e-6)
            for left, right in zip(info["history"], history):
                self.assertAlmostEqual(left["loss"], right["loss"], places=6)
                self.assertEqual(left["iou"], right["iou"])

    def test_adam_gradient_matches_finite_difference_and_zero_gradient_is_finite(self):
        cfg = replace(proxy_tv_config(3), mask_filter_sigma_px=0.8,
                      mask_beta_end=1.8, resist_beta_end=8.0)

        def value(seed, differentiable):
            mask, _, info = refine_proxy_tv(seed.expand_as(self.target), self.proxy,
                                            self.target, cfg, differentiable=differentiable)
            self.assertGreater(info["best_step"], 0)
            return mask.square().mean()

        # Stay away from hard-IoU candidate-selection boundaries. The gradient
        # is for the selected branch, not for a discrete change of candidate.
        seed = torch.tensor(0.47, requires_grad=True)
        value(seed, True).backward()
        numerical = (value(seed.detach() + 0.0001, False)
                     - value(seed.detach() - 0.0001, False)) / 0.0002
        torch.testing.assert_close(seed.grad, numerical, rtol=0.03, atol=2e-4)
        self.assertIsNone(self.proxy.gain.grad)
        # A constant optical model plus zero penalties gives exactly zero Adam
        # moments. Backpropagation through sqrt and norm must remain finite.
        class ConstantProxy(Proxy):
            def forward(self, mask):
                return mask * 0 + 1

        x = torch.full_like(self.target, 0.4, requires_grad=True)
        zero_cfg = replace(cfg, tv_weight=0, binary_weight=0, area_weight=0)
        mask, _, _ = refine_proxy_tv(x, ConstantProxy(), self.target, zero_cfg, differentiable=True)
        mask.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_both_modes_backpropagate_through_real_adam_and_checkpointing(self):
        for mode in ("final", "late-tv"):
            prior = Prior()
            cfg = SFTConfig(flow_steps=4, inner_steps=2, inner_solver="proxy-tv",
                            supervision_mode=mode, teacher_weight=0.1,
                            printed_gradient_weight=0.3, checkpoint_prior=True)
            loss, parts, output = sample_loss(prior, self.proxy, self.target, self.teacher,
                                              self.noise, cfg, training=True)
            loss.backward()
            self.assertTrue(torch.isfinite(prior.weight.grad))
            self.assertNotEqual(float(prior.weight.grad), 0)
            self.assertIsNone(self.proxy.gain.grad)
            with torch.no_grad():
                other, _, other_mask = sample_loss(prior, self.proxy, self.target, self.teacher,
                                                   self.noise, cfg, training=False)
            torch.testing.assert_close(loss, other, rtol=1e-5, atol=1e-7)
            torch.testing.assert_close(output, other_mask, rtol=1e-5, atol=1e-7)
            self.assertGreater(parts["printed_gradient_loss"], 0)
            self.assertAlmostEqual(float(loss), parts["optical_loss"] + 0.1 * parts["teacher_loss"]
                                   + 0.3 * parts["printed_gradient_loss"], places=6)

    def test_late_supervision_uses_refined_endpoints_and_averages_seven_steps(self):
        endpoints = []

        def refine(mask, imaging, target, cfg, *, differentiable):
            # Record the output of the TV block, not the noisy bridge state.
            result = mask * 0.9 + 0.02
            endpoints.append(result)
            return result, mask.new_tensor(0.0), dict(steps=cfg.iterations)

        cfg = SFTConfig(flow_steps=15, inner_steps=10, inner_solver="proxy-tv",
                        supervision_mode="late-tv", teacher_weight=0.1, printed_gradient_weight=0.3)
        with patch("ilt_flowdps.training.proxy_tv.refine_proxy_tv", side_effect=refine):
            loss, parts, _ = sample_loss(Prior(), self.proxy, self.target, self.teacher,
                                         self.noise, cfg, training=True)
        self.assertEqual(len(endpoints), 15)
        chosen = endpoints[8:]  # RF t=8/15 through 14/15, not next_time=8/15.
        self.assertEqual(len(chosen), 7)
        weights = boundary_weight_map(self.target, 3.0, 8)
        optical = torch.stack([(weights * (soft_resist(self.proxy(mask),
                     self.proxy.config.resist_threshold, 40) - self.target).square()).mean()
                     for mask in chosen]).mean()
        teacher = torch.stack([(mask - self.target).square().mean() for mask in chosen]).mean()
        gradient = torch.stack([printed_gradient_loss(
            soft_resist(self.proxy(mask), self.proxy.config.resist_threshold, 40), self.target)
            for mask in chosen]).mean()
        torch.testing.assert_close(loss, optical + 0.1 * teacher + 0.3 * gradient)
        self.assertAlmostEqual(parts["optical_loss"], float(optical), places=7)
        self.assertAlmostEqual(parts["printed_gradient_loss"], float(gradient), places=7)

    def test_solver_mode_validation_and_example_budget(self):
        cfg = SFTConfig(mask_dir="m", target_dir="t", output_dir="o", flow_steps=15,
                        inner_solver="proxy-tv", inner_steps=10,
                        inference_budget=InferenceBudget(max_nfe=15, max_optical_updates=150))
        cfg.validate(training=True)
        for options in (dict(supervision_mode="unknown"), dict(inner_solver="unknown"),
                        dict(inner_solver="flowdps", supervision_mode="late-tv"),
                        dict(supervision_mode="late-tv", flow_steps=1),
                        dict(supervision_start_time=float("nan"))):
            with self.assertRaises(ValueError):
                replace(cfg, **options).validate(training=True)
        example = json.loads(Path("ilt_flowdps/configs/sft.example.json").read_text())
        self.assertEqual((example["flow_steps"], example["inner_steps"], example["inner_solver"]),
                         (15, 10, "proxy-tv"))

    def test_actual_fifteen_nfe_ten_adam_steps_has_finite_rf_gradient(self):
        prior = Prior()
        cfg = SFTConfig(flow_steps=15, inner_steps=10, inner_solver="proxy-tv",
                        supervision_mode="late-tv", teacher_weight=0.1, checkpoint_prior=True)
        with patch("ilt_flowdps.training.proxy_tv.refine_proxy_tv", wraps=refine_proxy_tv) as refine:
            loss, _, _ = sample_loss(prior, self.proxy, self.target, self.teacher,
                                      self.noise, cfg, training=True)
            self.assertEqual(refine.call_count, 15)
            self.assertEqual(sum(call.args[3].iterations for call in refine.call_args_list), 150)
            loss.backward()
        self.assertTrue(torch.isfinite(prior.weight.grad))
        self.assertNotEqual(float(prior.weight.grad), 0)


if __name__ == "__main__":
    unittest.main()
