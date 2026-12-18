"""CPU properties of signed spatial-gradient matching on soft prints."""

from dataclasses import replace
import unittest
from unittest.mock import patch

import torch

from ilt_flowdps.training.losses import printed_gradient_loss
from ilt_flowdps.training.sft import SFTConfig, sample_loss


class PrintedGradientTests(unittest.TestCase):
    def test_matches_edges_ignores_constant_offsets_and_preserves_edge_sign(self):
        target = torch.tensor([[0., 1.], [0., 1.]])
        self.assertEqual(float(printed_gradient_loss(target, target)), 0.)
        self.assertEqual(float(printed_gradient_loss(target + 0.25, target)), 0.)
        # Opposite edge directions must not match despite equal magnitudes.
        self.assertEqual(float(printed_gradient_loss(1 - target, target)), 2.)

    def test_valid_neighbors_without_periodic_wrap_and_finite_derivatives(self):
        printed = torch.tensor([[0., 0., 1.], [0., 0., 1.]], dtype=torch.double,
                               requires_grad=True)
        target = torch.zeros_like(printed)
        self.assertEqual(float(printed_gradient_loss(printed, target).detach()), 0.25)
        self.assertTrue(torch.autograd.gradcheck(
            lambda value: printed_gradient_loss(value, target), (printed,), fast_mode=True))
        printed_gradient_loss(printed, target).backward()
        self.assertTrue(torch.isfinite(printed.grad).all())
        self.assertGreater(float(printed.grad.abs().sum()), 0.)

    def test_weight_validation_and_input_shapes(self):
        cfg = SFTConfig(mask_dir="m", target_dir="t")
        for value in (-0.1, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "printed_gradient_weight"):
                replace(cfg, printed_gradient_weight=value).validate(training=False)
        for printed, target in ((torch.zeros(1, 2), torch.zeros(1, 2)),
                                (torch.zeros(2, 2), torch.zeros(2, 3)),
                                (torch.zeros(1, 2, 2), torch.zeros(1, 2, 2))):
            with self.assertRaises(ValueError):
                printed_gradient_loss(printed, target)

    def test_zero_weight_keeps_original_loss_and_skips_gradient_computation(self):
        class Proxy(torch.nn.Module):
            config = type("Config", (), {"resist_threshold": 0.5})()

            def forward(self, mask):
                return 1 - mask

        target = torch.zeros(4, 4)
        target[1:3, 1:3] = 1
        mask = torch.full_like(target, 0.4, requires_grad=True)
        cfg = SFTConfig(teacher_weight=0.1)
        with patch("ilt_flowdps.training.sft.sample_sft_mask", return_value=(mask, [])), \
                patch("ilt_flowdps.training.sft.printed_gradient_loss") as gradient:
            loss, parts, _ = sample_loss(None, Proxy(), target, 1 - 2 * target,
                                         torch.empty(0), cfg, training=True)
        gradient.assert_not_called()
        self.assertEqual(parts["printed_gradient_loss"], 0.)
        self.assertAlmostEqual(float(loss.detach()),
                               parts["optical_loss"] + 0.1 * parts["teacher_loss"], places=6)


if __name__ == "__main__":
    unittest.main()
