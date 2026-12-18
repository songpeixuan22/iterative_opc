"""CPU regressions for per-step soft-mask stopping."""

from dataclasses import replace
import unittest
from unittest.mock import patch

import torch
from ilt.config import OptimizationConfig

from ilt_flowdps.physics.pixel_ilt import RelativeUpdateConfig, _relative_update, optimize_mask


class RelativeUpdateTests(unittest.TestCase):
    def run_optimizer(self, *, enabled=True, tolerance=1e-4, min_steps=7, patience=2):
        # Zero learning rate makes convergence exact. The old history-based
        # criterion cannot fire in this short run; logging is intentionally sparse.
        cfg = replace(OptimizationConfig(), iterations=12, early_stop=enabled,
                      learning_rate=0.0, minimum_learning_rate=0.0, log_every=10,
                      mask_beta_start=1.8, mask_beta_end=1.8,
                      border_margin_px=0, mask_filter_sigma_px=1.0)

        class Imaging:
            config = type("Config", (), {"resist_threshold": 0.3357889756677475})()

            def __call__(self, mask):
                return (1.0 - mask) * 0.85107421875

        target = torch.zeros(16, 16)
        target[4:12, 6:10] = 1.0
        return optimize_mask(
            Imaging(), target, cfg, "tv", 0.01, label="cpu-stop", on_step=None,
            show_progress=False,
            relative_update=RelativeUpdateConfig(tolerance, patience, min_steps))

    def test_ratio_definition_zero_denominator_and_nonfinite_rejection(self):
        previous = torch.tensor([3.0, 4.0])
        self.assertAlmostEqual(_relative_update(previous * 1.1, previous), 0.1, places=6)
        self.assertEqual(_relative_update(torch.zeros(2), torch.zeros(2)), 0)
        self.assertTrue(torch.isfinite(torch.tensor(_relative_update(torch.ones(2), torch.zeros(2)))))
        with self.assertRaises(FloatingPointError):
            _relative_update(torch.tensor([float("nan")]), torch.ones(1))

    def test_patience_counts_steps_and_stop_step_is_validated_off_log_schedule(self):
        mask, history, timing = self.run_optimizer()
        self.assertEqual(timing["steps"], 8)
        self.assertEqual([row["step"] for row in history], [1, 8])
        self.assertEqual(history[-1]["relative_update_hits"], 2)
        self.assertEqual(history[-1]["relative_update"], 0)
        self.assertIn("soft-mask relative update", timing["stop_reason"])
        self.assertTrue(torch.isfinite(mask).all())

    def test_beta_hardening_gate_and_counter_reset(self):
        # hardening=round(12*0.3)=4: only steps 5 onward are eligible.
        _, _, timing = self.run_optimizer(min_steps=0)
        self.assertEqual(timing["steps"], 6)
        ratios = [0.0] * 7 + [0.5] + [0.0] * 4
        with patch("ilt_flowdps.physics.pixel_ilt._relative_update", side_effect=ratios):
            _, _, timing = self.run_optimizer()
        self.assertEqual(timing["steps"], 10)

    def test_zero_tolerance_and_no_early_stop_preserve_full_run(self):
        for options in (dict(tolerance=0), dict(enabled=False)):
            _, history, timing = self.run_optimizer(**options)
            self.assertEqual(timing["steps"], 12)
            self.assertIsNone(history[-1]["relative_update"])
            self.assertEqual(timing["stop_reason"], "maximum iterations reached")

    def test_defaults_and_invalid_relative_update_settings(self):
        self.assertEqual(RelativeUpdateConfig(), RelativeUpdateConfig(1e-4, 10, 350))
        for kwargs in (dict(tolerance=float("nan")), dict(tolerance=-1),
                       dict(patience=0), dict(min_steps=-1)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RelativeUpdateConfig(**kwargs)


if __name__ == "__main__":
    unittest.main()
