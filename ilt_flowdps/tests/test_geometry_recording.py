"""CPU invariants for geometry, aligned cohorts and diagnostic-free timers."""

from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
from scipy import ndimage
import torch

from ilt_flowdps.data.validation import selection_manifest
from ilt_flowdps.physics.geometry import GeometryEvaluator, disk, measure
from ilt_flowdps.physics.pixel_ilt import optimize_mask
from ilt_flowdps.training.proxy_tv import proxy_tv_config


class GeometryRecordingTests(unittest.TestCase):
    def test_distance_morphology_matches_disk_reference_in_valid_interior(self):
        random = np.random.default_rng(42)
        mask = ndimage.gaussian_filter(random.random((80, 90)), 2) > 0.49
        actual = measure(mask)
        core = (slice(10, -10), slice(10, -10))
        opened = ndimage.binary_opening(mask, structure=disk(5))
        closed = ndimage.binary_closing(mask, structure=disk(5))
        expected_open = (mask[core] & ~opened[core]).sum() / mask[core].sum() * 100
        expected_close = (~mask[core] & closed[core]).sum() / (~mask[core]).sum() * 100
        self.assertAlmostEqual(actual["opening_residual_r5nm_pct"], expected_open)
        self.assertAlmostEqual(actual["closing_residual_r5nm_pct"], expected_close)

    def test_empty_and_full_geometry_are_marked_invalid(self):
        target = np.zeros((32, 32), dtype=bool)
        target[8:24, 12:20] = True
        evaluator = GeometryEvaluator(target)
        for value in (False, True):
            result = evaluator(np.full((32, 32), value))
            self.assertFalse(result["geometry_valid"])
            self.assertIsNone(result["relative_perimeter_density"])
            self.assertIsNone(result["opening_residual_r5nm_pct"])

    def test_manifest_rejects_training_overlap_and_is_budget_independent(self):
        record = dict(contract=dict(train_ids=["1"], validation_ids=["3", "2"]))
        samples = [dict(sample_id="3", target_sha256="abc", noise_seed=42)]
        self.assertEqual(selection_manifest(record, samples), selection_manifest(record, samples))
        with self.assertRaises(ValueError):
            selection_manifest(record, [dict(sample_id="1")])

    def test_snapshot_time_excludes_callback_and_keeps_optimizer_trajectory(self):
        class Proxy:
            config = type("Config", (), {"resist_threshold": 0.5})()

            def __call__(self, mask):
                return 1 - mask

        target = torch.zeros(32, 32)
        target[8:24, 12:20] = 1
        cfg = replace(proxy_tv_config(2), mask_filter_sigma_px=1)
        records = []
        # start; step1 timestamp; callback start/end; step2 timestamp; callback start/end; total
        with patch("ilt_flowdps.physics.pixel_ilt.perf_counter", side_effect=[0., 1., 1., 11., 12., 12., 22., 22.]):
            mask, history, timing = optimize_mask(Proxy(), target, cfg, "tv", .01, label="cpu",
                on_step=None, show_progress=False, record_every=1,
                on_snapshot=lambda row, hard, printed: records.append((row, hard.clone())))
        self.assertEqual([row["optimization_seconds"] for row, _ in records], [1., 2.])
        self.assertEqual(timing["diagnostic_seconds"], 20.)
        self.assertEqual(timing["total_wall_seconds"], 22.)
        other, other_history, _ = optimize_mask(Proxy(), target, cfg, "tv", .01, label="cpu",
                                               on_step=None, show_progress=False, record_every=1)
        torch.testing.assert_close(mask, other, rtol=0, atol=0)
        self.assertEqual([r["iou"] for r in history], [r["iou"] for r in other_history])


if __name__ == "__main__":
    unittest.main()
