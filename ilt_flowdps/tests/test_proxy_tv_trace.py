"""CPU checks for per-step masks, geometry, timing, and shared validation selection."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
import csv
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

import numpy as np
from PIL import Image
import torch

from ilt_flowdps.benchmark.trace_proxy_tv import main, mean_curve, prepare, run_trace
from ilt_flowdps.data.validation import select_validation_targets, sha256
from ilt_flowdps.physics.pixel_ilt import optimize_mask
from ilt_flowdps.training.proxy_tv import proxy_tv_config


class Proxy(torch.nn.Module):
    config = SimpleNamespace(resist_threshold=0.3357889756677475)
    threshold = config.resist_threshold
    pixel_size_nm = 1.0
    num_orders = 8
    hybrid = SimpleNamespace(kernel_model=SimpleNamespace(base=None))

    def forward(self, mask):
        return (1 - mask) * 0.85107421875


class ProxyTVTraceTests(unittest.TestCase):
    def fixture(self):
        root = Path("work/proxy_tv_trace_cpu_tests") / uuid.uuid4().hex
        run, targets, weights = root / "source-run", root / "targets", root / "weights"
        for path in (run, targets, weights):
            path.mkdir(parents=True)
        for index in range(1, 6):
            image = np.full((32, 32), 255, dtype=np.uint8)
            image[8:24, 12:20] = 0
            Image.fromarray(image).save(targets / f"layout_{index:05d}.png")
        proxy = weights / "proxy.pt"
        torch.save({}, proxy)
        record = dict(config=dict(pairing="number", image_size=32, seed=42),
                      contract=dict(train_ids=["1", "3", "5"], validation_ids=["4", "2"],
                                    optics=dict(checkpoint_sha256=sha256(proxy),
                                                actual_basis={"test": 1}, expected_basis={"test": 1})))
        (run / "run_config.json").write_text(json.dumps(record))
        return SimpleNamespace(sft_run_dir=run, target_dir=targets, proxy_checkpoint=proxy,
                               device="cpu", max_samples=0, max_iterations=23, tv_weight=0.01,
                               binary_weight=0.001, area_weight=0.08, output=root / "output",
                               save_images=True, allow_proxy_basis_mismatch=True)

    def test_checkpoints_are_10_20_and_final_with_synchronized_cumulative_times(self):
        target = torch.zeros(16, 16)
        target[4:12, 6:10] = 1
        cfg = replace(proxy_tv_config(23), mask_filter_sigma_px=1.0)
        callback = []
        with patch("ilt_flowdps.physics.pixel_ilt.perf_counter", side_effect=[0.0, 1.2, 2.5, 3.1]):
            mask, history, timing = optimize_mask(
                Proxy(), target, cfg, "tv", cfg.tv_weight, label="cpu", on_step=None,
                show_progress=False, record_every=10, on_record=callback.append)
        self.assertEqual([row["step"] for row in history], [10, 20, 23])
        self.assertEqual([row["elapsed_seconds"] for row in history], [1.2, 2.5, 3.1])
        for row, interval in zip(history, [1.2, 1.3, 0.6]):
            self.assertAlmostEqual(row["interval_seconds"], interval)
        self.assertEqual(timing["steps"], 23)
        self.assertEqual(timing["elapsed_seconds"], 3.1)
        self.assertEqual(callback, history)
        self.assertTrue(torch.isfinite(mask).all())
        # Recording does not change the optimization trajectory.
        _, original, _ = optimize_mask(Proxy(), target, cfg, "tv", cfg.tv_weight,
                                       label="cpu", on_step=None, show_progress=False)
        self.assertEqual(history[-1]["loss"], original[-1]["loss"])
        self.assertEqual(history[-1]["iou"], original[-1]["iou"])
        self.assertNotIn("elapsed_seconds", original[-1])

    def test_preflight_uses_the_shared_saved_subset_without_rf_weights_or_gpu(self):
        args = self.fixture()
        cfg, targets, plan = prepare(args)
        record = json.loads((args.sft_run_dir / "run_config.json").read_text())
        expected, _ = select_validation_targets(record, args.target_dir, 0)
        self.assertEqual(plan["samples"], expected)
        self.assertEqual([row["sample_id"] for row in plan["samples"]], ["4", "2"])
        self.assertFalse(cfg.early_stop)
        argv = ["--sft-run-dir", str(args.sft_run_dir), "--target-dir", str(args.target_dir),
                "--proxy-checkpoint", str(args.proxy_checkpoint)]
        with patch("ilt_flowdps.benchmark.trace_proxy_tv.load_optics") as optics, \
                patch("ilt_flowdps.benchmark.trace_proxy_tv.evaluation_device") as runtime, \
                redirect_stdout(io.StringIO()):
            main(argv)
        optics.assert_not_called()
        runtime.assert_not_called()

    def test_trace_writes_current_and_average_curves_with_no_early_stop(self):
        args = self.fixture()
        cfg, targets, plan = prepare(args)
        with patch("ilt_flowdps.benchmark.trace_proxy_tv.load_optics", return_value={"proxy": Proxy()}), \
                patch("hopkins_surrogate.checkpoint.kernel_fingerprint", return_value={"test": 1}), \
                redirect_stdout(io.StringIO()):
            run_trace(args, cfg, targets, plan)
        with (args.output / "curve.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row["sample_id"] for row in rows], ["4"] * 23 + ["2"] * 23)
        self.assertEqual([int(row["step"]) for row in rows], list(range(1, 24)) * 2)
        for start in (0, 23):
            times = [float(row["elapsed_seconds"]) for row in rows[start:start+23]]
            self.assertEqual(times, sorted(times))
        with (args.output / "mean_curve.csv").open() as stream:
            average = list(csv.DictReader(stream))
        self.assertEqual([int(row["samples"]) for row in average], [2] * 23)
        self.assertTrue(all("mean_relative_perimeter_density" in row for row in average))
        self.assertTrue((args.output / "samples/4/steps/step_000001/mask.png").exists())
        self.assertTrue((args.output / "samples/2/steps/step_000023/mask.png").exists())
        self.assertTrue(all(float(row["optimization_seconds"]) <= float(row["elapsed_seconds"]) for row in rows))
        with (args.output / "summary.csv").open() as stream:
            summary = list(csv.DictReader(stream))
        self.assertTrue(all(int(row["steps"]) == 23 and int(row["rf_evaluations"]) == 0 for row in summary))
        self.assertTrue((args.output / "samples/4/best_recorded/mask.png").exists())
        self.assertEqual(json.loads((args.output / "run_status.json").read_text())["status"], "complete")

    def test_failure_preserves_already_recorded_points(self):
        args = self.fixture()
        cfg, targets, plan = prepare(args)

        def fail_after_record(*params, **kwargs):
            if kwargs.get("on_snapshot"):
                kwargs["on_snapshot"](dict(step=1, iou=0.5, best_iou=0.5, optimization_seconds=1.0,
                                           elapsed_seconds=1.0, interval_seconds=1.0),
                                        torch.zeros(32, 32), torch.zeros(32, 32))
                raise RuntimeError("test interruption")
            return None  # Warmup is intentionally empty in this failure fixture.

        with patch("ilt_flowdps.benchmark.trace_proxy_tv.load_optics", return_value={"proxy": Proxy()}), \
                patch("hopkins_surrogate.checkpoint.kernel_fingerprint", return_value={"test": 1}), \
                patch("ilt_flowdps.benchmark.trace_proxy_tv.optimize_mask", side_effect=fail_after_record), \
                redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "test interruption"):
                run_trace(args, cfg, targets, plan)
        self.assertTrue((args.output / "curve.csv").exists())
        status = json.loads((args.output / "run_status.json").read_text())
        self.assertEqual(status["status"], "failed")
        self.assertEqual(status["recorded_points"], 1)

    def test_save_interval_keeps_all_metrics_and_always_saves_final_mask(self):
        for interval, expected in ((5, [5, 10, 12]), (99, [12])):
            args = self.fixture()
            args.max_iterations, args.max_samples = 12, 1
            args.save_every, args.save_images = interval, False
            cfg, targets, plan = prepare(args)
            self.assertEqual(plan["mask_save_every"], interval)
            with patch("ilt_flowdps.benchmark.trace_proxy_tv.load_optics", return_value={"proxy": Proxy()}), \
                    patch("hopkins_surrogate.checkpoint.kernel_fingerprint", return_value={"test": 1}), \
                    redirect_stdout(io.StringIO()):
                run_trace(args, cfg, targets, plan)
            with (args.output / "curve.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([int(row["step"]) for row in rows], list(range(1, 13)))
            self.assertEqual([int(row["step"]) for row in rows if row["mask_saved"] == "True"], expected)
            self.assertTrue(all("relative_perimeter_density" in row for row in rows))
            self.assertTrue(all(not row["mask_path"] for row in rows if row["mask_saved"] == "False"))
            masks = sorted((args.output / "samples/4/steps").glob("*/mask.png"))
            self.assertEqual([int(path.parent.name.split("_")[1]) for path in masks], expected)
            self.assertFalse(any((args.output / "samples/4/steps").glob("*/proxy_printed.png")))

    def test_zero_save_interval_is_rejected_before_preflight(self):
        with patch("ilt_flowdps.benchmark.trace_proxy_tv.prepare") as preflight, \
                redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(["--sft-run-dir", "unused", "--save-every", "0"])
        preflight.assert_not_called()


if __name__ == "__main__":
    unittest.main()
