"""CPU checks for frozen validation IDs, noise seeds, and paired evaluation."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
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

from ilt_flowdps.benchmark.compare_sft import main, prepare, run_comparison, sha256
from ilt_flowdps.physics.pixel_ilt import optimize_mask
from ilt_flowdps.benchmark.report import write_csv, write_json
from ilt_flowdps.benchmark.trace_proxy_tv import prepare as prepare_tv_trace
from ilt_flowdps.training.sft import SFTConfig, sample_sft_mask
from ilt_flowdps.training.proxy_tv import proxy_tv_config, refine_proxy_tv


class Proxy(torch.nn.Module):
    config = SimpleNamespace(resist_threshold=0.3357889756677475)
    threshold = config.resist_threshold
    pixel_size_nm = 1.0
    num_orders = 8
    hybrid = SimpleNamespace(kernel_model=SimpleNamespace(base=None))

    def forward(self, mask):
        return (1 - mask) * 0.85107421875


class Prior(torch.nn.Module):
    def forward(self, state, time):
        return state * 0.01


class CompareSFTTests(unittest.TestCase):
    def fixture(self):
        root = Path("work/sft_comparison_cpu_tests") / uuid.uuid4().hex
        run, targets = root / "sft", root / "targets"
        run.mkdir(parents=True)
        targets.mkdir()
        for number in range(1, 6):
            pixels = np.full((32, 32), 255, dtype=np.uint8)
            pixels[8:24, 12:20] = 0
            Image.fromarray(pixels).save(targets / f"layout_{number:05d}.png")
        weights = root / "weights"
        weights.mkdir()
        original, proxy = weights / "source.pt", weights / "proxy.pt"
        torch.save({}, original)
        torch.save({}, proxy)
        config = SFTConfig(mask_dir="unused-teacher", target_dir="cloud-targets", output_dir="cloud-run",
                           device="cpu", image_size=32, flow_steps=2, inner_steps=1, inner_solver="proxy-tv",
                           supervision_mode="late-tv")
        contract = dict(train_ids=["1", "3", "5"], validation_ids=["4", "2"],
                        proxy_tv=asdict(proxy_tv_config(1)), optics=dict(
                            checkpoint_sha256=sha256(proxy), actual_basis={"test": 1}, expected_basis={"test": 1}))
        record = dict(config=asdict(config), contract=contract, source_checkpoint=dict(sha256=sha256(original)))
        (run / "run_config.json").write_text(json.dumps(record))
        torch.save(dict(training_phase="sft_flowdps", training_contract=contract, step=5000), run / "best.pt")
        args = SimpleNamespace(sft_run_dir=run, original_checkpoint=original, sft_checkpoint=None,
                               proxy_checkpoint=proxy, target_dir=targets, device="cpu", max_samples=0,
                               output=root / "output", report_every=1, save_images=True,
                               allow_proxy_basis_mismatch=True, methods=["original", "sft", "proxy-tv"],
                               flow_steps=0, inner_steps=0, reuse_results_dir=None)
        return args

    def cache_fixture(self):
        args = self.fixture()
        _, plan, _, _ = prepare(args)
        cache = args.output.parent / "cached-run"
        cache.mkdir()
        plan.update(runtime=dict(torch=str(torch.__version__), dtype="float32", batch_size=1,
                                 cpu_threads=torch.get_num_threads(), idle_seconds=0, cooldown_seconds=0),
                    runtime_basis={"test": 1}, gpu=None, power=None)
        write_json(cache / "run_config.json", plan)
        rows = []
        for method in plan["methods"]:
            for sample in plan["samples"]:
                rows.append(dict(model=method, sample_id=sample["sample_id"],
                                 dataset_index=sample["dataset_index"],
                                 noise_seed=sample["noise_seed"] if method != "proxy-tv" else None,
                                 seconds=1.0, rf_evaluations=2 if method != "proxy-tv" else 0,
                                 optical_gradient_evaluations=2 if method != "proxy-tv" else 150,
                                 feature_iou=0.5, clear_iou=0.8))
        write_csv(cache / "per_sample.csv", rows)
        args.reuse_results_dir = cache
        return args

    def test_preflight_preserves_validation_order_and_full_dataset_noise_indices(self):
        args = self.fixture()
        config, plan, _, _ = prepare(args)
        self.assertEqual([sample["sample_id"] for sample in plan["samples"]], ["4", "2"])
        self.assertEqual([sample["dataset_index"] for sample in plan["samples"]], [3, 1])
        self.assertEqual([sample["noise_seed"] for sample in plan["samples"]], [1000045, 1000043])
        self.assertEqual(plan["sft_step"], 5000)
        self.assertEqual(plan["standalone_proxy_tv"]["config"]["iterations"], 150)
        self.assertFalse(plan["standalone_proxy_tv"]["config"]["early_stop"])
        args.max_samples = 1
        self.assertEqual(prepare(args)[1]["sample_count"], 1)
        self.assertEqual(config.flow_steps * config.inner_steps, 2)

    def test_check_only_never_loads_optics_or_enters_gpu_runtime(self):
        args = self.fixture()
        argv = ["--sft-run-dir", str(args.sft_run_dir), "--original-checkpoint", str(args.original_checkpoint),
                "--proxy-checkpoint", str(args.proxy_checkpoint), "--target-dir", str(args.target_dir)]
        with patch("ilt_flowdps.benchmark.compare_sft.load_optics") as optics, \
                patch("ilt_flowdps.benchmark.compare_sft.evaluation_device") as runtime, \
                redirect_stdout(io.StringIO()):
            main(argv)
        optics.assert_not_called()
        runtime.assert_not_called()

    def test_wrong_source_or_target_corpus_is_rejected(self):
        args = self.fixture()
        wrong = args.original_checkpoint.parent / "wrong.pt"
        torch.save({"wrong": 1}, wrong)
        args.original_checkpoint = wrong
        with self.assertRaisesRegex(ValueError, "training source"):
            prepare(args)
        args = self.fixture()
        Image.fromarray(np.full((32, 32), 255, dtype=np.uint8)).save(args.target_dir / "layout_00006.png")
        with self.assertRaisesRegex(ValueError, "target IDs"):
            prepare(args)

    def test_reuse_skips_all_computation_and_new_nfe_invalidates_only_rf_rows(self):
        args = self.cache_fixture()
        cfg, plan, targets, checkpoint = prepare(args)
        self.assertTrue(all(item["compute"] == 0 for item in plan["execution"].values()))
        with patch("ilt_flowdps.benchmark.compare_sft.load_optics") as optics, \
                patch("ilt_flowdps.benchmark.compare_sft.evaluation_device") as runtime, \
                redirect_stdout(io.StringIO()):
            run_comparison(args, cfg, plan, targets, checkpoint)
        optics.assert_not_called()
        runtime.assert_not_called()
        self.assertTrue(json.loads((args.output / "run_config.json").read_text())["cache_only"])
        args.flow_steps = 3
        cfg, plan, _, _ = prepare(args)
        self.assertEqual(cfg.flow_steps, 3)
        self.assertEqual(plan["training_flow_steps"], 2)
        self.assertEqual(plan["execution"]["original"], dict(reuse=0, compute=2))
        self.assertEqual(plan["execution"]["sft"], dict(reuse=0, compute=2))
        self.assertEqual(plan["execution"]["proxy-tv"], dict(reuse=2, compute=0))
        args.flow_steps = 1
        self.assertEqual(prepare(args)[0].flow_steps, 1)  # No late-TV training gate in inference.

    def test_reuse_rejects_changed_seed_and_works_with_legacy_two_method_run(self):
        args = self.cache_fixture()
        path = args.reuse_results_dir / "run_config.json"
        saved = json.loads(path.read_text())
        saved["samples"][0]["noise_seed"] += 1
        write_json(path, saved)
        with self.assertRaisesRegex(ValueError, "target/index/noise mismatch"):
            prepare(args)
        saved["samples"][0]["noise_seed"] -= 1
        saved.pop("standalone_proxy_tv")
        saved.pop("methods")
        write_json(path, saved)
        # RF rows from older two-method manifests remain usable; TV is not
        # reused without a saved standalone optimizer contract.
        plan = prepare(args)[1]
        self.assertEqual(plan["execution"]["original"]["reuse"], 2)
        self.assertEqual(plan["execution"]["proxy-tv"]["compute"], 2)

    def test_inner_steps_override_preserves_training_profile_and_invalidates_only_rf(self):
        args = self.cache_fixture()
        source = args.sft_run_dir / "run_config.json"
        record = json.loads(source.read_text())
        record["config"]["inference_budget"].update(max_nfe=2, max_optical_updates=2)
        write_json(source, record)
        saved = source.read_bytes()
        args.inner_steps = 3
        cfg, plan, _, _ = prepare(args)
        self.assertEqual((cfg.flow_steps, cfg.inner_steps), (2, 3))
        self.assertEqual(plan["training_inner_steps"], 1)
        self.assertEqual(plan["training_proxy_tv"]["iterations"], 1)
        self.assertEqual(plan["proxy_tv"]["iterations"], 3)
        self.assertEqual(plan["saved_inference_budget"]["max_optical_updates"], 2)
        self.assertIsNone(cfg.inference_budget.max_optical_updates)
        self.assertEqual([plan["execution"][name]["reuse"] for name in args.methods], [0, 0, 2])
        self.assertEqual(source.read_bytes(), saved)
        # Explicitly requesting the saved value is identical to the default;
        # older manifests without training_inner_steps remain reusable.
        args.inner_steps = 1
        plan = prepare(args)[1]
        self.assertEqual([plan["execution"][name]["reuse"] for name in args.methods], [2, 2, 2])
        args.inner_steps, args.flow_steps = 3, 4
        self.assertEqual(prepare(args)[0].flow_steps, 4)
        record["contract"]["proxy_tv"]["iterations"] = 99
        write_json(source, record)
        with self.assertRaisesRegex(ValueError, "training contract"):
            prepare(args)

    def test_negative_inner_steps_rejected_before_preflight(self):
        with patch("ilt_flowdps.benchmark.compare_sft.prepare") as preflight, \
                redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(["--sft-run-dir", "unused", "--inner-steps", "-1"])
        preflight.assert_not_called()

    def test_inner_steps_override_reaches_both_rf_solvers_and_records_actual_counts(self):
        args = self.cache_fixture()
        args.inner_steps = 3
        cfg, plan, targets, checkpoint = prepare(args)
        with patch("ilt_flowdps.benchmark.compare_sft.load_optics", return_value={"proxy": Proxy()}), \
                patch("hopkins_surrogate.checkpoint.kernel_fingerprint", return_value={"test": 1}), \
                patch("ilt_flowdps.benchmark.compare_sft.load_prior", side_effect=lambda *a: (Prior(), {})), \
                patch("ilt_flowdps.sampling.proxy_tv.refine_proxy_tv", wraps=refine_proxy_tv) as refiner, \
                patch("ilt_flowdps.benchmark.compare_sft.optimize_mask") as baseline, \
                redirect_stdout(io.StringIO()):
            run_comparison(args, cfg, plan, targets, checkpoint)
        self.assertEqual(refiner.call_count, 12)  # 2 models x (warmup + 2 targets) x 2 NFE.
        self.assertTrue(all(call.args[3].iterations == 3 for call in refiner.call_args_list))
        baseline.assert_not_called()  # Standalone TV reuses its unchanged 150-step results.
        summary = json.loads((args.output / "summary.json").read_text())
        self.assertEqual([row["optical_gradient_evaluations_per_sample"]
                          for row in summary["methods"]], [6, 6, 150])

    def test_changed_nfe_computes_only_rf_and_keeps_cached_tv_in_summary(self):
        args = self.cache_fixture()
        args.flow_steps = 3
        cfg, plan, targets, checkpoint = prepare(args)
        with patch("ilt_flowdps.benchmark.compare_sft.load_optics", return_value={"proxy": Proxy()}), \
                patch("hopkins_surrogate.checkpoint.kernel_fingerprint", return_value={"test": 1}), \
                patch("ilt_flowdps.benchmark.compare_sft.load_prior", side_effect=lambda *a: (Prior(), {})) as loader, \
                patch("ilt_flowdps.benchmark.compare_sft.optimize_mask") as optimizer, \
                redirect_stdout(io.StringIO()):
            run_comparison(args, cfg, plan, targets, checkpoint)
        self.assertEqual(loader.call_count, 2)
        optimizer.assert_not_called()
        summary = json.loads((args.output / "summary.json").read_text())
        self.assertEqual([r["reused_samples"] for r in summary["methods"]], [0, 0, 2])
        self.assertEqual([r["rf_evaluations_per_sample"] for r in summary["methods"]], [3, 3, 0])

    def test_runtime_basis_mismatch_rejects_mixed_cached_and_new_results(self):
        args = self.cache_fixture()
        args.flow_steps = 3
        cfg, plan, targets, checkpoint = prepare(args)
        with patch("ilt_flowdps.benchmark.compare_sft.load_optics", return_value={"proxy": Proxy()}), \
                patch("hopkins_surrogate.checkpoint.kernel_fingerprint", return_value={"test": 2}), \
                patch("ilt_flowdps.benchmark.compare_sft.load_prior") as loader:
            with self.assertRaisesRegex(ValueError, "runtime_basis"):
                run_comparison(args, cfg, plan, targets, checkpoint)
        loader.assert_not_called()

    def test_single_selected_method_does_not_load_or_run_other_methods(self):
        args = self.fixture()
        args.methods = ["sft"]
        args.save_images = False
        cfg, plan, targets, checkpoint = prepare(args)
        with patch("ilt_flowdps.benchmark.compare_sft.load_optics", return_value={"proxy": Proxy()}), \
                patch("hopkins_surrogate.checkpoint.kernel_fingerprint", return_value={"test": 1}), \
                patch("ilt_flowdps.benchmark.compare_sft.load_prior", return_value=(Prior(), {})) as loader, \
                patch("ilt_flowdps.benchmark.compare_sft.optimize_mask") as optimizer, \
                redirect_stdout(io.StringIO()):
            run_comparison(args, cfg, plan, targets, checkpoint)
        self.assertEqual(loader.call_count, 1)
        optimizer.assert_not_called()
        summary = json.loads((args.output / "summary.json").read_text())
        self.assertEqual([item["method"] for item in summary["methods"]], ["sft"])
        self.assertNotIn("mean_delta_iou", summary)
        self.assertTrue((args.output / "sft/4/mask.png").exists())
        self.assertTrue((args.output / "sft/4/steps/step_000001/mask.png").exists())
        self.assertFalse((args.output / "sft/4/steps/step_000001/proxy_printed.png").exists())

    def test_both_entry_points_select_identical_cohorts_for_each_sample_count(self):
        args = self.fixture()
        for count in (0, 1, 2, 10):
            args.max_samples = count
            _, flow_plan, _, _ = prepare(args)
            trace_args = SimpleNamespace(sft_run_dir=args.sft_run_dir, target_dir=args.target_dir,
                proxy_checkpoint=args.proxy_checkpoint, device="cpu", max_samples=count,
                max_iterations=150, tv_weight=.01, binary_weight=.001, area_weight=.08,
                allow_proxy_basis_mismatch=True)
            _, _, tv_plan = prepare_tv_trace(trace_args)
            self.assertEqual(flow_plan["samples"], tv_plan["samples"])
            self.assertEqual(flow_plan["sample_selection"], tv_plan["sample_selection"])

    def test_old_recording_protocol_is_not_reused_as_new_geometry_measurements(self):
        args = self.cache_fixture()
        path = args.reuse_results_dir / "run_config.json"
        old = json.loads(path.read_text())
        old.pop("recording_contract")
        write_json(path, old)
        plan = prepare(args)[1]
        self.assertTrue(all(item["reuse"] == 0 for item in plan["execution"].values()))

    def test_paired_run_reuses_noise_and_writes_equal_model_delta(self):
        args = self.fixture()
        config, plan, targets, checkpoint = prepare(args)
        noises = []

        def sample(model, proxy, target, noise, config, **kwargs):
            noises.append(noise.clone())
            return sample_sft_mask(model, proxy, target, noise, config, **kwargs)

        with patch("ilt_flowdps.benchmark.compare_sft.load_optics", return_value={"proxy": Proxy()}), \
                patch("hopkins_surrogate.checkpoint.kernel_fingerprint", return_value={"test": 1}), \
                patch("ilt_flowdps.benchmark.compare_sft.load_prior", side_effect=lambda *a: (Prior(), {})) as loader, \
                patch("ilt_flowdps.benchmark.compare_sft.optimize_mask", wraps=optimize_mask) as optimizer, \
                patch("ilt_flowdps.benchmark.compare_sft.sample_sft_mask", side_effect=sample), \
                redirect_stdout(io.StringIO()):
            run_comparison(args, config, plan, targets, checkpoint)
        self.assertEqual(len(noises), 6)  # Warmup plus two targets, for both models.
        self.assertEqual(loader.call_count, 2)  # No RF model is loaded for standalone TV.
        self.assertEqual([call.args[2].iterations for call in optimizer.call_args_list], [1, 150, 150])
        for call in optimizer.call_args_list:
            self.assertFalse(call.args[2].early_stop)
            self.assertNotIn("initial_mask", call.kwargs)  # Initialize from target, not RF/teacher.
        for left, right in zip(noises[:3], noises[3:]):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        summary = json.loads((args.output / "summary.json").read_text())
        self.assertEqual(summary["mean_delta_iou"], 0)
        self.assertEqual(summary["unchanged"], 2)
        self.assertEqual([row["method"] for row in summary["methods"]], ["original", "sft", "proxy-tv"])
        self.assertEqual(summary["methods"][-1]["rf_evaluations_per_sample"], 0)
        self.assertEqual(summary["methods"][-1]["optical_gradient_evaluations_per_sample"], 150)
        with (args.output / "per_sample.csv").open() as stream:
            baseline = [row for row in csv.DictReader(stream) if row["model"] == "proxy-tv"]
        self.assertEqual([row["sample_id"] for row in baseline], ["4", "2"])
        self.assertTrue(all(row["steps"] == "150" and row["noise_seed"] == "" for row in baseline))
        self.assertTrue(all(row["stop_reason"] == "maximum iterations reached" for row in baseline))
        self.assertTrue((args.output / "summary.csv").is_file())
        self.assertTrue((args.output / "original/4/mask.png").is_file())
        self.assertTrue((args.output / "sft/4/proxy_printed.png").is_file())
        self.assertTrue((args.output / "proxy-tv/4/mask.png").is_file())
        self.assertTrue((args.output / "sft/4/steps/step_000002/mask.png").is_file())
        self.assertTrue((args.output / "proxy-tv/4/steps/step_000150/mask.png").is_file())
        with (args.output / "per_sample.csv").open() as stream:
            self.assertTrue(all("relative_perimeter_density" in row for row in csv.DictReader(stream)))
        self.assertEqual(json.loads((args.output / "run_status.json").read_text())["status"], "complete")


if __name__ == "__main__":
    unittest.main()
