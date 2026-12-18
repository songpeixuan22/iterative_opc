"""Compare two RF EMA checkpoints and fixed-150-step Proxy-TV on saved validation IDs."""

import argparse
import csv
from dataclasses import asdict, replace
from datetime import datetime
import json
import math
from pathlib import Path
import statistics
from time import perf_counter

import torch

from ..data.paired_png import read_png
from ..data.validation import select_validation_targets, selection_manifest, sha256
from ..physics.geometry import SUMMARY_FIELDS, GeometryEvaluator, geometry_contract
from ..prior.checkpoint import DEFAULT_RF_CHECKPOINT, load_prior
from .validation_config import InferenceBudget, ValidationConfig, sample_sft_mask, evaluation_device
from ..sampling.proxy_tv import proxy_tv_config
from ..physics.lithography import load_optics
from ..physics.pixel_ilt import optimize_mask
from .report import evaluate, save_binary, save_evaluation, write_csv, write_json
from .snapshots import RECORDING_CONTRACT, SnapshotRecorder


ROOT = Path(__file__).resolve().parents[4]
STANDALONE_TV_STEPS = 150
METHODS = ("original", "sft", "proxy-tv")


def method_contract(plan, method):
    if method == "proxy-tv":
        return plan.get("standalone_proxy_tv")
    return dict(checkpoint=plan[f"{method}_checkpoint_sha256"], weights=plan["weights"],
                flow_steps=plan["flow_steps"], inner_steps=plan["inner_steps"],
                inner_solver=plan["inner_solver"], proxy_tv=plan["proxy_tv"],
                encoding=plan["rf_encoding"], polarity=plan["rf_polarity"])


def reusable_rows(directory, plan):
    """Read-only import; changed RF NFE/inner budgets invalidate old RF metrics."""
    if directory is None:
        return [], None
    previous = json.loads((directory / "run_config.json").read_text(encoding="utf-8"))
    if previous["proxy_checkpoint_sha256"] != plan["proxy_checkpoint_sha256"]:
        raise ValueError("Reuse Proxy checkpoint differs from the requested optical model")
    if previous.get("strict_proxy") != plan["strict_proxy"]:
        raise ValueError("Reuse Proxy strict-loading policy differs")
    saved = {row["sample_id"]: row for row in previous["samples"]}
    current = {row["sample_id"]: row for row in plan["samples"]}
    for sample_id in saved.keys() & current.keys():
        if saved[sample_id] != current[sample_id]:
            raise ValueError(f"Reuse target/index/noise mismatch for sample {sample_id}")
    if previous.get("recording_contract") != plan.get("recording_contract"):
        return [], None  # Old runs lack per-step masks/geometry and use different timing instrumentation.
    integers = {"dataset_index", "noise_seed", "rf_evaluations", "optical_gradient_evaluations",
                "steps", "best_step", "false_positive_pixels", "false_negative_pixels", "mask_components"}
    floats = {"seconds", "feature_iou", "clear_iou", "contour_mean_nm", "pixel_error_fraction", "mask_feature_fraction"}
    rows, seen = [], set()
    with (directory / "per_sample.csv").open(encoding="utf-8", newline="") as stream:
        for raw in csv.DictReader(stream):
            method, sample_id = raw["model"], raw["sample_id"]
            if method not in plan["methods"] or sample_id not in current:
                continue
            if sample_id not in saved:
                raise ValueError("Reuse CSV contains an image missing from its run configuration")
            if method_contract(previous, method) != method_contract(plan, method):
                continue  # Explicitly changed method budget: compute it again.
            key = method, sample_id
            if key in seen:
                raise ValueError(f"Duplicate reused result: {key}")
            seen.add(key)
            row = {key: (None if value == "" else int(value) if key in integers
                         else float(value) if key in floats else value) for key, value in raw.items()}
            expected_rf = 0 if method == "proxy-tv" else plan["flow_steps"]
            expected_optical = STANDALONE_TV_STEPS if method == "proxy-tv" else plan["flow_steps"] * plan["inner_steps"]
            if (row["rf_evaluations"] != expected_rf
                    or row["optical_gradient_evaluations"] != expected_optical
                    or row["dataset_index"] != current[sample_id]["dataset_index"]
                    or row["noise_seed"] != (None if method == "proxy-tv" else current[sample_id]["noise_seed"])):
                raise ValueError(f"Reuse CSV budget/index/noise mismatch: {key}")
            if not all(math.isfinite(row[key]) for key in ("seconds", "feature_iou", "clear_iou")):
                raise ValueError(f"Nonfinite reused metrics: {key}")
            row.update(reused=True, source_run=row.get("source_run") or directory.name)
            rows.append(row)
    return rows, previous if rows else None


def prepare(args):
    record = json.loads((args.sft_run_dir / "run_config.json").read_text(encoding="utf-8"))
    raw = dict(record["config"])
    config = ValidationConfig.from_record(raw, args.device)
    config.validate(training=True)
    training_flow_steps = config.flow_steps
    training_inner_steps = config.inner_steps
    saved_budget = asdict(config.inference_budget)
    if config.inner_solver != "proxy-tv":
        raise ValueError("This comparison requires the saved Proxy-TV SFT solver")
    if record["contract"]["proxy_tv"] != asdict(proxy_tv_config(config.inner_steps)):
        raise ValueError("Local Proxy-TV settings differ from the training contract")
    if args.flow_steps or args.inner_steps:
        # Check the saved training profile first, then explicitly override only
        # inference budgets. The original checkpoint/contract remains unchanged.
        config = replace(config, flow_steps=args.flow_steps or config.flow_steps,
                         inner_steps=args.inner_steps or config.inner_steps,
                         inference_budget=InferenceBudget())
        config.validate(training=False)
    samples, targets = select_validation_targets(record, args.target_dir, args.max_samples)
    sft_checkpoint = args.sft_checkpoint or args.sft_run_dir / "best.pt"
    for path in (args.original_checkpoint, sft_checkpoint, args.proxy_checkpoint):
        if not path.is_file():
            raise FileNotFoundError(path)
    original_sha = sha256(args.original_checkpoint)
    if original_sha != record["source_checkpoint"]["sha256"]:
        raise ValueError("Original RF checkpoint differs from the actual training source")
    if sha256(args.proxy_checkpoint) != record["contract"]["optics"]["checkpoint_sha256"]:
        raise ValueError("Proxy checkpoint differs from the training optical model")
    checkpoint = torch.load(sft_checkpoint, map_location="cpu", weights_only=True)
    if (checkpoint.get("training_phase") != "sft_flowdps"
            or checkpoint.get("training_contract") != record["contract"]):
        raise ValueError("SFT checkpoint does not belong to the saved training contract")
    plan = dict(samples=samples, sample_count=len(samples),
                sample_selection=selection_manifest(record, samples),
                geometry=geometry_contract(), recording_contract=RECORDING_CONTRACT,
                saved_validation_count=len(record["contract"]["validation_ids"]),
                methods=args.methods,
                standalone_proxy_tv=dict(config=asdict(proxy_tv_config(STANDALONE_TV_STEPS)), record_every=1,
                                         initialization="target_filtered_logits", early_stop=False),
                flow_steps=config.flow_steps, inner_steps=config.inner_steps,
                training_flow_steps=training_flow_steps, training_inner_steps=training_inner_steps,
                saved_inference_budget=saved_budget,
                inner_solver=config.inner_solver, rf_encoding="signed", rf_polarity="feature-low",
                original_checkpoint_sha256=original_sha, sft_checkpoint_sha256=sha256(sft_checkpoint),
                sft_step=checkpoint["step"], weights="ema", seed=config.seed,
                proxy_checkpoint_sha256=record["contract"]["optics"]["checkpoint_sha256"],
                training_basis=record["contract"]["optics"],
                training_proxy_tv=record["contract"]["proxy_tv"],
                proxy_tv=asdict(proxy_tv_config(config.inner_steps)),
                target_content_matches_cloud="not independently verifiable without cloud per-target hashes",
                device=args.device, gpu_computation_started=False,
                strict_proxy=not args.allow_proxy_basis_mismatch)
    cached, previous = reusable_rows(args.reuse_results_dir, plan)
    plan["reused_rows"] = cached
    plan["reuse_environment"] = ({key: previous.get(key) for key in
                                  ("runtime", "runtime_basis", "gpu", "power")} if previous else None)
    plan["reuse_source_name"] = args.reuse_results_dir.name if previous else None
    plan["execution"] = {method: dict(
        reuse=sum(row["model"] == method for row in cached),
        compute=len(samples) - sum(row["model"] == method for row in cached)) for method in args.methods}
    return config, plan, targets, sft_checkpoint


def write_results(output, rows, plan):
    """Summarize any requested subset; retain old paired columns when present."""
    write_csv(output / "per_sample.csv", rows)
    indexed = {(row["model"], row["sample_id"]): row for row in rows}
    paired = []
    for sample in plan["samples"]:
        sample_id = sample["sample_id"]
        record = dict(sample_id=sample_id)
        for method in plan["methods"]:
            row = indexed[method, sample_id]
            prefix = method.replace("-", "_")
            record[f"{prefix}_iou"] = row["feature_iou"]
            record[f"{prefix}_seconds"] = row["seconds"]
        if {"original", "sft"} <= set(plan["methods"]):
            record["delta_iou"] = record["sft_iou"] - record["original_iou"]
        if {"proxy-tv", "sft"} <= set(plan["methods"]):
            record["sft_minus_proxy_tv_iou"] = record["sft_iou"] - record["proxy_tv_iou"]
        paired.append(record)
    write_csv(output / "paired_comparison.csv", paired)
    methods = []
    for name in plan["methods"]:
        group = [row for row in rows if row["model"] == name]
        methods.append(dict(method=name, samples=len(group),
                            mean_iou=statistics.mean(row["feature_iou"] for row in group),
                            mean_seconds=statistics.mean(row["seconds"] for row in group),
                            total_seconds=sum(row["seconds"] for row in group),
                            rf_evaluations_per_sample=group[0]["rf_evaluations"],
                            optical_gradient_evaluations_per_sample=group[0]["optical_gradient_evaluations"],
                            reused_samples=sum(bool(row.get("reused")) for row in group)))
        for key in SUMMARY_FIELDS:
            values = [float(row[key]) for row in group if row.get(key) is not None]
            methods[-1][f"mean_{key}"] = statistics.mean(values) if values else None
    write_csv(output / "summary.csv", methods)
    summary = dict(samples=len(paired), methods=methods)
    for name in plan["methods"]:
        summary[f"{name.replace('-', '_')}_mean_iou"] = statistics.mean(
            row[f"{name.replace('-', '_')}_iou"] for row in paired)
    if "delta_iou" in paired[0]:
        summary.update(mean_delta_iou=statistics.mean(row["delta_iou"] for row in paired),
                       median_delta_iou=statistics.median(row["delta_iou"] for row in paired),
                       improved=sum(row["delta_iou"] > 0 for row in paired),
                       worsened=sum(row["delta_iou"] < 0 for row in paired),
                       unchanged=sum(row["delta_iou"] == 0 for row in paired))
    if "sft_minus_proxy_tv_iou" in paired[0]:
        summary["mean_sft_minus_proxy_tv_iou"] = statistics.mean(row["sft_minus_proxy_tv_iou"] for row in paired)
    write_json(output / "summary.json", summary)
    write_json(output / "run_status.json", dict(status="complete", **summary))
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Output: {output}", flush=True)



def run_comparison(args, config, plan, targets, sft_checkpoint):
    output = args.output or ROOT / "ilt_flowdps/runs" / datetime.now().strftime("compare-sft-%Y%m%d-%H%M%S-%f")
    output = output.resolve()
    protected = [args.sft_run_dir.resolve(), args.target_dir.resolve(),
                 args.original_checkpoint.resolve().parent, sft_checkpoint.resolve().parent,
                 args.proxy_checkpoint.resolve().parent]
    if args.reuse_results_dir is not None:
        protected.append(args.reuse_results_dir.resolve())
    if any(output == path or output in path.parents or path in output.parents for path in protected):
        raise ValueError("Output must be separate from input directories")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "sample_manifest.json", plan["sample_selection"])
    write_json(output / "run_status.json", dict(status="running"))
    rows = list(plan["reused_rows"])
    if rows:
        write_csv(output / "per_sample.csv", rows)
    try:
        if not any(item["compute"] for item in plan["execution"].values()):
            plan.update(plan["reuse_environment"])
            plan.update(cache_only=True, gpu_computation_started=False)
            write_json(output / "run_config.json", plan)
            write_results(output, rows, plan)
            return
        with evaluation_device(args.device) as device:
            if device.type == "cuda":
                torch.cuda.set_device(device)
            optics = load_optics(args.proxy_checkpoint, device,
                                 allow_basis_mismatch=args.allow_proxy_basis_mismatch)["proxy"]
            from hopkins_surrogate.checkpoint import kernel_fingerprint
            basis = kernel_fingerprint(optics.hybrid.kernel_model.base, optics.num_orders)
            plan.update(gpu_computation_started=device.type == "cuda", power=None,
                        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                        runtime=dict(torch=str(torch.__version__), dtype="float32", batch_size=1,
                                     cpu_threads=torch.get_num_threads(),
                                     idle_seconds=0,
                                     cooldown_seconds=0),
                        runtime_basis=basis, basis_matches_training=basis == plan["training_basis"]["actual_basis"],
                        basis_matches_checkpoint=basis == plan["training_basis"]["expected_basis"],
                        strict_proxy=not args.allow_proxy_basis_mismatch)
            if plan["reuse_environment"] is not None:
                for key, value in plan["reuse_environment"].items():
                    if value != plan[key]:
                        raise ValueError(f"Cannot mix reused results with different runtime environment: {key}")
            write_json(output / "run_config.json", plan)
            proxy = optics
            if not plan["basis_matches_training"]:
                print("Runtime SOCS basis differs from cloud training: paired local comparison remains valid, "
                      "but it is not a reproduction of the cloud validation score.", flush=True)
            paths = dict(original=args.original_checkpoint, sft=sft_checkpoint, **{"proxy-tv": None})
            for name in plan["methods"]:
                completed = {row["sample_id"] for row in rows if row["model"] == name}
                pending = [sample for sample in plan["samples"] if sample["sample_id"] not in completed]
                if not pending:
                    print(f"{name}: reused all {len(completed)} samples, no computation", flush=True)
                    continue
                path = paths[name]
                model = None
                tv_config = proxy_tv_config(STANDALONE_TV_STEPS)
                if path is not None:
                    model, metadata = load_prior(path, device, config.image_size)

                def solve(target, noise, *, warmup=False, recorder=None):
                    if name == "proxy-tv":
                        options = replace(tv_config, iterations=1) if warmup else tv_config
                        with torch.enable_grad():
                            return optimize_mask(proxy, target, options, "tv", options.tv_weight,
                                                 label="proxy-tv", on_step=None, show_progress=False,
                                                 record_every=1 if recorder else None, on_snapshot=recorder)
                    with torch.no_grad():
                        if recorder is None:
                            mask, history = sample_sft_mask(model, proxy, target, noise, config)
                        else:
                            mask, history = sample_sft_mask(model, proxy, target, noise, config,
                                                            on_endpoint=record_endpoint)
                    return mask, history, dict(steps=config.flow_steps, best_step=None,
                                               stop_reason="sampling schedule completed")

                for number, sample in enumerate(pending, 1):
                    target = (1 - read_png(targets[sample["sample_id"]], config.image_size, binary=True)[0]).to(device)
                    noise = None
                    if name != "proxy-tv":
                        generator = torch.Generator(device=device).manual_seed(sample["noise_seed"])
                        noise = torch.randn((1, 1, *target.shape), device=device, generator=generator)
                    # Warmup is excluded for all three methods.
                    if number == 1:
                        solve(target, noise, warmup=True)

                    folder = output / name / sample["sample_id"]
                    truth = target.cpu().numpy().astype(bool)
                    recorder = SnapshotRecorder(folder, truth, optics.pixel_size_nm, args.save_images)
                    diagnostic_seconds, endpoint_step = 0.0, 0

                    def record_endpoint(soft_mask, time):
                        nonlocal diagnostic_seconds, endpoint_step
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        snapshot_started = perf_counter()
                        endpoint_step += 1
                        optical = (soft_mask >= 0.5).float()
                        point, hard, printed, _ = evaluate(proxy, optical, truth)
                        recorder(dict(step=endpoint_step, time=time,
                                      evaluation_state="post_tv_clean_endpoint_before_bridge",
                                      iou=point["feature_iou"], elapsed_seconds=snapshot_started - started,
                                      optimization_seconds=snapshot_started - started - diagnostic_seconds,
                                      rf_evaluations=endpoint_step,
                                      optical_gradient_evaluations=endpoint_step * config.inner_steps), optical, printed)
                        diagnostic_seconds += perf_counter() - snapshot_started
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    started = perf_counter()
                    mask, history, optimization = solve(target, noise, recorder=recorder)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    wall_seconds = perf_counter() - started
                    seconds = (optimization["optimization_seconds"] if name == "proxy-tv"
                               else wall_seconds - diagnostic_seconds)
                    with torch.no_grad():
                        metrics, hard, printed, aerial = evaluate(proxy, (mask >= 0.5).float(),
                                                                  target.cpu().numpy().astype(bool))
                    geometry = recorder.geometry(hard)
                    save_binary(folder / "mask.png", hard)
                    row = dict(model=name, sample_id=sample["sample_id"],
                               dataset_index=sample["dataset_index"],
                               noise_seed=sample["noise_seed"] if name != "proxy-tv" else None,
                               seconds=seconds, solver_wall_seconds=wall_seconds,
                               diagnostic_seconds=optimization.get("diagnostic_seconds", diagnostic_seconds),
                               rf_evaluations=config.flow_steps if name != "proxy-tv" else 0,
                               optical_gradient_evaluations=(config.flow_steps * config.inner_steps
                                                             if name != "proxy-tv" else optimization["steps"]),
                               steps=optimization["steps"], best_step=optimization["best_step"],
                               stop_reason=optimization["stop_reason"], reused=False, source_run=output.name,
                               **metrics, **geometry)
                    rows.append(row)
                    write_csv(output / "per_sample.csv", rows)
                    if args.save_images:
                        save_evaluation(folder, hard, printed, aerial, target.cpu().numpy().astype(bool))
                        write_csv(folder / "history.csv", history)

                    if number == 1 or number % args.report_every == 0 or number == len(pending):
                        print(f"{name}: computed {number}/{len(pending)}, reused {len(completed)} | ID={sample['sample_id']} | "
                              f"IoU={metrics['feature_iou']:.6f} | {seconds:.2f}s", flush=True)
                del model
            write_results(output, rows, plan)
    except BaseException as error:
        write_json(output / "run_status.json", dict(
            status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            completed_samples=len(rows), error=str(error)))
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft-run-dir", type=Path, required=True)
    parser.add_argument("--original-checkpoint", type=Path, default=DEFAULT_RF_CHECKPOINT)
    parser.add_argument("--sft-checkpoint", type=Path)
    parser.add_argument("--proxy-checkpoint", type=Path,
                        default=ROOT / "Hopkins_surrogate/models/k8_cnn_default.pt")
    parser.add_argument("--target-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--flow-steps", type=int, default=0, help="0 keeps the trained NFE; positive overrides RF inference NFE")
    parser.add_argument("--inner-steps", type=int, default=0,
                        help="0 keeps trained Adam steps per NFE; positive overrides both RF methods")
    parser.add_argument("--reuse-results-dir", type=Path, help="Read compatible completed rows; never overwrite the old run")
    parser.add_argument("--max-samples", type=int, default=0, help="0 uses all saved validation IDs")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--report-every", type=int, default=1)
    parser.add_argument("--save-images", action="store_true")
    parser.add_argument("--allow-proxy-basis-mismatch", action="store_true")
    parser.add_argument("--run", action="store_true", help="Without --run, only CPU preflight is performed")
    args = parser.parse_args(argv)
    if args.max_samples < 0 or args.report_every <= 0 or args.flow_steps < 0 or args.inner_steps < 0:
        parser.error("max-samples/flow-steps/inner-steps must be >=0 and report-every must be >0")
    if len(set(args.methods)) != len(args.methods):
        parser.error("Pass each method once")
    config, plan, targets, checkpoint = prepare(args)
    print(f"Plan: {plan['sample_count']} saved validation targets; selected={args.methods}; original/SFT EMA "
          f"({config.flow_steps} NFE x {config.inner_steps} Adam), standalone Proxy-TV "
          f"({STANDALONE_TV_STEPS} fixed Adam steps, no early stop); device={args.device}", flush=True)
    print("Execution (reuse/compute): " + json.dumps(plan["execution"]), flush=True)
    if args.run:
        run_comparison(args, config, plan, targets, checkpoint)
    else:
        print(f"CPU preflight passed. No GPU workload started. SFT step={plan['sft_step']}", flush=True)


if __name__ == "__main__":
    main()
