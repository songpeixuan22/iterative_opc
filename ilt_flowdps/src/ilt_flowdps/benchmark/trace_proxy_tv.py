"""Record Proxy-TV IoU, geometry and current hard masks after every update."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime
import json
import math
from pathlib import Path
import statistics

import torch

from ..data.paired_png import read_png
from ..data.validation import select_validation_targets, selection_manifest, sha256
from ..physics.geometry import SUMMARY_FIELDS, geometry_contract
from ..physics.lithography import load_optics
from ..physics.pixel_ilt import optimize_mask
from ..sampling.proxy_tv import proxy_tv_config
from .validation_config import evaluation_device
from .report import evaluate, save_evaluation, write_csv, write_json
from .snapshots import RECORDING_CONTRACT, SnapshotRecorder


ROOT = Path(__file__).resolve().parents[4]
RECORD_EVERY = 1


def prepare(args):
    save_every = getattr(args, "save_every", 1)
    if type(save_every) is not int or save_every <= 0:
        raise ValueError("save_every must be a positive integer")
    source = args.sft_run_dir / "run_config.json"
    record = json.loads(source.read_text(encoding="utf-8"))
    samples, targets = select_validation_targets(record, args.target_dir, args.max_samples)
    if sha256(args.proxy_checkpoint) != record["contract"]["optics"]["checkpoint_sha256"]:
        raise ValueError("Proxy checkpoint differs from the reference comparison/SFT model")
    cfg = replace(proxy_tv_config(args.max_iterations), tv_weight=args.tv_weight,
                  binary_weight=args.binary_weight, area_weight=args.area_weight)
    return cfg, targets, dict(
        reference_run=args.sft_run_dir.name, reference_config_sha256=sha256(source),
        samples=samples, sample_count=len(samples),
        sample_selection=selection_manifest(record, samples),
        geometry=geometry_contract(), mask_save_every=save_every,
        recording_contract=dict(RECORDING_CONTRACT, masks="interval_plus_last",
                                mask_save_every=save_every, mask_save_last=True),
        saved_validation_count=len(record["contract"]["validation_ids"]),
        sampling_policy="saved_validation_order_prefix", seed=record["config"]["seed"],
        image_size=record["config"]["image_size"], noise_used=False,
        optimizer=asdict(cfg), record_every=RECORD_EVERY, initialization="target_filtered_logits",
        proxy_checkpoint_sha256=sha256(args.proxy_checkpoint), training_optics=record["contract"]["optics"],
        strict_proxy=not args.allow_proxy_basis_mismatch, gpu_computation_started=False,
        iou_definition="current_hard_mask_proxy_hard_print_feature_iou", device=args.device)


def mean_curve(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["step"], []).append(row)
    result = [dict(step=step, samples=len(group),
                 mean_iou=statistics.mean(row["iou"] for row in group),
                 std_iou=statistics.pstdev(row["iou"] for row in group),
                 mean_best_recorded_iou=statistics.mean(row["best_iou"] for row in group),
                 mean_elapsed_seconds=statistics.mean(row["elapsed_seconds"] for row in group),
                 mean_interval_seconds=statistics.mean(row["interval_seconds"] for row in group))
            for step, group in sorted(groups.items())]
    for item in result:
        group = groups[item["step"]]
        item["mean_optimization_seconds"] = statistics.mean(row["optimization_seconds"] for row in group)
        item["geometry_valid_samples"] = sum(bool(row.get("geometry_valid")) for row in group)
        for key in SUMMARY_FIELDS:
            values = [row[key] for row in group if row.get(key) is not None]
            item[f"mean_{key}"] = statistics.mean(values) if values else None
    return result


def run_trace(args, cfg, targets, plan):
    output = (args.output or ROOT / "ilt_flowdps/runs" /
              datetime.now().strftime("proxy-tv-trace-%Y%m%d-%H%M%S-%f")).resolve()
    for protected in (args.sft_run_dir.resolve(), args.target_dir.resolve(), args.proxy_checkpoint.resolve().parent):
        if output == protected or protected in output.parents or output in protected.parents:
            raise ValueError("Output must be separate from input directories")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output directory must be fresh")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "sample_manifest.json", plan["sample_selection"])
    write_json(output / "run_status.json", dict(status="running", completed_samples=0))
    all_rows, summaries = [], []
    try:
        with evaluation_device(args.device) as device:
            if device.type == "cuda":
                torch.cuda.set_device(device)
            optics = load_optics(args.proxy_checkpoint, device,
                                 allow_basis_mismatch=args.allow_proxy_basis_mismatch)["proxy"]
            from hopkins_surrogate.checkpoint import kernel_fingerprint
            basis = kernel_fingerprint(optics.hybrid.kernel_model.base, optics.num_orders)
            plan.update(power=None, gpu_computation_started=device.type == "cuda",
                        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                        runtime_basis=basis,
                        basis_matches_training=basis == plan["training_optics"]["actual_basis"],
                        basis_matches_checkpoint=basis == plan["training_optics"]["expected_basis"],
                        runtime=dict(torch=str(torch.__version__), dtype="float32", batch_size=1,
                                     cpu_threads=torch.get_num_threads(),
                                     idle_seconds=0,
                                     cooldown_seconds=0))
            write_json(output / "run_config.json", plan)
            proxy = optics
            for number, sample in enumerate(plan["samples"], 1):
                sample_id = sample["sample_id"]
                target = (1 - read_png(targets[sample_id], plan["image_size"], binary=True)[0]).to(device)
                if number == 1:
                    optimize_mask(proxy, target, replace(cfg, iterations=1), "tv", cfg.tv_weight,
                                  label="warmup", on_step=None, show_progress=False)

                folder = output / "samples" / sample_id
                folder.mkdir(parents=True)
                current = []

                def on_record(row):
                    item = dict(sample_id=sample_id, dataset_index=sample["dataset_index"], **row)
                    current.append(item)
                    all_rows.append(item)
                    write_csv(folder / "history.csv", current)
                    write_csv(output / "curve.csv", all_rows)
                    print(f"[{number}/{plan['sample_count']}] ID={sample_id} | "
                          f"step {row['step']}/{cfg.iterations} | IoU={row['iou']:.6f} | "
                          f"elapsed={row['elapsed_seconds']:.3f}s | interval={row['interval_seconds']:.3f}s",
                          flush=True)

                recorder = SnapshotRecorder(folder, target.cpu().numpy().astype(bool),
                                            optics.pixel_size_nm, args.save_images, on_record,
                                            save_every=plan["mask_save_every"], final_step=cfg.iterations)
                mask, history, timing = optimize_mask(
                    proxy, target, cfg, "tv", cfg.tv_weight, label=f"proxy-tv/{sample_id}",
                    on_step=None, show_progress=False, record_every=RECORD_EVERY, on_snapshot=recorder)
                summaries.append(dict(sample_id=sample_id, steps=timing["steps"],
                                      best_step=timing["best_step"], best_recorded_iou=max(row["iou"] for row in history),
                                      last_step_iou=history[-1]["iou"], elapsed_seconds=timing["elapsed_seconds"],
                                      optimization_seconds=timing["optimization_seconds"],
                                      diagnostic_seconds=timing["diagnostic_seconds"],
                                      total_wall_seconds=timing["total_wall_seconds"],
                                      rf_evaluations=0, optical_gradient_evaluations=timing["steps"]))
                write_csv(output / "summary.csv", summaries)
                write_csv(output / "mean_curve.csv", mean_curve(all_rows))
                if args.save_images:
                    best = folder / "best_recorded"
                    best.mkdir()
                    with torch.no_grad():
                        _, hard, printed, aerial = evaluate(proxy, mask, target.cpu().numpy().astype(bool))
                    save_evaluation(best, hard, printed, aerial, target.cpu().numpy().astype(bool))

                write_json(output / "run_status.json", dict(status="running", completed_samples=len(summaries)))
        write_json(output / "run_status.json", dict(status="complete", completed_samples=len(summaries)))
        print(f"Output: {output}", flush=True)
    except BaseException as error:
        write_json(output / "run_status.json", dict(
            status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            completed_samples=len(summaries), recorded_points=len(all_rows), error=str(error)))
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft-run-dir", type=Path, required=True)
    parser.add_argument("--target-dir", type=Path, required=True)
    parser.add_argument("--proxy-checkpoint", type=Path,
                        default=ROOT / "Hopkins_surrogate/models/k8_cnn_default.pt")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-samples", type=int, default=10)
    parser.add_argument("--max-iterations", type=int, default=150)
    parser.add_argument("--save-every", type=int, default=1, help="Mask/optional print PNG interval; always save final step")
    parser.add_argument("--tv-weight", type=float, default=0.01)
    parser.add_argument("--binary-weight", type=float, default=0.001)
    parser.add_argument("--area-weight", type=float, default=0.08)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--save-images", action="store_true")
    parser.add_argument("--allow-proxy-basis-mismatch", action="store_true")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    if args.max_samples < 0 or args.max_iterations <= 0 or args.save_every <= 0:
        parser.error("max-samples must be >=0; max-iterations/save-every must be >0")
    if any(not math.isfinite(value) or value < 0 for value in (args.tv_weight, args.binary_weight, args.area_weight)):
        parser.error("Penalty weights must be finite and non-negative")
    cfg, targets, plan = prepare(args)
    print(f"Plan: {plan['sample_count']} saved validation targets, seed={plan['seed']}, "
          f"{cfg.iterations} fixed Adam steps, IoU/geometry every step; "
          f"save masks every {args.save_every} steps plus final; early_stop=False", flush=True)
    if args.run:
        run_trace(args, cfg, targets, plan)
    else:
        print("CPU preflight passed; no RF checkpoint or GPU workload loaded.", flush=True)


if __name__ == "__main__":
    main()
