"""Plot stable, identically paired completed targets from the new recording protocol."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


FIELDS = ["iou", "relative_perimeter_density", "small_islands_lt400_area_pct",
          "opening_residual_r5nm_pct", "closing_residual_r5nm_pct"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_json(path):
    return json.loads(path.read_bytes())


def rows_from_bytes(data):
    return list(csv.DictReader(data.decode("utf-8-sig").splitlines()))


def save_csv(output, name, rows):
    with (output / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_fig(output, fig, name):
    for ext in ("png", "svg"):
        fig.savefig(output / f"{name}.{ext}", dpi=190, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tv-run", type=Path, required=True)
    parser.add_argument("--sft-runs", type=Path, nargs="+", required=True,
                        help="Completed SFT-only comparison runs with different NFE and fixed TV/checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="Fresh analysis directory")
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.bootstrap_samples <= 0 or args.seed < 0:
        parser.error("bootstrap-samples must be positive and seed nonnegative")
    tv, flow, output = args.tv_run.resolve(), [p.resolve() for p in args.sft_runs], args.output.resolve()
    if len(set(flow)) != len(flow):
        raise ValueError("Pass each SFT run once")
    for source in [tv, *flow]:
        if output == source or source in output.parents or output in source.parents:
            raise ValueError("Analysis output must be separate from source runs")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Analysis output must be fresh")
    output.mkdir(parents=True, exist_ok=True)
    inputs = []

    def read(path):
        data = path.read_bytes()
        inputs.append(dict(path=str(path.resolve()), sha256=sha256(data).hexdigest()))
        return data

    reference = json.loads(read(tv / "run_config.json"))
    status = json.loads(read(tv / "run_status.json"))
    samples = reference["samples"]
    require(reference["record_every"] == 1, "Expected every-step TV recording")
    completed_count = status.get("completed_samples", len(samples) if status["status"] == "complete" else 0)
    require(0 < completed_count <= len(samples), "No completed TV cohort")
    # Read immutable completed per-target files, never a live curve.csv that is
    # truncated/re-written while the next target is still running.
    selected = samples[:completed_count]
    ids = [sample["sample_id"] for sample in selected]
    lookup = {sample["sample_id"]: sample for sample in samples}
    tv_rows, tv_by_id = [], {}
    iterations = reference["optimizer"]["iterations"]
    mask_checks = 0
    for sample in selected:
        sid = sample["sample_id"]
        folder = tv / "samples" / sid
        rows = rows_from_bytes(read(folder / "history.csv"))
        require([int(row["step"]) for row in rows] == list(range(1, iterations + 1)), f"Incomplete TV target: {sid}")
        require(all(row["sample_id"] == sid and int(row["dataset_index"]) == sample["dataset_index"]
                    for row in rows), f"TV identity mismatch: {sid}")
        times = np.array([float(row["optimization_seconds"]) for row in rows])
        require(np.isfinite(times).all() and np.all(np.diff(times) >= 0), f"Invalid TV times: {sid}")
        for row in rows:
            if row["mask_saved"] == "True":
                path = folder / row["mask_path"]
                require(sha256(path.read_bytes()).hexdigest() == row["mask_sha256"], f"Mask hash mismatch: {path}")
                mask_checks += 1
        tv_by_id[sid] = rows
        tv_rows.extend(rows)
    common_keys = ("samples", "sample_selection", "geometry", "runtime", "runtime_basis", "gpu", "power",
                   "proxy_checkpoint_sha256", "strict_proxy")
    flow_groups = []
    flow_reference = None
    full_sft = []
    for folder in flow:
        name = folder.name
        cfg = json.loads(read(folder / "run_config.json"))
        require(json.loads(read(folder / "run_status.json"))["status"] == "complete", f"Incomplete SFT: {name}")
        for key in common_keys:
            require(cfg[key] == reference[key], f"Different paired conditions: {name}/{key}")
        for key in ("version", "time", "flow_state", "tv_record_every", "flow_record_every_nfe"):
            require(cfg["recording_contract"][key] == reference["recording_contract"][key], f"Different timing/recording: {key}")
        if flow_reference is None:
            flow_reference = cfg
        for key in ("sft_checkpoint_sha256", "sft_step", "proxy_tv", "inner_steps", "training_inner_steps", "training_flow_steps"):
            require(cfg[key] == flow_reference[key], f"Non-NFE change in SFT sweep: {key}")
        rows = rows_from_bytes(read(folder / "per_sample.csv"))
        require(len(rows) == len(samples) and {r["sample_id"] for r in rows} == set(lookup), "Missing/duplicate SFT rows")
        by_id = {r["sample_id"]: r for r in rows}
        paired = [by_id[sid] for sid in ids]
        for row in paired:
            sid = row["sample_id"]
            require(row["model"] == "sft" and int(row["rf_evaluations"]) == cfg["flow_steps"]
                    and int(row["optical_gradient_evaluations"]) == cfg["flow_steps"] * cfg["inner_steps"], "Wrong budget")
            require(int(row["noise_seed"]) == lookup[sid]["noise_seed"]
                    and int(row["dataset_index"]) == lookup[sid]["dataset_index"], "Wrong SFT seed/index")
            require((folder / f"sft/{sid}/mask.png").is_file(), "Missing SFT final mask")
        flow_groups.append((cfg["flow_steps"], paired, name))
        full_sft.append(dict(nfe=cfg["flow_steps"], samples=len(rows),
                             mean_iou=float(np.mean([float(r["feature_iou"]) for r in rows])),
                             mean_seconds=float(np.mean([float(r["seconds"]) for r in rows]))))
    flow_groups.sort(key=lambda group: group[0])
    require(len({nfe for nfe, _, _ in flow_groups}) == len(flow_groups), "Duplicate SFT NFE budgets")
    n = len(ids)
    # Shared bootstrap target weights preserve pairing for all methods/budgets.
    rng = np.random.default_rng(args.seed)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=args.bootstrap_samples).astype(float) / n

    def aggregate(method, budget, group, time_key, source):
        result = dict(method=method, budget=budget, samples=n, source_run=source,
                      mean_seconds=float(np.mean([float(r[time_key]) for r in group])))
        for field in FIELDS:
            source_key = "feature_iou" if method == "sft" and field == "iou" else field
            values = np.array([float(r[source_key]) if r.get(source_key) not in (None, "") else np.nan for r in group])
            count = int(np.isfinite(values).sum())
            result[f"valid_{field}"] = count
            if count == n:
                distribution = weights @ values
                result[f"mean_{field}"] = float(values.mean())
                result[f"lo_{field}"], result[f"hi_{field}"] = map(float, np.quantile(distribution, [.025, .975]))
            else:
                # Keep the same cohort: do not silently change the denominator.
                result[f"mean_{field}"] = result[f"lo_{field}"] = result[f"hi_{field}"] = None
        return result

    curve = [aggregate("tv", step, [tv_by_id[sid][step - 1] for sid in ids],
                       "optimization_seconds", tv.name) for step in range(1, iterations + 1)]
    curve += [aggregate("sft", nfe, group, "seconds", name) for nfe, group, name in flow_groups]
    save_csv(output, "paired_curve_summary.csv", curve)
    save_csv(output, "sft_full_validation_summary.csv", full_sft)
    raw = [dict(method="tv", budget=int(row["step"]), sample_id=row["sample_id"],
                seconds=row["optimization_seconds"], **{key:row[key] for key in FIELDS}) for row in tv_rows]
    raw += [dict(method="sft", budget=nfe, sample_id=row["sample_id"], seconds=row["seconds"],
                 **{key:row["feature_iou" if key == "iou" else key] for key in FIELDS})
            for nfe, group, _ in flow_groups for row in group]
    save_csv(output, "paired_per_sample.csv", raw)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"})
    colors = dict(tv="#238362", sft="#b33876")
    labels = dict(tv="Standalone Proxy-TV (current step)", sft=f"SFT (trained {flow_reference['training_flow_steps']}x{flow_reference['training_inner_steps']}), "
                       f"{flow_reference['inner_steps']} TV per NFE")

    def plot_metric(ax, field):
        for method in ("tv", "sft"):
            group = [r for r in curve if r["method"] == method and r[f"mean_{field}"] is not None]
            x = np.array([r["mean_seconds"] for r in group])
            y = np.array([r[f"mean_{field}"] for r in group])
            low, high = np.array([r[f"lo_{field}"] for r in group]), np.array([r[f"hi_{field}"] for r in group])
            ax.plot(x, y, color=colors[method], lw=2, marker="o" if method == "sft" else None,
                    markersize=5, label=labels[method])
            ax.fill_between(x, low, high, color=colors[method], alpha=.15, linewidth=0)
            if method == "sft":
                for point in group:
                    offset = (2, 9) if point["budget"] != 10 else (5, -17)
                    ax.annotate(str(point["budget"]), (point["mean_seconds"], point[f"mean_{field}"]),
                                xytext=offset, textcoords="offset points", color=colors[method], fontsize=9)
        ax.set_xlabel("Mean optimization time per target (s)")
        ax.grid(alpha=.22)

    note = f"Same {n}/{len(samples)} validation targets completed by both methods; mean and paired-target bootstrap 95% CI."
    for zoom, stem in ((False, "time_iou"), (True, "time_iou_zoom")):
        fig, ax = plt.subplots(figsize=(10.2, 6.1))
        plot_metric(ax, "iou")
        ax.set_ylabel("Mean printed feature IoU")
        ax.set_title(f"Time vs. IoU | {n} paired validation targets")
        ax.set_ylim(.84 if zoom else .60, .955)
        ax.set_xlim(0, max(r["mean_seconds"] for r in curve if r["method"] == "sft") * 1.6
                    if zoom else max(r["mean_seconds"] for r in curve) * 1.04)
        ax.legend(loc="lower right", fontsize=10)
        fig.subplots_adjust(bottom=.17)
        fig.text(.125, .035, note + "\nDiagnostics and snapshot I/O are excluded from the time axis; labels are SFT inference NFE.", fontsize=9)
        save_fig(output, fig, stem)
    names = ["Boundary complexity", "Small isolated features", "Fine foreground structures", "Narrow gaps / small clear details"]
    units = ["(Grid perimeter / area) / target value", "Island area <400 nm2 (% of mask area)",
             "Opening residual, disk radius 5 nm (%)", "Closing residual, disk radius 5 nm (%)"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6))
    for ax, field, title, ylabel in zip(axes.flat, FIELDS[1:], names, units):
        plot_metric(ax, field)
        ax.set(title=title, ylabel=ylabel)
        ax.set_xlim(0, max(r["mean_seconds"] for r in curve) * 1.04)
        ax.set_ylim(bottom=0)
    axes[0, 0].legend(fontsize=8.5, loc="best")
    fig.suptitle(f"Geometry vs. time | {n} paired validation targets", fontsize=15)
    fig.tight_layout(rect=(0, .11, 1, .95))
    fig.text(.08, .025, note + f"\nTV geometry recorded every step; mask PNG interval={reference.get('mask_save_every', 1)}, plus final."
             "\nSimulation-grid screening descriptors, not foundry MRC or shot counts. Lower complexity must be considered alongside fidelity.", fontsize=9)
    save_fig(output, fig, "time_geometry_metrics")
    cohort = dict(samples=selected, count=n, source_planned_count=len(samples),
                  analysis_selection_id=sha256(json.dumps(selected, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
                  source_selection_id=reference["sample_selection"]["selection_id"],
                  role="SFT validation used for best-checkpoint selection")
    provenance = dict(tv_run=tv.name, tv_status_at_capture=status, sft_runs=[str(p) for p in flow], cohort=cohort,
                      time_axis="TV optimization_seconds; SFT final seconds; both exclude snapshot diagnostics",
                      geometry=reference["geometry"], bootstrap=dict(samples=args.bootstrap_samples, seed=args.seed, interval="percentile95"),
                      verified_saved_tv_masks=mask_checks, inputs=inputs,
                      excluded=[dict(reason="TV targets not marked completed at capture", count=len(samples)-n)],
                      notes=["Stable completed per-target histories were read, not live rewritten aggregate CSVs.",
                             "No incomplete target or differing sample-size average is mixed into paired plots.",
                             "Independent NFE-budget runs use final outputs; intermediate RF endpoints are not separate NFE experiments.",
                             "Legacy 5-target and old recording-protocol curves are not mixed into the new paired cohort.",
                             "Source experiment files are unmodified; no GPU computation was started.",
                             "Run serially on an otherwise idle GPU for speed claims; this plotter cannot verify exclusive GPU occupancy."])
    (output / "paired_sample_manifest.json").write_text(json.dumps(cohort, indent=2) + "\n", encoding="utf-8")
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    result = dict(paired_samples=n, planned=len(samples), tv_status=status,
                          sft_points=[r for r in curve if r["method"] == "sft"],
                          tv_selected=[r for r in curve if r["method"] == "tv" and r["budget"] in (20,30,40,50,60,150)])
    (output / "analysis_output.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
