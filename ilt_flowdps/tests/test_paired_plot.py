"""CPU checks for frozen partial cohorts and plotting-contract rejection."""

from contextlib import redirect_stdout
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import unittest
import uuid

from ilt_flowdps.benchmark.plot_paired import FIELDS, main
from ilt_flowdps.benchmark.snapshots import RECORDING_CONTRACT


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class PairedPlotTests(unittest.TestCase):
    def setUp(self):
        self.root = Path("work/paired_plot_cpu_tests") / uuid.uuid4().hex
        self.tv = self.root / "tv"
        self.flow = [self.root / "nfe2", self.root / "nfe4"]
        samples = [dict(sample_id=str(i), dataset_index=i-1, noise_seed=i+42,
                        target_sha256=str(i)) for i in (1, 2, 3)]
        common = dict(samples=samples, sample_selection=dict(samples=samples, selection_id="same-selection"), geometry={"version": 1},
                      runtime={"device": "cpu"}, runtime_basis={}, gpu=None, power=None,
                      proxy_checkpoint_sha256="proxy", strict_proxy=True,
                      recording_contract=RECORDING_CONTRACT)
        write_json(self.tv / "run_config.json", dict(common, record_every=1,
                                                     optimizer=dict(iterations=2), mask_save_every=2))
        # Third target is in progress: no third history exists and it must not be read.
        write_json(self.tv / "run_status.json", dict(status="running", completed_samples=2))
        for i in (1, 2):
            folder = self.tv / "samples" / str(i)
            folder.mkdir(parents=True)
            (folder / "mask.png").write_bytes(b"saved-mask-checksum-fixture")
            rows = [dict(sample_id=str(i), dataset_index=i-1, step=step,
                         optimization_seconds=step*i, mask_saved=step == 2,
                         mask_path="mask.png" if step == 2 else "",
                         mask_sha256=sha256((folder/"mask.png").read_bytes()).hexdigest() if step == 2 else "",
                         **{field: .9 for field in FIELDS}) for step in (1, 2)]
            write_csv(folder / "history.csv", rows)
        for nfe, folder in zip((2, 4), self.flow):
            cfg = dict(common, inner_steps=3, training_inner_steps=3, training_flow_steps=8,
                       flow_steps=nfe, sft_checkpoint_sha256="same-sft", sft_step=24, proxy_tv={"steps": 3})
            write_json(folder / "run_config.json", cfg)
            write_json(folder / "run_status.json", dict(status="complete"))
            rows = []
            for i in (1, 2, 3):
                mask = folder / "sft" / str(i) / "mask.png"
                mask.parent.mkdir(parents=True)
                mask.write_bytes(b"saved-final-mask")
                values = {field: .9 if i < 3 else .1 for field in FIELDS if field != "iou"}
                rows.append(dict(model="sft", sample_id=str(i), dataset_index=i-1, noise_seed=i+42,
                                 rf_evaluations=nfe, optical_gradient_evaluations=nfe*3,
                                 seconds=nfe if i < 3 else 1000, feature_iou=.9 if i < 3 else .1,
                                 **values))
            write_csv(folder / "per_sample.csv", rows)

    def arguments(self):
        return ["--tv-run", str(self.tv), "--sft-runs", *map(str, self.flow),
                "--output", str(self.root / "analysis"), "--bootstrap-samples", "20"]

    def test_partial_cohort_is_frozen_and_full_sft_is_not_mixed_into_plot(self):
        with redirect_stdout(io.StringIO()):
            main(self.arguments())
        output = self.root / "analysis"
        provenance = json.loads((output / "provenance.json").read_text())
        self.assertEqual(provenance["cohort"]["count"], 2)
        self.assertEqual(provenance["verified_saved_tv_masks"], 2)
        with (output / "paired_curve_summary.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(int(row["samples"]) == 2 for row in rows))
        self.assertTrue(all(abs(float(row["mean_iou"]) - .9) < 1e-12 for row in rows))
        self.assertEqual([float(r["mean_seconds"]) for r in rows if r["method"] == "sft"], [2, 4])
        for name in ("time_iou", "time_iou_zoom", "time_geometry_metrics"):
            self.assertTrue((output / f"{name}.svg").is_file())
            self.assertTrue((output / f"{name}.png").is_file())

    def test_mismatched_recording_contract_is_rejected(self):
        path = self.flow[0] / "run_config.json"
        cfg = json.loads(path.read_text())
        cfg["recording_contract"]["version"] = "legacy"
        write_json(path, cfg)
        with self.assertRaisesRegex(ValueError, "timing/recording"):
            main(self.arguments())

    def test_duplicate_budgets_are_rejected(self):
        path = self.flow[1] / "run_config.json"
        cfg = json.loads(path.read_text())
        cfg["flow_steps"] = 2
        write_json(path, cfg)
        path = self.flow[1] / "per_sample.csv"
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            row.update(rf_evaluations=2, optical_gradient_evaluations=6)
        write_csv(path, rows)
        with self.assertRaisesRegex(ValueError, "Duplicate SFT NFE"):
            main(self.arguments())


if __name__ == "__main__":
    unittest.main()
