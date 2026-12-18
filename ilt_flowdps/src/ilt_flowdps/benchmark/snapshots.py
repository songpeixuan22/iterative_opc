"""Persist current hard masks and shared geometry without changing solver state."""

from time import perf_counter

import numpy as np

from ..data.validation import sha256
from ..physics.geometry import GeometryEvaluator
from .report import save_binary, write_csv


RECORDING_CONTRACT = dict(version=1, tv_record_every=1, flow_record_every_nfe=1,
                          masks="always", flow_state="post_tv_clean_endpoint_before_bridge",
                          time="optimization_excludes_snapshot_callbacks")


class SnapshotRecorder:
    def __init__(self, folder, target, pixel_nm=1.0, save_images=True, on_record=None,
                 *, save_every=1, final_step=None):
        if type(save_every) is not int or save_every <= 0:
            raise ValueError("save_every must be a positive integer")
        if final_step is not None and (type(final_step) is not int or final_step <= 0):
            raise ValueError("final_step must be a positive integer or None")
        self.folder = folder
        self.folder.mkdir(parents=True, exist_ok=True)
        self.geometry = GeometryEvaluator(target, pixel_nm)
        self.save_images = save_images
        self.on_record = on_record
        self.save_every = save_every
        self.final_step = final_step
        self.rows = []

    def __call__(self, row, hard, printed):
        begin = perf_counter()
        mask = hard.detach().cpu().numpy().astype(bool)
        metrics = self.geometry(mask)
        geometry_seconds = perf_counter() - begin
        saved = row["step"] % self.save_every == 0 or row["step"] == self.final_step
        mask_path, mask_hash = "", ""
        if saved:
            step = self.folder / "steps" / f"step_{row['step']:06d}"
            step.mkdir(parents=True, exist_ok=False)
            path = step / "mask.png"
            save_binary(path, mask)
            mask_path, mask_hash = path.relative_to(self.folder).as_posix(), sha256(path)
            if self.save_images:
                if hasattr(printed, "detach"):
                    printed = printed.detach().cpu().numpy()
                save_binary(step / "proxy_printed.png", np.asarray(printed, dtype=bool))
        item = dict(row, **metrics, geometry_seconds=geometry_seconds,
                    mask_saved=saved, mask_path=mask_path, mask_sha256=mask_hash)
        self.rows.append(item)
        write_csv(self.folder / "snapshots.csv", self.rows)
        if self.on_record:
            self.on_record(item)
        return item
