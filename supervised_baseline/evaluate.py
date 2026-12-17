"""Evaluate the supervised layout -> corrected-mask U-Net on val/test.

Reports two groups of metrics on full 800x800 images:

1. Mask agreement: feature IoU / Dice between predicted mask and the ILT
   corrected-mask PNG (the supervised target).
2. Printability (via the frozen Hopkins surrogate): feed the predicted mask
   into the surrogate forward model, compare the printed binary contour with
   the layout target (feature IoU, contour CD in nm).  Same numbers are
   reported for the ILT ground-truth mask and for the raw layout.

Example:
    python supervised_baseline/evaluate.py --split test
    python supervised_baseline/evaluate.py --split test --limit 100
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from train_unet import (GRID_SIZE, HERE, DEFAULT_LAYOUT_ROOT, DEFAULT_MASK_ROOT,
                        DEFAULT_SPLIT, load_binary_png, sample_paths)
from unet import UNet

REPO = HERE.parent
for extra in (REPO / "Hopkins", REPO / "ILT", REPO / "Hopkins_surrogate"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from hopkins_surrogate import HopkinsSurrogate  # noqa: E402
from ilt.utils.metrics import contour_mean_distance_nm  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",
                        type=Path,
                        default=HERE / "runs" / "unet_base32" / "best.pt")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--split-json", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--layout-root", type=Path, default=DEFAULT_LAYOUT_ROOT)
    parser.add_argument("--mask-root", type=Path, default=DEFAULT_MASK_ROOT)
    parser.add_argument("--limit", type=int, default=None,
                        help="evaluate only the first N images of the split")
    parser.add_argument("--skip-printability", action="store_true")
    parser.add_argument("--examples", type=int, default=4,
                        help="number of visual examples to save (0 = none)")
    parser.add_argument("--out", type=Path, default=None,
                        help="metrics json path (default: next to checkpoint)")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def _load_model(checkpoint_path: Path, device: torch.device):
    payload = torch.load(checkpoint_path, map_location="cpu",
                         weights_only=False)
    cfg = payload["model_config"]
    model = UNet(in_channels=cfg.get("in_channels", 1),
                 out_channels=cfg.get("out_channels", 1),
                 base_channels=cfg.get("base_channels", 32)).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, payload


def _iou_dice(pred: np.ndarray, target: np.ndarray):
    pred = pred > 0.5
    target = target > 0.5
    inter = float(np.logical_and(pred, target).sum())
    union = float(np.logical_or(pred, target).sum())
    denom = float(pred.sum() + target.sum())
    return inter / max(union, 1.0), 2.0 * inter / max(denom, 1.0)


def _save_example(path: Path, layout: np.ndarray, gt_mask: np.ndarray,
                  pred_mask: np.ndarray):
    def bw(binary):
        return np.where(binary > 0.5, 0, 255).astype(np.uint8)

    def rgb(binary):
        return np.repeat(bw(binary)[..., None], 3, axis=-1)

    layout_f = layout > 0.5
    gt_f = gt_mask > 0.5
    pred_f = pred_mask > 0.5
    diff = np.full((GRID_SIZE, GRID_SIZE, 3), 255, np.uint8)
    diff[gt_f & pred_f] = [0, 0, 0]      # black: both
    diff[gt_f & ~pred_f] = [255, 0, 0]   # red: GT only
    diff[~gt_f & pred_f] = [0, 0, 255]   # blue: prediction only
    panels = [rgb(layout), rgb(gt_mask), rgb(pred_mask), diff]
    combined = np.concatenate(panels, axis=1)
    image = Image.fromarray(combined).resize(
        (combined.shape[1] // 2, combined.shape[0] // 2), Image.NEAREST)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def main():
    args = parse_args()
    device = torch.device(
        args.device if args.device is not None
        else ("cuda:0" if torch.cuda.is_available() else "cpu"))

    splits = json.loads(args.split_json.read_text(encoding="utf-8"))
    indices = list(splits[args.split])
    if args.limit is not None:
        indices = indices[:args.limit]
    if not indices:
        raise SystemExit(f"empty split: {args.split}")

    model, payload = _load_model(args.checkpoint, device)
    print(f"checkpoint: {args.checkpoint} (epoch {payload.get('epoch')})",
          flush=True)
    print(f"split: {args.split}, {len(indices)} images, device: {device}",
          flush=True)

    surrogate = None
    if not args.skip_printability:
        surrogate = HopkinsSurrogate.from_pretrained(device=device)

    example_out = (args.out.parent if args.out is not None
                   else args.checkpoint.parent)
    if args.examples > 0:
        stride = max(1, len(indices) // args.examples)
        example_indices = set(indices[::stride][:args.examples])
    else:
        example_indices = set()

    use_amp = device.type == "cuda"
    rows = []
    started = time.perf_counter()
    for count, index in enumerate(indices, start=1):
        layout_path, mask_path = sample_paths(index, args.layout_root,
                                              args.mask_root)
        layout = load_binary_png(layout_path)
        gt_mask = load_binary_png(mask_path)

        x = torch.from_numpy(layout)[None, None].to(device)
        with torch.no_grad(), torch.amp.autocast(
                "cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        pred_mask = (torch.sigmoid(logits.float())[0, 0].cpu().numpy() > 0.5
                     ).astype(np.float32)
        mask_iou, mask_dice = _iou_dice(pred_mask, gt_mask)

        row = {"index": index, "mask_iou": mask_iou, "mask_dice": mask_dice}
        if surrogate is not None:
            target = layout  # ILT target: 1 = feature
            for name, mask_np in (("unet_mask", pred_mask),
                                  ("gt_mask", gt_mask),
                                  ("layout_baseline", layout)):
                printed = surrogate.predict(
                    torch.from_numpy(mask_np).to(device))["printed"]
                printed_np = printed.cpu().numpy().astype(np.float32)
                iou, _ = _iou_dice(printed_np, target)
                cd = contour_mean_distance_nm(printed_np, target,
                                              surrogate.pixel_size_nm)
                row[f"{name}_feature_iou"] = iou
                row[f"{name}_cd_nm"] = cd
        rows.append(row)

        if index in example_indices:
            _save_example(example_out / f"example_{args.split}_{index + 1:05d}.png",
                          layout, gt_mask, pred_mask)

        if count % 50 == 0 or count == len(indices):
            elapsed = time.perf_counter() - started
            print(f"[{count}/{len(indices)}] {elapsed:.1f}s "
                  f"mask IoU {np.mean([r['mask_iou'] for r in rows]):.4f}",
                  flush=True)

    def _mean(key):
        values = [r[key] for r in rows]
        return float(np.mean(values))

    metrics = {
        "checkpoint": str(args.checkpoint),
        "epoch": payload.get("epoch"),
        "split": args.split,
        "n_images": len(indices),
        "mapping": "layout -> corrected_mask (both 1=feature)",
        "mask": {
            "iou": _mean("mask_iou"),
            "dice": _mean("mask_dice"),
        },
    }
    if surrogate is not None:
        metrics["printability"] = {
            name: {
                "feature_iou": _mean(f"{name}_feature_iou"),
                "cd_nm": _mean(f"{name}_cd_nm"),
            }
            for name in ("unet_mask", "gt_mask", "layout_baseline")
        }
    out_path = (args.out if args.out is not None
                else args.checkpoint.parent / f"eval_{args.split}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\n=== summary ===")
    print(f"mask vs ILT GT : IoU {metrics['mask']['iou']:.4f} "
          f"Dice {metrics['mask']['dice']:.4f}")
    if "printability" in metrics:
        for name, values in metrics["printability"].items():
            print(f"{name:16s}: printed feature IoU "
                  f"{values['feature_iou']:.4f}, CD {values['cd_nm']:.3f} nm")
    print(f"metrics -> {out_path}")
    if example_indices:
        print(f"examples -> {example_out}")


if __name__ == "__main__":
    main()
