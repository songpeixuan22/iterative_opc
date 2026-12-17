"""Supervised U-Net baseline: layout (target pattern) -> ILT corrected mask.

Mapping direction (both binary PNGs, black = feature, pixel < 128 -> 1):
    input  : E:/diffusio4ilt_dataset/layout/png/layout_XXXXX.png         (target pattern)
    target : E:/diffusio4ilt_dataset/corrected_mask/png/mask_XXXXX.png   (optimized mask)

Simple data-driven baseline: BCE + Dice loss (shape agreement only), standard
U-Net, trained on random crops with dihedral augmentation.  The split is the
existing grouped 80/10/10 split (splits.json, 0-based sample indices; index i
maps to ``layout_{i+1:05d}.png`` / ``mask_{i+1:05d}.png``).

Example:
    python supervised_baseline/train_unet.py
    python supervised_baseline/train_unet.py --epochs 20 --batch-size 8 --crop-size 256
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from unet import UNet

HERE = Path(__file__).resolve().parent
DEFAULT_LAYOUT_ROOT = Path("E:/diffusio4ilt_dataset/layout/png")
DEFAULT_MASK_ROOT = Path("E:/diffusio4ilt_dataset/corrected_mask/png")
DEFAULT_SPLIT = HERE / "splits.json"
DEFAULT_OUT_DIR = HERE / "runs" / "unet_base32"
GRID_SIZE = 800


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a supervised U-Net: layout -> corrected mask")
    parser.add_argument("--layout-root", type=Path, default=DEFAULT_LAYOUT_ROOT)
    parser.add_argument("--mask-root", type=Path, default=DEFAULT_MASK_ROOT)
    parser.add_argument("--split-json", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--base-channels", type=int, default=32,
                        help="U-Net first-level channels (32 -> ~7.8M params)")
    parser.add_argument("--crop-size", type=int, default=256,
                        help="random training crop size (multiple of 16)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-images", type=int, default=100,
                        help="evenly spaced val images for per-epoch full-image check")
    parser.add_argument("--steps-per-epoch", type=int, default=None,
                        help="debug only: cap optimizer steps per epoch")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None,
                        help="default: cuda:0 if available else cpu")
    return parser.parse_args()


def load_binary_png(path: Path) -> np.ndarray:
    """Return float32 binary array: 1 = feature (black), 0 = clear (white)."""
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("L"))
    if pixels.shape != (GRID_SIZE, GRID_SIZE):
        raise ValueError(f"{path.name}: expected {GRID_SIZE}x{GRID_SIZE}, "
                         f"got {pixels.shape}")
    return (pixels < 128).astype(np.float32)


def sample_paths(index: int, layout_root: Path, mask_root: Path):
    suffix = f"{index + 1:05d}"
    return (layout_root / f"layout_{suffix}.png",
            mask_root / f"mask_{suffix}.png")


class PairCropDataset(Dataset):
    """Loads layout/mask PNG pairs and returns a random augmented crop."""

    def __init__(self, indices, layout_root: Path, mask_root: Path,
                 crop_size: int = 256, augment: bool = True):
        if crop_size % 16 != 0:
            raise ValueError("crop_size must be a multiple of 16 for the UNet")
        self.indices = list(indices)
        self.layout_root = layout_root
        self.mask_root = mask_root
        self.crop_size = crop_size
        self.augment = augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        layout_path, mask_path = sample_paths(
            self.indices[item], self.layout_root, self.mask_root)
        layout = load_binary_png(layout_path)
        mask = load_binary_png(mask_path)

        size = self.crop_size
        top = random.randrange(GRID_SIZE)
        left = random.randrange(GRID_SIZE)
        # wrap-around crop: the layout is a periodic unit cell, so every pixel
        # (including image borders) is sampled equally and with valid context.
        rows = (top + np.arange(size)) % GRID_SIZE
        cols = (left + np.arange(size)) % GRID_SIZE
        layout = layout[np.ix_(rows, cols)]
        mask = mask[np.ix_(rows, cols)]

        if self.augment:
            if random.random() < 0.5:
                layout, mask = layout[:, ::-1], mask[:, ::-1]
            if random.random() < 0.5:
                layout, mask = layout[::-1, :], mask[::-1, :]
            k = random.randrange(4)
            if k:
                layout, mask = np.rot90(layout, k), np.rot90(mask, k)

        layout = torch.from_numpy(np.ascontiguousarray(layout, dtype=np.float32))
        mask = torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32))
        return layout.unsqueeze(0), mask.unsqueeze(0)


def shape_loss(logits: torch.Tensor, target: torch.Tensor):
    """BCE + (1 - Dice): only shape agreement, no extra tuning weights."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    prob = torch.sigmoid(logits)
    dims = (1, 2, 3)
    intersection = (prob * target).sum(dims)
    denom = prob.sum(dims) + target.sum(dims)
    dice = ((2.0 * intersection + 1.0) / (denom + 1.0)).mean()
    return bce + (1.0 - dice), float(bce.detach()), float(dice.detach())


@torch.no_grad()
def evaluate_full_images(model, indices, layout_root: Path, mask_root: Path,
                         device: torch.device):
    """Full 800x800 inference; returns mean feature IoU and Dice."""
    model.eval()
    ious, dices = [], []
    autocast = torch.amp.autocast("cuda", dtype=torch.float16,
                                  enabled=device.type == "cuda")
    for index in indices:
        layout_path, mask_path = sample_paths(index, layout_root, mask_root)
        layout = torch.from_numpy(load_binary_png(layout_path))
        target = torch.from_numpy(load_binary_png(mask_path)) > 0.5
        x = layout[None, None].to(device)
        with autocast:
            logits = model(x)
        pred = torch.sigmoid(logits.float())[0, 0].cpu() > 0.5
        inter = (pred & target).sum().item()
        union = (pred | target).sum().item()
        ious.append(inter / max(union, 1))
        dices.append(2.0 * inter / max(pred.sum().item()
                                       + target.sum().item(), 1))
    model.train()
    return float(np.mean(ious)), float(np.mean(dices))


def save_checkpoint(path: Path, model, args, epoch: int, val_iou: float,
                    val_dice: float):
    payload = {
        "model_state": model.state_dict(),
        "model_config": {"in_channels": 1, "out_channels": 1,
                         "base_channels": args.base_channels},
        "mapping": "input=layout (1=feature) -> output=corrected_mask (1=feature)",
        "epoch": epoch,
        "val_iou": val_iou,
        "val_dice": val_dice,
        "args": {k: (str(v) if isinstance(v, Path) else v)
                 for k, v in vars(args).items()},
    }
    tmp = path.with_suffix(".tmp.pt")
    torch.save(payload, tmp)
    tmp.replace(path)


def main():
    args = parse_args()
    if args.crop_size % 16 != 0:
        raise SystemExit("--crop-size must be a multiple of 16")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(
        args.device if args.device is not None
        else ("cuda:0" if torch.cuda.is_available() else "cpu"))

    splits = json.loads(args.split_json.read_text(encoding="utf-8"))
    train_indices = list(splits["train"])
    val_indices = list(splits["val"])
    for root in (args.layout_root, args.mask_root):
        if not root.is_dir():
            raise SystemExit(f"missing data folder: {root}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device: {device} "
          f"({torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu'})",
          flush=True)
    print(f"train/val: {len(train_indices)}/{len(val_indices)} pairs", flush=True)
    print(f"mapping: layout (1=feature) -> corrected_mask (1=feature), "
          f"{GRID_SIZE}x{GRID_SIZE}", flush=True)

    train_set = PairCropDataset(train_indices, args.layout_root,
                                args.mask_root, crop_size=args.crop_size,
                                augment=True)
    train_loader = DataLoader(train_set, batch_size=args.batch_size,
                              shuffle=True, drop_last=True, num_workers=0)

    model = UNet(base_channels=args.base_channels).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"UNet base={args.base_channels}: {n_params:,} params "
          f"({n_params * 4 / 1e6:.1f} MB fp32)", flush=True)

    # evenly spaced full-image val subset for the per-epoch checkpoint selection
    stride = max(1, len(val_indices) // max(1, args.val_images))
    val_subset = val_indices[::stride][:args.val_images]

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=1e-4)
    steps_per_epoch = (args.steps_per_epoch if args.steps_per_epoch
                       else len(train_loader))
    total_steps = max(1, args.epochs * steps_per_epoch)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=1e-5)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    autocast = torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp)

    config_path = args.out_dir / "run_config.json"
    config_path.write_text(json.dumps({
        "mapping": "layout -> corrected_mask (both 1=feature)",
        "grid_size": GRID_SIZE,
        "layout_root": str(args.layout_root),
        "mask_root": str(args.mask_root),
        "split_json": str(args.split_json),
        "splits": {k: len(splits[k]) for k in ("train", "val", "test")},
        "model": {"type": "UNet", "base_channels": args.base_channels,
                  "params": n_params},
        "loss": "BCEWithLogits + (1 - soft Dice)",
        "args": {k: (str(v) if isinstance(v, Path) else v)
                 for k, v in vars(args).items()},
    }, indent=2), encoding="utf-8")
    history_path = args.out_dir / "history.jsonl"

    best_iou = -1.0
    model.train()
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        running_loss = 0.0
        running_bce = 0.0
        running_dice = 0.0
        n_seen = 0
        for step, (inputs, targets) in enumerate(train_loader, start=1):
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast:
                logits = model(inputs)
                loss, bce, dice = shape_loss(logits, targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += float(loss.detach())
            running_bce += bce
            running_dice += dice
            n_seen += 1
            if step % 100 == 0 or step == steps_per_epoch:
                lr_now = optimizer.param_groups[0]["lr"]
                print(f"  epoch {epoch:02d} step {step:4d}/{steps_per_epoch} "
                      f"loss {running_loss / n_seen:.4f} "
                      f"(bce {running_bce / n_seen:.4f}, "
                      f"dice {running_dice / n_seen:.4f}) "
                      f"lr {lr_now:.2e}", flush=True)
            if step >= steps_per_epoch:
                break

        val_iou, val_dice = evaluate_full_images(
            model, val_subset, args.layout_root, args.mask_root, device)
        elapsed = time.perf_counter() - epoch_start
        record = {
            "epoch": epoch,
            "train_loss": running_loss / max(1, n_seen),
            "train_bce": running_bce / max(1, n_seen),
            "train_dice": running_dice / max(1, n_seen),
            "val_iou": val_iou,
            "val_dice": val_dice,
            "val_images": len(val_subset),
            "seconds": round(elapsed, 1),
        }
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

        improved = val_iou > best_iou
        if improved:
            best_iou = val_iou
            save_checkpoint(args.out_dir / "best.pt", model, args, epoch,
                            val_iou, val_dice)
        save_checkpoint(args.out_dir / "last.pt", model, args, epoch,
                        val_iou, val_dice)
        print(f"epoch {epoch:02d}/{args.epochs} done {elapsed:.0f}s | "
              f"train loss {record['train_loss']:.4f} dice {record['train_dice']:.4f} | "
              f"val IoU {val_iou:.4f} Dice {val_dice:.4f} "
              f"{'* best' if improved else ''}", flush=True)

    print(f"finished. best val IoU {best_iou:.4f} -> {args.out_dir / 'best.pt'}",
          flush=True)


if __name__ == "__main__":
    main()
