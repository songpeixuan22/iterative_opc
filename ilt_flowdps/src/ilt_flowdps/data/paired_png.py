"""Strict pairing of mask and target PNGs from two configurable roots."""

import hashlib
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


def _index_pngs(root, suffix, pairing):
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"PNG directory does not exist: {root}")
    paths = {}
    candidates = root.iterdir() if pairing == "number" else root.rglob("*")
    for path in sorted(candidates):
        if not path.is_file() or path.suffix.lower() != ".png":
            continue
        relative = path.relative_to(root)
        stem = relative.stem
        if suffix:
            if not stem.endswith(suffix):
                raise ValueError(f"PNG filename does not end with {suffix!r}: {path}")
            stem = stem[:-len(suffix)]
        if not stem:
            raise ValueError(f"Empty sample ID after removing suffix: {path}")
        if pairing == "number":
            match = re.search(r"([0-9]+)$", stem)
            if match is None:
                raise ValueError(f"PNG filename must end with a numeric sample ID: {path}")
            key = str(int(match.group(1)))
        else:
            key = relative.with_name(stem).as_posix()
        if key in paths:
            raise ValueError(f"Duplicate PNG sample ID {key!r}: {paths[key]} and {path}")
        paths[key] = path
    if not paths:
        raise ValueError(f"No PNG files found in {root}")
    return paths


def read_png(path, image_size, *, binary=False):
    """Read PNG pixel values in [0,1]; never resize or infer aerial calibration."""
    with Image.open(path) as image:
        if image.format != "PNG" or image.mode not in ("L", "1"):
            raise ValueError(f"Expected a grayscale 8-bit/binary PNG, got {image.mode}: {path}")
        if image.size != (image_size, image_size):
            raise ValueError(f"Expected {image_size}x{image_size} PNG, got {image.size}: {path}")
        array = np.array(image.convert("L"), dtype=np.uint8)
    if binary and not np.all((array == 0) | (array == 255)):
        raise ValueError(f"Expected binary black/white PNG, got gray pixels: {path}")
    return torch.from_numpy(array.astype(np.float32) / 255.0).unsqueeze(0)


class PairedPngDataset(Dataset):
    """Return signed feature-low masks and feature-high [0,1] target layouts.

    Numeric pairing matches final filename numbers in two flat directories,
    ignoring prefixes and leading zeros. Relative-path pairing is retained for
    API compatibility. Every PNG must have a partner; list order is never used.
    Masks are TV-optimized reference masks; targets are the desired layouts,
    not aerial images or the teacher masks' simulated prints.
    """

    def __init__(self, mask_dir, target_dir, *, image_size=800,
                 mask_suffix="", target_suffix="", binary_target=True, pairing="relative_path"):
        if type(image_size) is not int or image_size <= 0:
            raise ValueError("image_size must be a positive integer")
        if pairing not in ("number", "relative_path"):
            raise ValueError("pairing must be 'number' or 'relative_path'")
        masks = _index_pngs(mask_dir, mask_suffix, pairing)
        targets = _index_pngs(target_dir, target_suffix, pairing)
        sort_key = int if pairing == "number" else str
        missing = sorted(masks.keys() - targets.keys(), key=sort_key)
        extra = sorted(targets.keys() - masks.keys(), key=sort_key)
        if missing or extra:
            raise ValueError(f"Unpaired PNGs: missing targets={missing[:5]}, "
                             f"missing masks={extra[:5]}")
        self.image_size = image_size
        self.binary_target = binary_target
        self.pairing = pairing
        self.ids = sorted(masks, key=sort_key)
        self.pairs = [(masks[key], targets[key]) for key in self.ids]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        mask_path, target_path = self.pairs[index]
        mask = read_png(mask_path, self.image_size, binary=True)
        target = read_png(target_path, self.image_size, binary=self.binary_target)
        return dict(image=mask * 2.0 - 1.0, target=1.0 - target,
                    sample_id=self.ids[index], mask_path=str(mask_path),
                    target_path=str(target_path))

    def fingerprint(self):
        """Content-based portable identity for frozen splits and resume checks."""
        digest = hashlib.sha256()
        settings = dict(image_size=self.image_size, binary_target=self.binary_target,
                        mask_encoding="signed-feature-low", pairing=self.pairing, ids=self.ids)
        digest.update(json.dumps(settings, sort_keys=True).encode("utf-8"))
        for pair in self.pairs:
            for path in pair:
                digest.update(hashlib.sha256(path.read_bytes()).digest())
        return digest.hexdigest()
