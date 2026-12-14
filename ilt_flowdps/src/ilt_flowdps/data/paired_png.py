"""Strict pairing of mask and target PNGs from two configurable roots."""

from pathlib import Path
import re

import numpy as np
from PIL import Image
import torch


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
