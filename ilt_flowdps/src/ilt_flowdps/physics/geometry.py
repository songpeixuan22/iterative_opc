"""Shared CPU geometry screening; simulation-grid units, not foundry MRC."""

import math

import numpy as np
from scipy import ndimage


SUMMARY_FIELDS = ("relative_perimeter_density", "small_islands_lt400_area_pct",
                  "opening_residual_r5nm_pct", "closing_residual_r5nm_pct",
                  "area_ratio_to_target", "components_4", "holes_8")


def disk(radius):
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    return x * x + y * y <= radius * radius


def measure(mask, pixel_nm=1.0):
    if not math.isfinite(pixel_nm) or pixel_nm <= 0:
        raise ValueError("pixel_nm must be finite and positive")
    mask = np.asarray(mask, dtype=bool)
    area_pixels = int(mask.sum())
    if mask.ndim != 2:
        raise ValueError("Require a 2D binary mask")
    labels, count = ndimage.label(mask, structure=ndimage.generate_binary_structure(2, 1))
    sizes = np.bincount(labels.ravel())
    border = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    interior = np.ones(len(sizes), dtype=bool)
    interior[border] = False
    interior[0] = False
    bg, bg_count = ndimage.label(~mask, structure=ndimage.generate_binary_structure(2, 2))
    bg_sizes = np.bincount(bg.ravel())
    bg_border = np.unique(np.concatenate((bg[0], bg[-1], bg[:, 0], bg[:, -1])))
    holes = np.ones(len(bg_sizes), dtype=bool)
    holes[bg_border] = False
    holes[0] = False
    # Exact pixel-grid edge length, including mask/frame edges against clear exterior.
    edges = (np.count_nonzero(mask[1:] != mask[:-1]) + np.count_nonzero(mask[:, 1:] != mask[:, :-1])
             + mask[0].sum() + mask[-1].sum() + mask[:, 0].sum() + mask[:, -1].sum())
    area = area_pixels * pixel_nm**2
    perimeter = float(edges) * pixel_nm
    result = dict(area_nm2=area, feature_fraction=float(mask.mean()), perimeter_grid_nm=perimeter,
                  perimeter_density_per_nm=perimeter / area if area else None,
                  normalized_perimeter=perimeter**2 / (4 * math.pi * area) if area else None,
                  geometry_valid=bool(area_pixels and not mask.all()),
                  components_4=int(count), interior_components_4=int(interior.sum()),
                  holes_8=int(holes.sum()), euler_4_8=int(count - holes.sum()))
    for threshold in (100, 400, 1600):
        small = interior & (sizes * pixel_nm**2 < threshold)
        result[f"small_islands_lt{threshold}_count"] = int(small.sum())
        result[f"small_islands_lt{threshold}_area_pct"] = float(sizes[small].sum() / area_pixels * 100 if area_pixels else 0.)
        small_holes = holes & (bg_sizes * pixel_nm**2 < threshold)
        result[f"small_holes_lt{threshold}_count"] = int(small_holes.sum())
    for radius_nm in (5,):
        radius = int(round(radius_nm / pixel_nm))
        if radius < 1:
            raise ValueError("Morphology radius incompatible with grid")
        if min(mask.shape) <= 4 * radius:
            result[f"opening_residual_r{radius_nm}nm_pct"] = None
            result[f"closing_residual_r{radius_nm}nm_pct"] = None
            continue
        # EDT implements the same discrete Euclidean disk morphology in O(HW).
        eroded = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1] > radius
        opened = (ndimage.distance_transform_edt(~eroded) <= radius
                  if eroded.any() else np.zeros_like(mask))
        dilated = ndimage.distance_transform_edt(~mask) <= radius if mask.any() else mask.copy()
        closed = ndimage.distance_transform_edt(np.pad(dilated, 1))[1:-1, 1:-1] > radius
        # Exclude a 2r frame: no fabricated outside-mask geometry enters the score.
        core = (slice(2 * radius, -2 * radius), slice(2 * radius, -2 * radius))
        foreground, background = mask[core], ~mask[core]
        result[f"opening_residual_r{radius_nm}nm_pct"] = float(
            (foreground & ~opened[core]).sum() / foreground.sum() * 100) if foreground.any() else None
        result[f"closing_residual_r{radius_nm}nm_pct"] = float(
            (background & closed[core]).sum() / background.sum() * 100) if background.any() else None
    return result


def geometry_contract(pixel_nm=1.0):
    return dict(version=1, pixel_size_nm=pixel_nm, foreground_connectivity=4, background_connectivity=8,
                perimeter="grid_edges_with_clear_exterior", small_area_nm2=[100, 400, 1600],
                small_components="exclude_frame_touching", morphology_radius_nm=5,
                morphology_border="exclude_2r_frame", interpretation="geometry_screening_not_foundry_MRC")


class GeometryEvaluator:
    def __init__(self, target, pixel_nm=1.0):
        self.pixel_nm = pixel_nm
        self.target = measure(target, pixel_nm)

    def __call__(self, mask):
        result = measure(mask, self.pixel_nm)
        density = result["perimeter_density_per_nm"]
        target_density = self.target["perimeter_density_per_nm"]
        result["relative_perimeter_density"] = (density / target_density
            if density is not None and target_density else None)
        result["area_ratio_to_target"] = (result["area_nm2"] / self.target["area_nm2"]
            if self.target["area_nm2"] else None)
        if not result["geometry_valid"]:
            for key in result:
                if (key in ("perimeter_density_per_nm", "normalized_perimeter", "relative_perimeter_density")
                        or key.startswith(("opening_residual", "closing_residual"))
                        or (key.startswith("small_islands") and key.endswith("area_pct"))):
                    result[key] = None
        return result
