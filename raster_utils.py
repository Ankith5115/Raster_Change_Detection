"""
raster_utils.py
Core GIS logic for raster change detection:
  - resolving file / folder inputs
  - loading rasters (GeoTIFF, IMG, PNG, JPG ... anything GDAL/rasterio reads)
  - aligning the "new" raster onto the "old" raster's grid (reproject / resample)
  - computing per-pixel change
  - producing display images (RGB stretch + diverging change map)
  - computing per-raster and change statistics
  - writing outputs (change GeoTIFF, change PNG, stats JSON)

All heavy numerics use masked arrays so that nodata pixels never pollute
stretches, differences or statistics.
"""

from __future__ import annotations

import os
import json
import math

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
import matplotlib

from PIL import Image

# Raster extensions we will surface when the user points at a folder.
RASTER_EXTS = {
    ".tif", ".tiff", ".img", ".jp2", ".png", ".jpg", ".jpeg",
    ".bmp", ".gif", ".vrt", ".dem", ".asc", ".hgt", ".nc",
}


# --------------------------------------------------------------------------- #
#  Input resolution
# --------------------------------------------------------------------------- #
def is_raster_file(path: str) -> bool:
    return os.path.isfile(path) and os.path.splitext(path)[1].lower() in RASTER_EXTS


def list_rasters(path: str) -> list[str]:
    """Return a sorted list of raster files for a file OR a folder path."""
    path = os.path.expanduser(os.path.expandvars(path.strip().strip('"')))
    if os.path.isfile(path):
        return [path]
    if os.path.isdir(path):
        out = []
        for name in sorted(os.listdir(path)):
            full = os.path.join(path, name)
            if is_raster_file(full):
                out.append(full)
        return out
    return []


# --------------------------------------------------------------------------- #
#  Loading
# --------------------------------------------------------------------------- #
def load_raster(path: str) -> dict:
    """Open a raster and return everything downstream code needs."""
    with rasterio.open(path) as src:
        data = src.read(masked=True).astype("float64")  # (bands, H, W) masked
        crs = src.crs
        transform = src.transform
        profile = src.profile
        bounds = src.bounds
        try:
            units = crs.linear_units if crs else None
        except Exception:
            units = None

    px_w = abs(transform.a)
    px_h = abs(transform.e)
    return {
        "path": path,
        "name": os.path.basename(path),
        "data": data,
        "bands": data.shape[0],
        "height": data.shape[1],
        "width": data.shape[2],
        "crs": crs,
        "transform": transform,
        "profile": profile,
        "bounds": bounds,
        "px_w": px_w,
        "px_h": px_h,
        "px_area": px_w * px_h,
        "units": units or "map units",
    }


# --------------------------------------------------------------------------- #
#  Alignment  (put NEW onto OLD's grid)
# --------------------------------------------------------------------------- #
def _grids_match(ref: dict, tgt: dict) -> bool:
    return (
        ref["width"] == tgt["width"]
        and ref["height"] == tgt["height"]
        and ref["transform"].almost_equals(tgt["transform"])
    )


def align_to(ref: dict, tgt: dict) -> np.ma.MaskedArray:
    """Resample tgt['data'] onto ref's grid. Returns a masked array."""
    if _grids_match(ref, tgt):
        return tgt["data"]

    bands = tgt["bands"]
    out = np.ma.masked_all((bands, ref["height"], ref["width"]), dtype="float64")

    have_geo = ref["crs"] and tgt["crs"]
    for b in range(bands):
        src_band = tgt["data"][b].filled(np.nan).astype("float64")
        if have_geo:
            dst = np.full((ref["height"], ref["width"]), np.nan, dtype="float64")
            reproject(
                source=src_band,
                destination=dst,
                src_transform=tgt["transform"],
                src_crs=tgt["crs"],
                dst_transform=ref["transform"],
                dst_crs=ref["crs"],
                src_nodata=np.nan,
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
        else:
            # No georeferencing: fall back to a plain bilinear pixel resize.
            img = Image.fromarray(src_band)
            dst = np.array(img.resize((ref["width"], ref["height"]), Image.BILINEAR))
        out[b] = np.ma.masked_invalid(dst)
    return out


# --------------------------------------------------------------------------- #
#  Change detection
# --------------------------------------------------------------------------- #
def intensity(data: np.ma.MaskedArray) -> np.ma.MaskedArray:
    """Collapse a (bands,H,W) masked array to a single-band intensity (H,W)."""
    if data.shape[0] == 1:
        return data[0]
    return data.mean(axis=0)


def compute_change(old: dict, new_data_aligned: np.ma.MaskedArray) -> np.ma.MaskedArray:
    """
    Image Differencing: absolute change of pixel intensity |new - old|, on the old grid.
    A combined mask hides any pixel that is nodata in either raster.
    """
    old_i = intensity(old["data"])
    new_i = intensity(new_data_aligned)
    diff = np.abs(new_i.astype("float64") - old_i.astype("float64"))
    combined_mask = np.ma.getmaskarray(old_i) | np.ma.getmaskarray(new_i)
    return np.ma.array(diff, mask=combined_mask)


# --------------------------------------------------------------------------- #
#  Display images
# --------------------------------------------------------------------------- #
def _stretch(band: np.ma.MaskedArray, p=(2, 98)) -> np.ndarray:
    valid = band.compressed()
    if valid.size == 0:
        return np.zeros(band.shape, dtype="float64")
    lo, hi = np.percentile(valid, p)
    if hi <= lo:
        hi = lo + 1.0
    scaled = (band.filled(lo) - lo) / (hi - lo)
    return np.clip(scaled, 0.0, 1.0)


def to_display_image(data: np.ma.MaskedArray) -> np.ndarray:
    """Percentile-stretched uint8 RGB preview. 3+ bands -> true/false colour."""
    if data.shape[0] >= 3:
        rgb = np.dstack([_stretch(data[i]) for i in range(3)])
    else:
        g = _stretch(data[0])
        rgb = np.dstack([g, g, g])
    img = (rgb * 255).astype("uint8")
    # paint masked pixels dark so nodata reads as "no image"
    mask = np.ma.getmaskarray(data).any(axis=0)
    img[mask] = (18, 18, 24)
    return img


def change_display_image(diff: np.ma.MaskedArray, threshold: float) -> np.ndarray:
    """
    Sequential change map: dark = no change, yellow→red = increasing change magnitude.
    Pixels whose change <= threshold are shown near-white (unchanged).
    Masked/nodata pixels are dark grey.
    """
    valid = diff.compressed()
    if valid.size:
        lim = max(np.percentile(valid, 98), 1e-9)
    else:
        lim = 1.0

    norm = np.clip(diff.filled(0.0) / lim, 0.0, 1.0)
    cmap = matplotlib.colormaps["YlOrRd"]
    rgba = cmap(norm)
    rgb = (rgba[..., :3] * 255).astype("uint8")

    # de-emphasise sub-threshold pixels toward white
    if threshold > 0:
        below = diff.filled(0.0) <= threshold
        rgb[below] = (245, 245, 245)

    rgb[np.ma.getmaskarray(diff)] = (40, 40, 48)
    return rgb


# --------------------------------------------------------------------------- #
#  Statistics
# --------------------------------------------------------------------------- #
def raster_stats(r: dict) -> dict:
    vals = r["data"].compressed()
    total = r["bands"] * r["height"] * r["width"]
    valid = vals.size
    return {
        "File": r["name"],
        "Dimensions": f'{r["width"]} × {r["height"]} px',
        "Bands": r["bands"],
        "CRS": str(r["crs"]) if r["crs"] else "none",
        "Pixel size": f'{r["px_w"]:.4g} × {r["px_h"]:.4g} {r["units"]}',
        "Min": f"{vals.min():.4g}" if valid else "n/a",
        "Max": f"{vals.max():.4g}" if valid else "n/a",
        "Mean": f"{vals.mean():.4g}" if valid else "n/a",
        "Std": f"{vals.std():.4g}" if valid else "n/a",
        "NoData": f"{100 * (1 - valid / total):.2f} %",
    }


def change_stats(diff: np.ma.MaskedArray, ref: dict, threshold: float) -> dict:
    vals = diff.compressed()
    total = diff.size
    valid = vals.size
    if valid == 0:
        return {"Note": "No overlapping valid pixels between the two rasters."}

    changed_mask = vals > threshold
    changed = int(changed_mask.sum())

    area_per_px = ref["px_area"]
    changed_area = changed * area_per_px
    unit = ref["units"]
    area_str = f"{changed_area:.4g} {unit}²" if unit != "map units" else f"{changed_area:.4g} px-units"

    return {
        "Valid pixels": f"{valid:,}",
        "Changed pixels": f"{changed:,}",
        "% changed": f"{100 * changed / valid:.2f} %",
        "Mean change": f"{vals.mean():.4g}",
        "Max change": f"{vals.max():.4g}",
        "Min change": f"{vals.min():.4g}",
        "Std of change": f"{vals.std():.4g}",
        "Changed area": area_str,
    }


def describe_change(diff: np.ma.MaskedArray, ref: dict, threshold: float) -> str:
    """A short plain-language summary of what changed between the two rasters."""
    vals = diff.compressed()
    valid = vals.size
    if valid == 0:
        return "The two rasters share no overlapping valid pixels, so no change could be measured."

    changed = int((vals > threshold).sum())
    pct = 100 * changed / valid

    # --- overall extent ---
    if pct < 1:
        extent = "Almost no change"
    elif pct < 5:
        extent = "Minor, localized change"
    elif pct < 20:
        extent = "Moderate change"
    elif pct < 50:
        extent = "Substantial change"
    else:
        extent = "Extensive, scene-wide change"

    # --- magnitude ---
    mean_change = float(vals.mean())
    max_change = float(vals.max())
    magnitude = (f"The average change magnitude is {mean_change:.3g} value units, "
                 f"peaking at {max_change:.3g}.")

    # --- spatial concentration (3x3 grid of changed-pixel density) ---
    changed_2d = diff.filled(0.0) > threshold
    h, w = changed_2d.shape
    rows = np.array_split(np.arange(h), 3)
    cols = np.array_split(np.arange(w), 3)
    grid = np.zeros((3, 3))
    for i, rr in enumerate(rows):
        for j, cc in enumerate(cols):
            block = changed_2d[rr[0]:rr[-1] + 1, cc[0]:cc[-1] + 1]
            grid[i, j] = block.mean() if block.size else 0.0
    row_names = ["top", "middle", "bottom"]
    col_names = ["left", "center", "right"]
    gi, gj = np.unravel_index(np.argmax(grid), grid.shape)
    peak, avg = grid[gi, gj], grid.mean()
    if changed == 0 or avg == 0:
        location = ""
    elif peak > 2.0 * avg:
        where = "center" if (gi, gj) == (1, 1) else f"{row_names[gi]}-{col_names[gj]}".replace("middle-", "").replace("-center", "")
        location = f" The change is concentrated toward the {where} of the scene."
    else:
        location = " The change is spread fairly evenly across the scene."

    # --- area, when georeferenced ---
    area_note = ""
    if ref["units"] != "map units":
        area = changed * ref["px_area"]
        area_note = f" That covers about {area:.4g} {ref['units']}²."

    return f"{extent}. {magnitude}{area_note}{location}"


# --------------------------------------------------------------------------- #
#  Area change  (object appearance / disappearance detection)
# --------------------------------------------------------------------------- #
def change_magnitude(old: dict, new_aligned: np.ma.MaskedArray) -> np.ma.MaskedArray:
    """
    Per-pixel magnitude of change, used to find where objects appeared/vanished.
    Multi-band rasters use the Euclidean distance across all bands (captures
    colour / texture change strongly); single-band uses absolute difference.
    """
    o = old["data"]
    n = new_aligned
    if o.shape[0] == n.shape[0] and o.shape[0] > 1:
        diff = n.astype("float64") - o.astype("float64")
        mag = np.sqrt((diff ** 2).sum(axis=0))
        mask = np.ma.getmaskarray(diff).any(axis=0)
    else:
        oi = intensity(o)
        ni = intensity(n)
        mag = np.abs(ni.astype("float64") - oi.astype("float64"))
        mask = np.ma.getmaskarray(oi) | np.ma.getmaskarray(ni)
    return np.ma.array(mag, mask=mask)


def _segment_meanshift(
    rgb_u8: np.ndarray,
    valid_mask: np.ndarray,
    spatial_radius: float,
    color_radius: float,
    min_segment_px: int,
    max_working_dim: int = 800,
) -> np.ndarray:
    """
    Segment an 8-bit RGB image via mean-shift + per-quantized-color
    connected-component labelling. Returns (H,W) int32 label map where 0=invalid.
    """
    import cv2

    h, w = rgb_u8.shape[:2]
    scale_down = False
    if max(h, w) > max_working_dim:
        scale_down = True
        s = max_working_dim / max(h, w)
        w2, h2 = int(w * s), int(h * s)
        img_w = cv2.resize(rgb_u8, (w2, h2), interpolation=cv2.INTER_AREA)
        valid_w = cv2.resize(
            valid_mask.astype("uint8"), (w2, h2), interpolation=cv2.INTER_NEAREST
        ).astype(bool)
    else:
        img_w = rgb_u8
        valid_w = valid_mask

    fill_color = np.median(img_w[valid_w], axis=0) if valid_w.any() else np.array([0, 0, 0], dtype="uint8")
    img_w = np.where(valid_w[..., None], img_w, fill_color.astype("uint8"))

    smoothed = cv2.pyrMeanShiftFiltering(
        np.ascontiguousarray(img_w),
        sp=int(spatial_radius),
        sr=int(color_radius),
    )

    bucket = max(4, int(color_radius) // 2)
    q = smoothed.astype("int32") // bucket
    q_key = q[..., 0] * 4096 + q[..., 1] * 64 + q[..., 2]
    q_key[~valid_w] = -1

    unique_colors = np.unique(q_key)
    unique_colors = unique_colors[unique_colors != -1]

    for retry in range(4):
        if unique_colors.size <= 500:
            break
        bucket = bucket * 2
        q = smoothed.astype("int32") // bucket
        q_key = q[..., 0] * 4096 + q[..., 1] * 64 + q[..., 2]
        q_key[~valid_w] = -1
        unique_colors = np.unique(q_key)
        unique_colors = unique_colors[unique_colors != -1]

    kernel3 = np.ones((3, 3), np.uint8)
    labels_w = np.zeros(q_key.shape, dtype="int32")
    next_id = 1
    sizes = [0]

    for key in unique_colors:
        color_mask = (q_key == key).astype("uint8")
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, kernel3)
        n_comp, comp_lbl = cv2.connectedComponents(color_mask, connectivity=8)
        for cid in range(1, n_comp):
            comp_mask = (comp_lbl == cid) & valid_w
            if not comp_mask.any():
                continue
            labels_w[comp_mask] = next_id
            sizes.append(int(comp_mask.sum()))
            next_id += 1

    leftover = (labels_w == 0) & valid_w
    if leftover.any():
        n_comp, comp_lbl = cv2.connectedComponents(leftover.astype("uint8"), connectivity=8)
        for cid in range(1, n_comp):
            m = comp_lbl == cid
            labels_w[m] = next_id
            sizes.append(int(m.sum()))
            next_id += 1

    sizes = np.array(sizes)
    small_ids = set(np.nonzero(sizes < min_segment_px)[0].tolist()) - {0}
    if small_ids:
        labels16 = labels_w.astype("uint16")
        is_small = np.isin(labels16, np.array(sorted(small_ids), dtype="uint16"))
        labels16[is_small] = 0
        unresolved = is_small.copy()
        iters = int(min(15, max(3, math.sqrt(min_segment_px) + 2)))
        for _ in range(iters):
            if not unresolved.any():
                break
            grown = cv2.dilate(labels16, kernel3)
            labels16[unresolved] = grown[unresolved]
            unresolved = (labels16 == 0) & valid_w
        labels16[unresolved] = labels_w.astype("uint16")[unresolved]
        labels_w = labels16.astype("int32")

    if scale_down:
        labels_full = cv2.resize(labels_w, (w, h), interpolation=cv2.INTER_NEAREST)
    else:
        labels_full = labels_w

    labels_full[~valid_mask] = 0
    return labels_full.astype("int32")


def _union_labels(labels_old: np.ndarray, labels_new: np.ndarray) -> np.ndarray:
    """Union two segmentations into elementary objects."""
    old64 = labels_old.astype("int64")
    new64 = labels_new.astype("int64")
    combo = old64 * (int(new64.max()) + 1) + new64
    combo[(labels_old == 0) | (labels_new == 0)] = -1
    _, inverse = np.unique(combo, return_inverse=True)
    return inverse.reshape(combo.shape).astype("int32")


def _object_stats(
    old: dict, new_aligned: np.ma.MaskedArray, union_labels: np.ndarray
) -> dict:
    """Compute per-object statistics (area, centroid, mean values, change)."""
    flat = union_labels.ravel()
    n_obj = int(flat.max()) + 1
    if n_obj <= 1:
        return {"n_obj": n_obj}

    counts = np.bincount(flat, minlength=n_obj).astype("float64")

    old_i, new_i = intensity(old["data"]), intensity(new_aligned)
    signed = compute_change(old, new_aligned)
    mag = change_magnitude(old, new_aligned)

    def per_obj_mean(arr):
        s = np.bincount(
            flat, weights=np.ma.filled(arr, 0.0).ravel(), minlength=n_obj
        )
        return np.divide(s, counts, out=np.zeros(n_obj), where=counts > 0)

    rows, cols = np.indices(union_labels.shape)
    return {
        "n_obj": n_obj,
        "area_px": counts.astype("int64"),
        "centroid_col": per_obj_mean(np.ma.array(cols)),
        "centroid_row": per_obj_mean(np.ma.array(rows)),
        "mean_old": per_obj_mean(old_i),
        "mean_new": per_obj_mean(new_i),
        "mean_change": per_obj_mean(signed),
        "magnitude": per_obj_mean(mag),
    }


def _shape_metrics(mask: np.ndarray) -> dict:
    """
    Rough footprint-shape descriptors for one change blob.

    Man-made structures (buildings, pads, roads) tend to be compact and
    box-like: they fill their minimum bounding rectangle well and are close
    to convex. Natural change (vegetation, water, shadow) tends to be
    irregular. This is a heuristic, not a classifier.
    """
    import cv2

    contours, _ = cv2.findContours(mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {"rectangularity": 0.0, "solidity": 0.0, "aspect_ratio": 1.0}
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area <= 0:
        return {"rectangularity": 0.0, "solidity": 0.0, "aspect_ratio": 1.0}
    (_, (rw, rh), _) = cv2.minAreaRect(c)
    rect_area = rw * rh
    hull_area = cv2.contourArea(cv2.convexHull(c))
    long_side, short_side = max(rw, rh), max(min(rw, rh), 1e-6)
    return {
        "rectangularity": float(min(area / rect_area, 1.0)) if rect_area > 0 else 0.0,
        "solidity": float(min(area / hull_area, 1.0)) if hull_area > 0 else 0.0,
        "aspect_ratio": float(long_side / short_side),
    }


def _is_structure_like(shape: dict) -> bool:
    return (
        shape["rectangularity"] >= 0.55
        and shape["solidity"] >= 0.85
        and shape["aspect_ratio"] <= 4.0
    )


def _classify_regions(regions: list[dict], max_move_px: float) -> None:
    """
    Pair up 'lost' and 'gained' regions that are close together, similar in
    size, and similar in shape, and flag them as a single structure having
    moved rather than an independent disappearance + appearance. Only pairs
    where at least one side looks man-made (is_structure) are called 'moved',
    so seasonal vegetation blobs of similar size aren't mislabelled as moved
    structures. Remaining regions are labelled collapsed/new when their
    footprint looks man-made, or the generic removed/appeared otherwise.
    """
    lost = [r for r in regions if r["sign"] == "lost"]
    gained = [r for r in regions if r["sign"] == "gained"]
    used_gained_ids = set()

    for lr in lost:
        best, best_score = None, None
        for gr in gained:
            if gr["id"] in used_gained_ids:
                continue
            # a "moved structure" must actually involve a structure
            if not (lr["is_structure"] or gr["is_structure"]):
                continue
            dist = math.hypot(lr["centroid"][0] - gr["centroid"][0],
                               lr["centroid"][1] - gr["centroid"][1])
            if dist <= 1e-6 or dist > max_move_px:
                continue
            area_ratio = min(lr["area_px"], gr["area_px"]) / max(lr["area_px"], gr["area_px"])
            if area_ratio < 0.4:
                continue
            score = (dist / max_move_px) + (1.0 - area_ratio)
            if best_score is None or score < best_score:
                best, best_score = gr, score
        if best is not None:
            dist = math.hypot(lr["centroid"][0] - best["centroid"][0],
                               lr["centroid"][1] - best["centroid"][1])
            lr["category"] = "moved"
            best["category"] = "moved"
            lr["moved_to"] = best["centroid"]
            best["moved_from"] = lr["centroid"]
            lr["move_distance_px"] = dist
            best["move_distance_px"] = dist
            used_gained_ids.add(best["id"])

    for r in regions:
        if "category" in r:
            continue
        if r["sign"] == "lost":
            r["category"] = "collapsed" if r["is_structure"] else "removed"
        else:
            r["category"] = "new" if r["is_structure"] else "appeared"


def compute_area_change(
    old: dict,
    new_aligned: np.ma.MaskedArray,
    threshold: float = 0.0,
    min_area_px: int = 25,
    max_move_px: float | None = None,
    spatial_radius: float = 15,
    color_radius: float = 25,
) -> dict:
    """
    True object-based change detection (OBCD): segment old and new rasters
    independently via mean-shift, union the segmentations into elementary objects,
    compute per-object statistics, threshold on object-level magnitude, classify
    shape/sign/category.
    """
    import cv2

    valid = ~(np.ma.getmaskarray(old["data"]).any(axis=0)
              | np.ma.getmaskarray(new_aligned).any(axis=0))

    old_rgb = to_display_image(old["data"])
    new_rgb = to_display_image(new_aligned)

    min_segment_px = max(9, min_area_px // 2)
    labels_old = _segment_meanshift(old_rgb, valid, spatial_radius, color_radius, min_segment_px)
    labels_new = _segment_meanshift(new_rgb, valid, spatial_radius, color_radius, min_segment_px)

    union = _union_labels(labels_old, labels_new)
    stats = _object_stats(old, new_aligned, union)

    regions = []
    kept = np.zeros(union.shape, dtype="int32")
    n_obj = stats.get("n_obj", 1)
    thr = 0.0

    if n_obj > 1:
        mags = stats["magnitude"][1:]
        thr = float(threshold) if threshold and threshold > 0 else (
            float(mags.mean() + 2.0 * mags.std()) if mags.size else 0.0
        )
        next_id = 1
        for i in range(1, n_obj):
            if stats["magnitude"][i] <= thr or stats["area_px"][i] < min_area_px:
                continue
            mask = union == i
            shape = _shape_metrics(mask)
            x, y, w, h = cv2.boundingRect(mask.astype("uint8"))
            mean_signed = float(stats["mean_change"][i])
            regions.append({
                "id": next_id,
                "area_px": int(stats["area_px"][i]),
                "area_units": float(stats["area_px"][i] * old["px_area"]),
                "sign": "gained" if mean_signed >= 0 else "lost",
                "mean_change": mean_signed,
                "mean_old": float(stats["mean_old"][i]),
                "mean_new": float(stats["mean_new"][i]),
                "bbox": [x, y, w, h],
                "centroid": [float(stats["centroid_col"][i]), float(stats["centroid_row"][i])],
                "shape": shape,
                "is_structure": _is_structure_like(shape),
            })
            kept[mask] = next_id
            next_id += 1

    regions.sort(key=lambda r: r["area_px"], reverse=True)

    if max_move_px is None:
        max_move_px = 0.2 * math.hypot(old["width"], old["height"])
    _classify_regions(regions, max_move_px)

    return {
        "threshold": thr,
        "labels": kept,
        "regions": regions,
        "num_objects": len(regions),
        "px_area": old["px_area"],
        "units": old["units"],
        "max_move_px": max_move_px,
    }


def _area_str(px: int, ref: dict) -> str:
    if ref["units"] != "map units":
        return f"{px * ref['px_area']:.4g} {ref['units']}²"
    return f"{px:,} px"


# RGB per region category
_CATEGORY_COLORS = {
    "moved": (255, 150, 30),                  # orange — flagged: structure moved
    "collapsed": (220, 30, 30),                # red — flagged: structure lost
    "new": (30, 180, 70),                      # green — flagged: structure built
    "removed": (235, 120, 120),                # dim red — generic loss
    "appeared": (140, 220, 150),                # dim green — generic gain
}
_STRUCTURE_CATEGORIES = {"moved", "collapsed", "new"}


def area_change_image(new_aligned: np.ma.MaskedArray, result: dict) -> np.ndarray:
    """Overlay detected change objects on a dimmed view of the new raster.

    Regions flagged as man-made structures (moved/collapsed/new) get a
    bolder outline; moved structures also get an arrow from their old
    position to their new one.
    """
    import cv2

    base = (to_display_image(new_aligned).astype("float64") * 0.5).astype("uint8")
    labels = result["labels"]
    for r in result["regions"]:
        color = _CATEGORY_COLORS[r["category"]]
        mask = (labels == r["id"]).astype("uint8")
        sel = mask.astype(bool)
        base[sel] = (0.45 * np.array(color) + 0.55 * base[sel]).astype("uint8")
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        thickness = 3 if r["category"] in _STRUCTURE_CATEGORIES else 2
        cv2.drawContours(base, contours, -1, color, thickness)

        if r["category"] == "moved" and r["sign"] == "lost":
            pt1 = tuple(int(v) for v in r["centroid"])
            pt2 = tuple(int(v) for v in r["moved_to"])
            cv2.arrowedLine(base, pt1, pt2, _CATEGORY_COLORS["moved"], 2, tipLength=0.15)
    return base


def area_change_stats(result: dict, ref: dict) -> dict:
    regions = result["regions"]
    if not regions:
        return {
            "Detection threshold": f"{result['threshold']:.4g}",
            "Change objects": "0",
            "Note": "No area changes above the current threshold / minimum size.",
        }
    total_px = sum(r["area_px"] for r in regions)
    by_cat = {}
    for r in regions:
        by_cat.setdefault(r["category"], []).append(r)

    def cat_str(name: str) -> str:
        items = by_cat.get(name, [])
        if not items:
            return "0"
        px = sum(r["area_px"] for r in items)
        return f"{len(items)} obj · {_area_str(px, ref)}"

    moved = by_cat.get("moved", [])
    moved_pairs = len(moved) // 2
    moved_str = (f"{moved_pairs} structure{'s' if moved_pairs != 1 else ''} · "
                 f"{_area_str(sum(r['area_px'] for r in moved), ref)}") if moved else "0"

    return {
        "Detection threshold": f"{result['threshold']:.4g}",
        "Max move distance": f"{result['max_move_px']:.4g} px",
        "Change objects": f"{len(regions):,}",
        "Total changed area": _area_str(total_px, ref),
        "Moved structures": moved_str,
        "Collapsed structures": cat_str("collapsed"),
        "New structures": cat_str("new"),
        "Other removed": cat_str("removed"),
        "Other appeared": cat_str("appeared"),
        "Largest object": _area_str(regions[0]["area_px"], ref),
        "Smallest object": _area_str(regions[-1]["area_px"], ref),
    }


def describe_area_change(result: dict, ref: dict) -> str:
    regions = result["regions"]
    if not regions:
        return ("No distinct area changes were detected above the current threshold. "
                "Try lowering the change threshold or the minimum object size.")
    n = len(regions)
    total_px = sum(r["area_px"] for r in regions)

    moved = [r for r in regions if r["category"] == "moved" and r["sign"] == "lost"]
    collapsed = [r for r in regions if r["category"] == "collapsed"]
    new_built = [r for r in regions if r["category"] == "new"]
    removed = [r for r in regions if r["category"] == "removed"]
    appeared = [r for r in regions if r["category"] == "appeared"]

    def plural(count: int) -> str:
        return "s" if count != 1 else ""

    def verb(count: int, base: str) -> str:
        # "have"/"were" for plural (or zero), "has"/"was" for exactly one
        return {"have": "has", "were": "was"}[base] if count == 1 else base

    parts = [f"Detected {n} distinct change area{plural(n)} "
             f"covering {_area_str(total_px, ref)} in total."]
    if moved:
        avg_dist = sum(r["move_distance_px"] for r in moved) / len(moved)
        parts.append(f"{len(moved)} man-made structure{plural(len(moved))} "
                     f"{verb(len(moved), 'have')} apparently moved "
                     f"(avg. {avg_dist:.0f} px between old and new positions).")
    if collapsed:
        parts.append(f"{len(collapsed)} structure{plural(len(collapsed))} "
                     f"{verb(len(collapsed), 'have')} apparently collapsed or been demolished "
                     f"({_area_str(sum(r['area_px'] for r in collapsed), ref)}).")
    if new_built:
        parts.append(f"{len(new_built)} new structure{plural(len(new_built))} "
                     f"{verb(len(new_built), 'have')} apparently been built "
                     f"({_area_str(sum(r['area_px'] for r in new_built), ref)}).")
    if removed:
        parts.append(f"{len(removed)} other area{plural(len(removed))} "
                     f"{verb(len(removed), 'were')} removed or reduced "
                     f"({_area_str(sum(r['area_px'] for r in removed), ref)}).")
    if appeared:
        parts.append(f"{len(appeared)} other area{plural(len(appeared))} newly appeared "
                     f"({_area_str(sum(r['area_px'] for r in appeared), ref)}).")
    largest = regions[0]
    parts.append(f"The largest single change ({largest['category']}) is "
                 f"{_area_str(largest['area_px'], ref)}.")
    return " ".join(parts)


# --------------------------------------------------------------------------- #
#  Output writing
# --------------------------------------------------------------------------- #
def save_outputs(
    out_dir: str,
    ref: dict,
    diff: np.ma.MaskedArray,
    change_img: np.ndarray,
    stats: dict,
) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    written = []

    # 1) Change raster (float32, single band, nodata = nan).
    #    Always write GTiff — the input may be JPEG/PNG whose driver can't
    #    store float32; force GeoTIFF and keep any transform/CRS if present.
    tif_path = os.path.join(out_dir, "change_map.tif")
    profile = ref["profile"].copy()
    profile.update(
        driver="GTiff", count=1, dtype="float32",
        nodata=np.nan, compress="lzw",
    )
    profile.pop("photometric", None)   # JPEG/PNG leave incompatible tags behind
    with rasterio.open(tif_path, "w", **profile) as dst:
        dst.write(diff.filled(np.nan).astype("float32"), 1)
    written.append(tif_path)

    # 2) Change map PNG preview
    png_path = os.path.join(out_dir, "change_map.png")
    Image.fromarray(change_img).save(png_path)
    written.append(png_path)

    # 3) Stats JSON
    json_path = os.path.join(out_dir, "change_stats.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    written.append(json_path)

    return written


def save_area_outputs(
    out_dir: str,
    ref: dict,
    result: dict,
    overlay_img: np.ndarray,
    stats: dict,
) -> list[str]:
    """Save area-change results: labelled regions GeoTIFF, overlay PNG, stats JSON."""
    os.makedirs(out_dir, exist_ok=True)
    written = []

    # 1) Labelled change-regions raster (each object = a unique integer id)
    tif_path = os.path.join(out_dir, "change_regions.tif")
    profile = ref["profile"].copy()
    profile.update(driver="GTiff", count=1, dtype="int32", nodata=0, compress="lzw")
    profile.pop("photometric", None)
    with rasterio.open(tif_path, "w", **profile) as dst:
        dst.write(result["labels"].astype("int32"), 1)
    written.append(tif_path)

    # 2) Overlay PNG
    png_path = os.path.join(out_dir, "area_change.png")
    Image.fromarray(overlay_img).save(png_path)
    written.append(png_path)

    # 3) Stats JSON (includes per-region table)
    json_path = os.path.join(out_dir, "area_change_stats.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    written.append(json_path)

    return written
