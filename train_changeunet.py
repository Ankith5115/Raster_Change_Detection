"""
train_changeunet.py
Fine-tunes ChangeUNet (see changeunet.py) using weak "pseudo-labels" generated
by the classical OBCD algorithm (mean-shift segmentation + per-object magnitude
thresholding) that used to power the app's Area-change mode before it was
replaced by ChangeUNet.

This is a training-time-only tool. The OBCD pseudo-labeler defined in this file
is NOT used by the running app (raster_utils.compute_area_change calls
ChangeUNet directly) - it exists purely to bootstrap change-detection
supervision from raw old/new raster pairs when no hand-labeled dataset is
available.

Usage:
    # one old/new raster pair
    python train_changeunet.py --old old_2020.tif --new new_2023.tif \
        --epochs 30 --out changeunet_trained.pth

    # multiple raster pairs (matched by position between --old and --new)
    python train_changeunet.py \
        --old site1_old.tif site2_old.tif \
        --new site1_new.tif site2_new.tif \
        --epochs 30 --out changeunet_trained.pth

    # sanity-check pseudo-label quality before committing to a full run
    python train_changeunet.py --old old.tif --new new.tif \
        --preview-dir previews --preview-only

    # no internet access (skip the ImageNet-pretrained-encoder download)
    python train_changeunet.py --old old.tif --new new.tif --no-pretrained-encoder

The resulting checkpoint is a plain state_dict, loadable via changeunet.load_weights
- point the app's sidebar "ChangeUNet weights (.pth), optional" field at it.

Caveats:
  - Pseudo-labels are NOISY. They come from a heuristic segmentation algorithm,
    not ground truth - the trained model inherits its blind spots (missing
    genuinely changed but low-contrast objects, flagging spurious clutter as
    "changed", etc). Always eyeball a --preview-dir sample before trusting a
    full training run, and treat the trained model as a starting point, not a
    finished product.
  - Training runs entirely on your own machine; no data leaves it.
"""

from __future__ import annotations

import argparse
import math
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import changeunet as cu
import raster_utils as ru


# --------------------------------------------------------------------------- #
#  OBCD pseudo-labeling  (training-time only - the app no longer uses this)
# --------------------------------------------------------------------------- #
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

    for _retry in range(4):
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


def pseudo_label_mask(
    old: dict,
    new_aligned: np.ma.MaskedArray,
    old_rgb: np.ndarray,
    new_rgb: np.ndarray,
    valid: np.ndarray,
    spatial_radius: float = 15.0,
    color_radius: float = 25.0,
    min_area_px: int = 25,
) -> np.ndarray:
    """
    Binary (H,W) bool mask of pixels belonging to change-flagged OBCD objects -
    same "segment old & new independently, union, threshold on per-object mean
    change magnitude (auto = mean+2*std)" logic the app's Area-change mode used
    to run, minus the shape/category classification (not needed for a training
    target).
    """
    min_segment_px = max(9, min_area_px // 2)
    labels_old = _segment_meanshift(old_rgb, valid, spatial_radius, color_radius, min_segment_px)
    labels_new = _segment_meanshift(new_rgb, valid, spatial_radius, color_radius, min_segment_px)
    union = _union_labels(labels_old, labels_new)

    flat = union.ravel()
    n_obj = int(flat.max()) + 1
    if n_obj <= 1:
        return np.zeros(union.shape, dtype=bool)

    counts = np.bincount(flat, minlength=n_obj).astype("float64")
    mag = np.ma.filled(ru.change_magnitude(old, new_aligned), 0.0)
    sums = np.bincount(flat, weights=mag.ravel(), minlength=n_obj)
    obj_mag = np.divide(sums, counts, out=np.zeros(n_obj), where=counts > 0)

    vals = obj_mag[1:]
    thr = float(vals.mean() + 2.0 * vals.std()) if vals.size else 0.0

    keep = np.zeros(n_obj, dtype=bool)
    keep[1:] = (obj_mag[1:] > thr) & (counts[1:] >= min_area_px)
    return keep[union] & valid


# --------------------------------------------------------------------------- #
#  Dataset
# --------------------------------------------------------------------------- #
def _window_starts(size: int, patch: int, stride: int) -> list[int]:
    if size <= patch:
        return [0]
    starts = list(range(0, size - patch + 1, stride))
    if starts[-1] != size - patch:
        starts.append(size - patch)
    return starts


def _to_tensor(rgb_u8: np.ndarray) -> torch.Tensor:
    arr = rgb_u8.astype("float32") / 255.0
    arr = (arr - np.array(cu.IMAGENET_MEAN, "float32")) / np.array(cu.IMAGENET_STD, "float32")
    return torch.from_numpy(arr.transpose(2, 0, 1)).contiguous()


def _augment(old_p, new_p, mask_p, valid_p):
    if random.random() < 0.5:
        old_p, new_p, mask_p, valid_p = (np.fliplr(a) for a in (old_p, new_p, mask_p, valid_p))
    if random.random() < 0.5:
        old_p, new_p, mask_p, valid_p = (np.flipud(a) for a in (old_p, new_p, mask_p, valid_p))
    k = random.choice([0, 1, 2, 3])
    if k:
        old_p, new_p, mask_p, valid_p = (np.rot90(a, k) for a in (old_p, new_p, mask_p, valid_p))
    return tuple(np.ascontiguousarray(a) for a in (old_p, new_p, mask_p, valid_p))


class PseudoLabelPatchDataset(Dataset):
    """
    Loads old/new raster pairs, generates an OBCD pseudo-label mask for each
    pair, and serves fixed-size (patch_size x patch_size) training patches
    sampled via a sliding window (with overlap controlled by `stride`).
    """

    def __init__(
        self,
        pairs: list[tuple[str, str]],
        patch_size: int = cu.DEFAULT_INPUT_SIZE,
        stride: int = 192,
        min_valid_frac: float = 0.5,
        spatial_radius: float = 15.0,
        color_radius: float = 25.0,
        min_area_px: int = 25,
        augment: bool = True,
        preview_dir: str | None = None,
        preview_count: int = 6,
    ):
        self.patch_size = patch_size
        self.augment = augment
        self.scenes: list[dict] = []
        self.index: list[tuple[int, int, int]] = []

        import cv2

        for pair_i, (old_path, new_path) in enumerate(pairs):
            print(f"[{pair_i + 1}/{len(pairs)}] loading {old_path} / {new_path} ...")
            old = ru.load_raster(old_path)
            new = ru.load_raster(new_path)
            new_aligned = ru.align_to(old, new)

            valid = ~(np.ma.getmaskarray(old["data"]).any(axis=0)
                      | np.ma.getmaskarray(new_aligned).any(axis=0))
            old_rgb = ru.to_display_image(old["data"])
            new_rgb = ru.to_display_image(new_aligned)

            print("    generating OBCD pseudo-labels ...")
            mask = pseudo_label_mask(
                old, new_aligned, old_rgb, new_rgb, valid,
                spatial_radius=spatial_radius, color_radius=color_radius, min_area_px=min_area_px,
            )
            pos_frac = float(mask[valid].mean()) if valid.any() else 0.0
            print(f"    pseudo-label positive-pixel fraction: {pos_frac:.3%}")

            h, w = valid.shape
            if h < patch_size or w < patch_size:
                scale = patch_size / min(h, w)
                nh, nw = max(patch_size, int(round(h * scale))), max(patch_size, int(round(w * scale)))
                old_rgb = cv2.resize(old_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
                new_rgb = cv2.resize(new_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
                mask = cv2.resize(mask.astype("uint8"), (nw, nh), interpolation=cv2.INTER_NEAREST).astype(bool)
                valid = cv2.resize(valid.astype("uint8"), (nw, nh), interpolation=cv2.INTER_NEAREST).astype(bool)
                h, w = nh, nw

            scene_idx = len(self.scenes)
            self.scenes.append({"old_rgb": old_rgb, "new_rgb": new_rgb, "mask": mask, "valid": valid})

            ys = _window_starts(h, patch_size, stride)
            xs = _window_starts(w, patch_size, stride)
            kept = 0
            for y in ys:
                for x in xs:
                    v = valid[y:y + patch_size, x:x + patch_size]
                    if v.mean() >= min_valid_frac:
                        self.index.append((scene_idx, y, x))
                        kept += 1
            print(f"    {kept}/{len(ys) * len(xs)} candidate windows kept (min_valid_frac={min_valid_frac})")

        if not self.index:
            raise RuntimeError(
                "No training patches survived the min-valid-fraction filter - "
                "check that your rasters overlap and aren't mostly nodata, or lower --min-valid-frac."
            )

        if preview_dir:
            self._save_preview(preview_dir, preview_count)

    def _save_preview(self, preview_dir: str, n: int) -> None:
        from PIL import Image

        os.makedirs(preview_dir, exist_ok=True)
        rng = random.Random(0)
        sample = rng.sample(self.index, min(n, len(self.index)))
        for i, (scene_idx, y, x) in enumerate(sample):
            s = self.scenes[scene_idx]
            p = self.patch_size
            old_p = s["old_rgb"][y:y + p, x:x + p]
            new_p = s["new_rgb"][y:y + p, x:x + p]
            mask_p = s["mask"][y:y + p, x:x + p]
            overlay = new_p.copy()
            overlay[mask_p] = (0.5 * np.array([255, 60, 60]) + 0.5 * overlay[mask_p]).astype("uint8")
            strip = np.concatenate([old_p, new_p, overlay], axis=1)
            Image.fromarray(strip).save(os.path.join(preview_dir, f"preview_{i:02d}.png"))
        print(f"Saved {len(sample)} pseudo-label previews to {preview_dir}/ "
              f"(left=old, middle=new, right=new+pseudo-label overlay in red)")

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int):
        scene_idx, y, x = self.index[idx]
        s = self.scenes[scene_idx]
        p = self.patch_size
        old_p = s["old_rgb"][y:y + p, x:x + p]
        new_p = s["new_rgb"][y:y + p, x:x + p]
        mask_p = s["mask"][y:y + p, x:x + p]
        valid_p = s["valid"][y:y + p, x:x + p]

        if self.augment:
            old_p, new_p, mask_p, valid_p = _augment(old_p, new_p, mask_p, valid_p)

        old_t = _to_tensor(old_p)
        new_t = _to_tensor(new_p)
        mask_t = torch.from_numpy(mask_p.astype("float32")).unsqueeze(0)
        valid_t = torch.from_numpy(valid_p.astype("float32")).unsqueeze(0)
        return old_t, new_t, mask_t, valid_t


# --------------------------------------------------------------------------- #
#  Training
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--old", nargs="+", required=True, help="Old raster file path(s).")
    parser.add_argument("--new", nargs="+", required=True, help="New raster file path(s), same order as --old.")
    parser.add_argument("--out", default="changeunet_trained.pth", help="Output checkpoint path.")
    parser.add_argument("--init-weights", default=None, help="Optional checkpoint to fine-tune from.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--patch-size", type=int, default=cu.DEFAULT_INPUT_SIZE,
                         help="Must match changeunet.DEFAULT_INPUT_SIZE for the shipped app to use the result as-is.")
    parser.add_argument("--stride", type=int, default=192, help="Sliding-window stride (< patch-size = overlap).")
    parser.add_argument("--min-valid-frac", type=float, default=0.5,
                         help="Drop candidate patches with less than this fraction of valid (non-nodata) pixels.")
    parser.add_argument("--min-area-px", type=int, default=25, help="OBCD pseudo-label minimum object size.")
    parser.add_argument("--spatial-radius", type=float, default=15.0, help="OBCD mean-shift spatial radius.")
    parser.add_argument("--color-radius", type=float, default=25.0, help="OBCD mean-shift color radius.")
    parser.add_argument("--pretrained-encoder", dest="pretrained_encoder", action="store_true", default=True,
                         help="Start from an ImageNet-pretrained ResNet18 encoder (default; needs network access once).")
    parser.add_argument("--no-pretrained-encoder", dest="pretrained_encoder", action="store_false",
                         help="Skip the ImageNet-weights download (use if offline).")
    parser.add_argument("--device", default=None, help="cpu / cuda. Default: auto-detect.")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--preview-dir", default=None,
                         help="Dump a few pseudo-label preview PNGs here before training, to sanity-check quality.")
    parser.add_argument("--preview-count", type=int, default=6)
    parser.add_argument("--preview-only", action="store_true",
                         help="Only generate/save previews (implies --preview-dir), skip training entirely.")
    args = parser.parse_args()

    if len(args.old) != len(args.new):
        parser.error("--old and --new must have the same number of paths (matched by position).")
    if args.preview_only and not args.preview_dir:
        args.preview_dir = "previews"

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    pairs = list(zip(args.old, args.new))
    dataset = PseudoLabelPatchDataset(
        pairs,
        patch_size=args.patch_size,
        stride=args.stride,
        min_valid_frac=args.min_valid_frac,
        spatial_radius=args.spatial_radius,
        color_radius=args.color_radius,
        min_area_px=args.min_area_px,
        augment=True,
        preview_dir=args.preview_dir,
        preview_count=args.preview_count,
    )
    print(f"Total training patches: {len(dataset)}")

    if args.preview_only:
        print("--preview-only set - skipping training.")
        return

    n_val = max(1, int(len(dataset) * args.val_fraction)) if len(dataset) > 4 else 0
    n_train = len(dataset) - n_val
    generator = torch.Generator().manual_seed(args.seed)
    if n_val > 0:
        train_set, val_set = torch.utils.data.random_split(dataset, [n_train, n_val], generator=generator)
    else:
        train_set, val_set = dataset, None
    print(f"Train patches: {n_train}  Val patches: {n_val}")

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = (
        DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        if val_set is not None else None
    )

    model = cu.build_changeunet(pretrained_encoder=args.pretrained_encoder)
    if args.init_weights:
        print(f"Loading initial weights from {args.init_weights} ...")
        cu.load_weights(model, args.init_weights, device)
    model = model.to(device)

    # Pseudo-labels typically flag a minority of pixels - weight the positive
    # class inversely to its frequency so the model doesn't collapse to "no change".
    pos = sum(float(s["mask"][s["valid"]].sum()) for s in dataset.scenes)
    tot = sum(float(s["valid"].sum()) for s in dataset.scenes)
    pos_frac = min(max(pos / tot if tot else 0.5, 1e-3), 1 - 1e-3)
    pos_weight = torch.tensor([(1 - pos_frac) / pos_frac], device=device)
    print(f"Overall pseudo-label positive fraction: {pos_frac:.3%}  (pos_weight={pos_weight.item():.2f})")

    def masked_loss(logits: torch.Tensor, mask: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        raw = F.binary_cross_entropy_with_logits(logits, mask, pos_weight=pos_weight, reduction="none")
        raw = raw * valid
        return raw.sum() / valid.sum().clamp_min(1.0)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, n_batches = 0.0, 0
        for old_b, new_b, mask_b, valid_b in train_loader:
            old_b, new_b = old_b.to(device), new_b.to(device)
            mask_b, valid_b = mask_b.to(device), valid_b.to(device)

            optimizer.zero_grad()
            logits = model(old_b, new_b)
            loss = masked_loss(logits, mask_b, valid_b)
            loss.backward()
            optimizer.step()

            running += loss.item()
            n_batches += 1
        train_loss = running / max(n_batches, 1)

        msg = f"epoch {epoch:3d}/{args.epochs}  train_loss={train_loss:.4f}"
        if val_loader is not None:
            model.eval()
            val_running, val_batches = 0.0, 0
            with torch.no_grad():
                for old_b, new_b, mask_b, valid_b in val_loader:
                    old_b, new_b = old_b.to(device), new_b.to(device)
                    mask_b, valid_b = mask_b.to(device), valid_b.to(device)
                    logits = model(old_b, new_b)
                    val_running += masked_loss(logits, mask_b, valid_b).item()
                    val_batches += 1
            val_loss = val_running / max(val_batches, 1)
            msg += f"  val_loss={val_loss:.4f}"
            if val_loss < best_val:
                best_val = val_loss
                torch.save(model.state_dict(), args.out)
                msg += "  (saved, new best)"
        else:
            torch.save(model.state_dict(), args.out)
        print(msg)

    print(f"Done. Checkpoint: {args.out}")
    print('Point the app\'s sidebar "ChangeUNet weights (.pth), optional" field at this file to use it.')


if __name__ == "__main__":
    main()
