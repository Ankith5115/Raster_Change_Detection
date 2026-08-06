# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

A single-user **GIS raster change-detection** web app (Streamlit + rasterio). It compares an **old** and a **new** raster, aligns them, and reports what changed — visually (three image panels) and statistically. Reads anything GDAL/rasterio supports (GeoTIFF, IMG, JP2, VRT, PNG, JPG, …).

## Commands

```bash
pip install -r requirements.txt          # deps: streamlit, rasterio, numpy, matplotlib, Pillow (+ opencv, torch/torchvision — see below)
streamlit run app.py                     # launch UI on http://localhost:8501
python make_sample_data.py               # write sample_data/old.tif + new.tif to try the app
python changeunet.py                     # self-test: build ChangeUNet, run a dummy forward pass
python train_changeunet.py --old OLD.tif --new NEW.tif --epochs 30 --out changeunet_trained.pth
                                          # optional: fine-tune ChangeUNet on OBCD pseudo-labels (see train_changeunet.py docstring)
```

There is **no test suite, linter, or build step** — it is a Streamlit app (`app.py` + `raster_utils.py`) plus two standalone scripts (`changeunet.py`, `train_changeunet.py`), run directly.

To smoke-test after a change, launch headless and check it serves:
```bash
streamlit run app.py --server.port 8501 --server.headless true
# then GET http://localhost:8501 should return 200
```

## Architecture

Two app modules, strict separation, plus two standalone ChangeUNet scripts not imported by the app at all:

- **`raster_utils.py`** — all logic (no Streamlit imports). Pure-ish functions over numpy **masked arrays**.
- **`app.py`** — Streamlit UI only. Sidebar inputs → `raster_utils` calls → three-column render.
- **`changeunet.py`** — the ChangeUNet model + inference helper (`predict_change_mask`), imported lazily by `raster_utils.compute_area_change`. See the Area change bullet below.
- **`train_changeunet.py`** — standalone CLI to fine-tune ChangeUNet from raw old/new raster pairs using OBCD-style pseudo-labels (mean-shift segmentation + per-object magnitude threshold, reimplemented locally in this file — the app itself no longer contains that algorithm). Not imported by `app.py`/`raster_utils.py`; run it directly (`python train_changeunet.py --help`), then point the app's weights-path sidebar field at the resulting checkpoint.

### Core data flow (per run)
1. `list_rasters(path)` resolves a file **or folder** input (folder → the UI shows a file picker).
2. `load_raster()` returns a dict bundling `data` (masked `(bands,H,W)`), `transform`, `crs`, `px_area`, `units`, `profile`, etc.
3. `align_to(old, new)` resamples the **new** raster onto the **old** raster's grid — `rasterio.warp.reproject` when both are georeferenced, else a PIL bilinear resize. Everything downstream compares on the old grid.
4. `app.py` branches on the sidebar **`detection_mode`** radio.

### Detection modes (the main branch in `app.py`)
- **Pixel change** (Image Differencing) — `compute_change()` = absolute change `|new − old|` of single-band **intensity** (`intensity()` = the band, or mean across bands). Detects magnitude of spectral/intensity change regardless of direction. `change_display_image()` renders a sequential YlOrRd colormap (yellow = no change, red = maximum change); `change_stats()` / `describe_change()` summarize change magnitude and spatial distribution. Saved by `save_outputs()`.
- **Area change** — deep-learning object-based change detection. `compute_area_change()` runs **ChangeUNet** (`changeunet.py`: a siamese ResNet18 encoder + per-scale feature fusion `[fa, fb, |fa-fb|] → 1×1 conv` + a UNet-style decoder with skip connections → 1-channel logit head) via `predict_change_mask()` to get a per-pixel binary change mask directly (threshold = a sigmoid probability, default 0.5 — no more object-level magnitude auto-threshold). `cv2.connectedComponents` on that mask gives elementary objects; the rest of the pipeline is unchanged: per-object statistics (`_object_stats`, vectorized via `np.bincount`), drops objects below `min_area_px`, labels **gained/lost** by mean intensity change sign, scores man-made appearance (`_shape_metrics` / `_is_structure_like`), matches nearby similar-sized lost/gained pairs as moved structures (`_classify_regions`). Rendered by `area_change_image()`, saved by `save_area_outputs()`. **No trained checkpoint ships with this repo** — without a weights path (sidebar), ChangeUNet runs with an ImageNet-pretrained encoder + randomly-initialized fusion/decoder/head, and the UI shows an experimental/untrained warning.
- **Vegetation change** — UI placeholder only; falls through to the Pixel-change branch with a warning. (Planned: NDVI differencing, needs red + NIR bands.)

### Conventions that matter
- **Masked arrays throughout.** `load_raster` reads with `masked=True`; nodata is masked, and every stat/stretch/diff uses `.compressed()` or a combined mask so nodata never pollutes results. Preserve this when adding logic.
- **OpenCV is imported lazily** (`import cv2` *inside* the area-change functions), because it is only needed for that mode. scipy/skimage are **not installed** — use cv2 for morphology/labeling. **torch/torchvision are imported the same way** — `raster_utils.py` only imports `changeunet` (which imports torch at its own module top level) function-local inside `compute_area_change`, so Pixel-change usage never requires torch to be installed.
- **`save_*` must force `driver="GTiff"`** and `profile.pop("photometric", None)`. Input profiles inherited from JPEG/PNG cannot store the float32/int32 outputs — writing with the inherited driver crashes. This is already handled; keep it when adding new save paths.
- **Adding a new detection mode:** add it to the radio list in `app.py`, add `compute_/display_/stats_/describe_` functions in `raster_utils.py`, and a `save_*_outputs`, then wire a branch in the main `try` block mirroring the existing two.

## Environment notes (Windows)

- Source files are **UTF-8 with non-ASCII** (em-dashes, `²`, emoji in captions). Reading them with Python's default `cp1252` fails — always `open(..., encoding="utf-8")`. The terminal may render `²`/`—` as `�`; that is a console display artifact, not a data problem.
- `.claude/launch.json` defines a `raster-change-detection` preview config on port 8501.
