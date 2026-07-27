# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

A single-user **GIS raster change-detection** web app (Streamlit + rasterio). It compares an **old** and a **new** raster, aligns them, and reports what changed — visually (three image panels) and statistically. Reads anything GDAL/rasterio supports (GeoTIFF, IMG, JP2, VRT, PNG, JPG, …).

## Commands

```bash
pip install -r requirements.txt          # deps: streamlit, rasterio, numpy, matplotlib, Pillow (+ opencv, see below)
streamlit run app.py                     # launch UI on http://localhost:8501
python make_sample_data.py               # write sample_data/old.tif + new.tif to try the app
```

There is **no test suite, linter, or build step** — it is a two-module Streamlit script run directly.

To smoke-test after a change, launch headless and check it serves:
```bash
streamlit run app.py --server.port 8501 --server.headless true
# then GET http://localhost:8501 should return 200
```

## Architecture

Two modules, strict separation:

- **`raster_utils.py`** — all logic (no Streamlit imports). Pure-ish functions over numpy **masked arrays**.
- **`app.py`** — Streamlit UI only. Sidebar inputs → `raster_utils` calls → three-column render.

### Core data flow (per run)
1. `list_rasters(path)` resolves a file **or folder** input (folder → the UI shows a file picker).
2. `load_raster()` returns a dict bundling `data` (masked `(bands,H,W)`), `transform`, `crs`, `px_area`, `units`, `profile`, etc.
3. `align_to(old, new)` resamples the **new** raster onto the **old** raster's grid — `rasterio.warp.reproject` when both are georeferenced, else a PIL bilinear resize. Everything downstream compares on the old grid.
4. `app.py` branches on the sidebar **`detection_mode`** radio.

### Detection modes (the main branch in `app.py`)
- **Pixel change** (Image Differencing) — `compute_change()` = absolute change `|new − old|` of single-band **intensity** (`intensity()` = the band, or mean across bands). Detects magnitude of spectral/intensity change regardless of direction. `change_display_image()` renders a sequential YlOrRd colormap (yellow = no change, red = maximum change); `change_stats()` / `describe_change()` summarize change magnitude and spatial distribution. Saved by `save_outputs()`.
- **Area change** — true object-based change detection (OBCD). `compute_area_change()` segments old and new rasters independently (`_segment_meanshift`: `cv2.pyrMeanShiftFiltering` + per-quantized-color `cv2.connectedComponents`), unions the two segmentations into elementary objects (`_union_labels`), computes per-object statistics (`_object_stats`, vectorized via `np.bincount`), thresholds on object-level magnitude (auto = `mean+2·std` when sidebar threshold is 0), drops objects below `min_area_px`. Each surviving object is labeled **gained/lost** by its mean intensity change sign and scored for man-made appearance (`_shape_metrics` / `_is_structure_like`); nearby similar-sized lost/gained pairs are matched as moved structures (`_classify_regions`). Rendered by `area_change_image()`, saved by `save_area_outputs()`.
- **Vegetation change** — UI placeholder only; falls through to the Pixel-change branch with a warning. (Planned: NDVI differencing, needs red + NIR bands.)

### Conventions that matter
- **Masked arrays throughout.** `load_raster` reads with `masked=True`; nodata is masked, and every stat/stretch/diff uses `.compressed()` or a combined mask so nodata never pollutes results. Preserve this when adding logic.
- **OpenCV is imported lazily** (`import cv2` *inside* the area-change functions), because it is only needed for that mode. scipy/skimage are **not installed** — use cv2 for morphology/labeling.
- **`save_*` must force `driver="GTiff"`** and `profile.pop("photometric", None)`. Input profiles inherited from JPEG/PNG cannot store the float32/int32 outputs — writing with the inherited driver crashes. This is already handled; keep it when adding new save paths.
- **Adding a new detection mode:** add it to the radio list in `app.py`, add `compute_/display_/stats_/describe_` functions in `raster_utils.py`, and a `save_*_outputs`, then wire a branch in the main `try` block mirroring the existing two.

## Environment notes (Windows)

- Source files are **UTF-8 with non-ASCII** (em-dashes, `²`, emoji in captions). Reading them with Python's default `cp1252` fails — always `open(..., encoding="utf-8")`. The terminal may render `²`/`—` as `�`; that is a console display artifact, not a data problem.
- `.claude/launch.json` defines a `raster-change-detection` preview config on port 8501.
