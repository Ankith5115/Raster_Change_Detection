"""
Raster Change Detection — Streamlit app.

Run with:
    streamlit run app.py

Workflow:
  1. In the sidebar, give a path to the OLD raster and the NEW raster.
     Each path may be a single file OR a folder (a picker appears for folders).
     Give an output folder for the saved results.
  2. The body shows three panels: OLD image, NEW image, and the CHANGE map.
  3. Under each panel are its statistics; the change panel gets full change stats.
"""

import os
import traceback

import streamlit as st

import raster_utils as ru

st.set_page_config(page_title="GeoDelta", layout="wide")


# --------------------------------------------------------------------------- #
#  Sidebar — inputs
# --------------------------------------------------------------------------- #
def pick_file(label: str, path: str) -> str | None:
    """Resolve a file/folder path to a single raster, with a picker for folders."""
    if not path.strip():
        return None
    files = ru.list_rasters(path)
    if not files:
        st.sidebar.error(f"{label}: no raster files found at that path.")
        return None
    if len(files) == 1:
        return files[0]
    names = [os.path.basename(f) for f in files]
    choice = st.sidebar.selectbox(f"{label} — choose file", names, key=f"pick_{label}")
    return files[names.index(choice)]


st.sidebar.title("🛰️ GeoDelta")
st.sidebar.caption("AI-powered Cloud Platform for Automated Satellite & Aerial Image Change Detection")

old_path = st.sidebar.text_input("Old raster (file or folder)", key="old_path")
new_path = st.sidebar.text_input("New raster (file or folder)", key="new_path")
out_path = st.sidebar.text_input("Output folder", key="out_path")

st.sidebar.markdown("---")
detection_mode = st.sidebar.radio(
    "Detection type",
    ["Pixel change", "Area change", "Vegetation change"],
    index=0,
    help="Pixel change compares raw pixel values. "
         "Area change runs ChangeUNet (a siamese ResNet18 + UNet model) to predict "
         "which pixels changed, then groups them into objects and flags the ones "
         "that look like structures appearing, disappearing, or moving. "
         "Vegetation change is coming soon.",
)

st.sidebar.markdown("---")
if detection_mode == "Area change":
    threshold = st.sidebar.slider(
        "Change mask probability threshold",
        min_value=0.0, max_value=1.0, value=0.5, step=0.01,
        help="ChangeUNet outputs a per-pixel change probability. Pixels with "
             "probability ≥ this value are treated as 'changed'. 0.5 is the "
             "natural decision boundary.",
    )
else:
    threshold = st.sidebar.number_input(
        "Change threshold (raster value units)",
        min_value=0.0, value=0.0, step=0.5,
        help="A pixel counts as 'changed' when |new − old| exceeds this. "
             "0 counts every non-zero change.",
    )

old_file = pick_file("Old", old_path)
new_file = pick_file("New", new_path)

min_area_px = 25
max_move_px = 0.0
weights_path = None
if detection_mode == "Area change":
    min_area_px = int(st.sidebar.number_input(
        "Minimum object size (pixels)",
        min_value=1, value=25, step=5,
        help="Change objects smaller than this are treated as noise and ignored.",
    ))
    max_move_px = st.sidebar.number_input(
        "Max structure move distance (pixels, 0 = auto)",
        min_value=0.0, value=0.0, step=10.0,
        help="How far apart a 'disappeared' object and an 'appeared' object can be "
             "and still be flagged as the same structure having moved. "
             "0 picks this automatically from the image size.",
    )
    weights_path_input = st.sidebar.text_input(
        "ChangeUNet weights (.pth), optional",
        key="weights_path",
        help="Path to a trained ChangeUNet checkpoint (a state_dict .pth/.pt file). "
             "Leave blank to run the untrained/experimental model — an "
             "ImageNet-pretrained ResNet18 encoder with a randomly-initialized "
             "fusion/decoder/head. Results without a trained checkpoint are not "
             "meaningful.",
    )
    weights_path = weights_path_input.strip().strip('"') or None

run = st.sidebar.button("▶ Run change detection", type="primary", use_container_width=True)
save = st.sidebar.checkbox("Save outputs to output folder", value=True)


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #
st.title("GeoDelta")

if not run:
    st.info(
        "Enter an **old** and **new** raster path in the sidebar (single file or "
        "folder), an **output folder**, then press **Run change detection**.\n\n"
        "The new raster is automatically reprojected / resampled onto the old "
        "raster's grid before comparison."
    )
    st.stop()

if not old_file or not new_file:
    st.error("Both an old and a new raster must be selected.")
    st.stop()

st.caption(f"Detection type: **{detection_mode}**")
if detection_mode == "Vegetation change":
    st.warning(
        "**Vegetation change** is not implemented yet — showing **Pixel change** "
        "results for now."
    )
if detection_mode == "Area change" and not weights_path:
    st.warning(
        "**ChangeUNet is running without trained weights** — using an "
        "ImageNet-pretrained ResNet18 encoder with a randomly-initialized "
        "fusion/decoder/head. This is an **experimental / untrained** "
        "configuration: the resulting change mask is not meaningful and is shown "
        "only to demonstrate the pipeline. Provide a weights (.pth) path in the "
        "sidebar once a trained checkpoint is available."
    )

try:
    with st.spinner("Loading rasters…"):
        old = ru.load_raster(old_file)
        new = ru.load_raster(new_file)

    with st.spinner("Aligning new raster onto old grid…"):
        new_aligned = ru.align_to(old, new)

    old_img = ru.to_display_image(old["data"])
    new_img = ru.to_display_image(new_aligned)

    c_old, c_new, c_chg = st.columns(3, gap="medium")

    with c_old:
        st.subheader("Old raster")
        st.image(old_img, use_container_width=True)
        st.caption(old["name"])
        st.caption("📅 Date: —")
        st.table(ru.raster_stats(old))

    with c_new:
        st.subheader("New raster")
        st.image(new_img, use_container_width=True)
        st.caption(new["name"] + "  (aligned to old grid)")
        st.caption("📅 Date: —")
        st.table(ru.raster_stats(new))

    saved_dir = out_path.strip().strip('"')

    # ------------------------------------------------------------------- #
    #  Area change — object appearance / disappearance
    # ------------------------------------------------------------------- #
    if detection_mode == "Area change":
        with st.spinner("Detecting area changes…"):
            result = ru.compute_area_change(
                old, new_aligned, threshold, min_area_px, max_move_px or None,
                weights_path=weights_path,
            )
            overlay_img = ru.area_change_image(new_aligned, result)

        with c_chg:
            st.subheader("Area change")
            st.image(overlay_img, use_container_width=True)
            st.caption(
                "🟠 moved structure · 🔴 collapsed structure · 🟢 new structure · "
                "faint red/green = other removed/appeared (bold outline = flagged as man-made)"
            )
            st.info(ru.describe_area_change(result, old))
            st.table(ru.area_change_stats(result, old))

        if result["regions"]:
            with st.expander(f"Detected change objects ({result['num_objects']}) — largest first"):
                rows = [{
                    "ID": r["id"],
                    "Category": r["category"],
                    "Type": r["sign"],
                    "Structure-like": "yes" if r["is_structure"] else "no",
                    "Area": ru._area_str(r["area_px"], old),
                    "Pixels": f'{r["area_px"]:,}',
                    "Centroid (col,row)": f'{r["centroid"][0]:.0f}, {r["centroid"][1]:.0f}',
                    "Moved distance (px)": f'{r["move_distance_px"]:.0f}' if r.get("move_distance_px") is not None else "",
                } for r in result["regions"][:100]]
                st.table(rows)

        if save:
            if not saved_dir:
                st.warning("No output folder given — skipping save.")
            else:
                stats_bundle = {
                    "summary": ru.describe_area_change(result, old),
                    "old_raster": ru.raster_stats(old),
                    "new_raster": ru.raster_stats(new),
                    "area_change": ru.area_change_stats(result, old),
                    "regions": result["regions"],
                    "threshold": result["threshold"],
                    "min_area_px": min_area_px,
                    "max_move_px": result["max_move_px"],
                }
                written = ru.save_area_outputs(saved_dir, old, result, overlay_img, stats_bundle)
                st.success("Saved:\n\n" + "\n".join(f"- `{p}`" for p in written))

    # ------------------------------------------------------------------- #
    #  Pixel change  (also the fallback for the not-yet-built Vegetation mode)
    # ------------------------------------------------------------------- #
    else:
        with st.spinner("Computing change…"):
            diff = ru.compute_change(old, new_aligned)
            change_img = ru.change_display_image(diff, threshold)

        with c_chg:
            st.subheader("Change map")
            st.image(change_img, use_container_width=True)
            st.caption("Yellow → Red = increasing change magnitude · White = below threshold")
            st.info(ru.describe_change(diff, old, threshold))
            st.table(ru.change_stats(diff, old, threshold))

        if save:
            if not saved_dir:
                st.warning("No output folder given — skipping save.")
            else:
                stats_bundle = {
                    "summary": ru.describe_change(diff, old, threshold),
                    "old_raster": ru.raster_stats(old),
                    "new_raster": ru.raster_stats(new),
                    "change": ru.change_stats(diff, old, threshold),
                    "threshold": threshold,
                }
                written = ru.save_outputs(saved_dir, old, diff, change_img, stats_bundle)
                st.success("Saved:\n\n" + "\n".join(f"- `{p}`" for p in written))

except Exception as exc:  # surface the real error instead of a blank page
    st.error(f"Something went wrong: {exc}")
    st.code(traceback.format_exc())
