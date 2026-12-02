"""
Streamlit application: Adaptive underwater/low-light image enhancement.
Run with:  streamlit run app.py
"""
import io
import zipfile

import cv2
import numpy as np
import streamlit as st

import enhancement_service as svc

st.set_page_config(page_title="Adaptive Image Enhancer", page_icon="🖼️", layout="wide")


# ---------------------------------------------------------------- cached computation
@st.cache_data(show_spinner=False, max_entries=32)
def load(data: bytes, max_side: int):
    return svc.decode_image(data, max_side=max_side)


@st.cache_data(show_spinner=False, max_entries=64)
def enhance(data: bytes, max_side: int, mode: str, params_key: tuple):
    img = load(data, max_side)
    res = svc.run_enhancement(img, mode, **dict(params_key))
    return res


def sidebar_controls():
    st.sidebar.header("1. Input")
    files = st.sidebar.file_uploader(
        "Upload one or more images",
        type=svc.ALLOWED_TYPES,
        accept_multiple_files=True,
        help="Select several files at once, or drag a whole selection in.",
    )
    max_side = st.sidebar.select_slider(
        "Processing size (longest side)",
        options=[512, 768, 1024, 1280, 1920, 2560],
        value=1280,
        help="Large images are downscaled for speed. Use a larger value for higher-resolution output.",
    )

    st.sidebar.header("2. Mode")
    mode = st.sidebar.radio(
        "Enhancement mode", ["Auto", "Manual"], horizontal=True,
        help="Auto selects every parameter from the image statistics.",
    ).lower()

    params = {}
    if mode == "manual":
        d = svc.MANUAL_DEFAULTS
        st.sidebar.header("3. Parameters")
        with st.sidebar.expander("Gamma correction", expanded=True):
            gm = st.radio("Gamma source", ["AGCC formula (adaptive)", "Manual value"])
            if gm.startswith("Manual"):
                params["gamma_mode"] = "manual"
                params["gamma"] = st.slider("Gamma", 0.3, 4.0, d["gamma"], 0.05,
                                            help=">1 brightens, <1 darkens")
            else:
                params["gamma_mode"] = "formula"
                params["local_gamma_blend"] = st.slider(
                    "Local (per-pixel) gamma blend", 0.0, 1.0, d["local_gamma_blend"], 0.05)
        with st.sidebar.expander("Colour & contrast", expanded=True):
            params["color_correction"] = st.checkbox("Colour correction (channel balance)", d["color_correction"])
            params["contrast_stretch"] = st.checkbox("Contrast stretching", d["contrast_stretch"])
            params["local_strength"] = st.slider("Local contrast strength (CLAHE)", 0.0, 1.0, d["local_strength"], 0.05)
            params["clip_limit"] = st.slider("CLAHE clip limit", 1.0, 8.0, d["clip_limit"], 0.5)
            params["tile"] = st.select_slider("CLAHE tile grid", options=[2, 4, 8, 16], value=d["tile"])
        with st.sidebar.expander("Denoise & sharpen", expanded=True):
            params["denoise_h"] = st.slider("Denoise strength (NLM h, 0 = off)", 0.0, 15.0, d["denoise_h"], 0.5)
            params["sharpen_amount"] = st.slider("Sharpen amount (0 = off)", 0.0, 3.0, d["sharpen_amount"], 0.1)
            params["sharpen_sigma"] = st.slider("Sharpen radius (sigma)", 0.5, 4.0, d["sharpen_sigma"], 0.25)
        if st.sidebar.button("Reset parameters"):
            st.session_state.clear()
            st.rerun()
    return files, max_side, mode, params


def show_comparison(before, after, key_prefix: str):
    st.subheader("Before / After")
    tab_side, tab_slider, tab_blend = st.tabs(["Side by side", "Split slider", "Blend"])
    with tab_side:
        c1, c2 = st.columns(2)
        c1.image(before, caption="Original", width="stretch", clamp=True)
        c2.image(after, caption="Enhanced", width="stretch", clamp=True)
    with tab_slider:
        pos = st.slider("Divider position (left = original, right = enhanced)",
                        0.0, 1.0, 0.5, 0.01, key=f"pos_{key_prefix}")
        st.image(svc.split_view(before, after, pos), width="stretch", clamp=True)
    with tab_blend:
        a = st.slider("Enhancement amount", 0.0, 1.0, 1.0, 0.05,
                      help="0 = original, 1 = fully enhanced", key=f"blend_{key_prefix}")
        st.image(svc.blend(before, after, a), width="stretch", clamp=True)


def show_analysis(before, after, res):
    st.subheader("Analysis")
    left, right = st.columns([1, 1])
    with left:
        rows = svc.metric_table(before, after)
        st.dataframe(
            [{"Metric": r["metric"], "Before": round(r["before"], 4), "After": round(r["after"], 4),
              "Change": round(r["change"], 4)} for r in rows],
            hide_index=True, width="stretch")
        st.caption(f"Gamma used: **{res['gamma']:.3f}** · Processing time: **{res['runtime']:.2f}s**")
    with right:
        st.caption("Luminance histogram")
        st.line_chart({"Before": svc.luminance_histogram(before), "After": svc.luminance_histogram(after)})
    with st.expander("Parameters used"):
        st.json({k: (v if not isinstance(v, (np.floating, np.integer)) else float(v))
                 for k, v in res["params"].items()})
    with st.expander("Pipeline steps"):
        steps = res["steps"]
        cols = st.columns(min(4, len(steps)))
        for i, (name, img) in enumerate(steps.items()):
            cols[i % len(cols)].image(img, caption=name, width="stretch", clamp=True)


def make_montage(images, columns=3, target_height=260):
    if not images:
        return np.zeros((target_height, target_height, 3), np.float32)

    tiles = []
    for image in images:
        h, w = image.shape[:2]
        target_width = max(1, int(round(w * target_height / h)))
        tile = cv2.resize(image, (target_width, target_height), interpolation=cv2.INTER_AREA)
        tiles.append(to_float_rgb(tile))

    rows = []
    for start in range(0, len(tiles), columns):
        row = tiles[start:start + columns]
        row_width = sum(tile.shape[1] for tile in row)
        canvas = np.ones((target_height, row_width, 3), np.float32)
        x = 0
        for tile in row:
            canvas[:, x:x + tile.shape[1]] = tile
            x += tile.shape[1]
        rows.append(canvas)

    width = max(row.shape[1] for row in rows)
    padded_rows = []
    for row in rows:
        if row.shape[1] < width:
            padding = np.ones((target_height, width - row.shape[1], 3), np.float32)
            row = np.concatenate([row, padding], axis=1)
        padded_rows.append(row)
    return np.concatenate(padded_rows, axis=0)


def to_float_rgb(image):
    return np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)


def show_batch_statistics(results):
    rows = []
    runtime_total = 0.0
    combined_before = None
    combined_after = None

    for _, before, res in results:
        after = res["final"]
        runtime_total += res["runtime"]
        for row in svc.metric_table(before, after):
            rows.append(row)

        histogram_before = svc.luminance_histogram(before)
        histogram_after = svc.luminance_histogram(after)
        if combined_before is None:
            combined_before = histogram_before.astype(np.float64)
            combined_after = histogram_after.astype(np.float64)
        else:
            combined_before += histogram_before
            combined_after += histogram_after

    metric_names = sorted({row["metric"] for row in rows})
    summary = []
    for metric in metric_names:
        metric_rows = [row for row in rows if row["metric"] == metric]
        before_average = sum(row["before"] for row in metric_rows) / len(metric_rows)
        after_average = sum(row["after"] for row in metric_rows) / len(metric_rows)
        summary.append({
            "Metric": metric,
            "Average before": round(before_average, 4),
            "Average after": round(after_average, 4),
            "Average change": round(after_average - before_average, 4),
        })

    st.subheader("All-image statistics")
    st.caption(
        f"Processed **{len(results)}** images in total "
        f"**{runtime_total:.2f}s** (average **{runtime_total / len(results):.2f}s** per image)."
    )
    st.dataframe(summary, hide_index=True, width="stretch")
    st.caption("Combined luminance histogram")
    st.line_chart({"Before": combined_before, "After": combined_after})


def main():
    st.title("🖼️ Adaptive Image Enhancement")
    st.write("Upload one or more dark, low-contrast or colour-cast images. **Auto** mode chooses all "
             "parameters for you; **Manual** mode lets you control every stage.")
    files, max_side, mode, params = sidebar_controls()

    if not files:
        st.info("⬅️ Upload an image or more images in the sidebar to get started.")
        return

    params_key = tuple(sorted(params.items()))

    # ---------- process everything up front (so the progress bar is meaningful)
    progress = st.progress(0.0, text="Enhancing…") if len(files) > 1 else None
    results = []
    skipped = []
    for i, f in enumerate(files):
        data = f.getvalue()
        try:
            before = load(data, max_side)
            res = enhance(data, max_side, mode, params_key)
            results.append((f.name, before, res))
        except ValueError as exc:
            skipped.append((f.name, str(exc)))
        if progress:
            progress.progress((i + 1) / len(files), text=f"Enhanced {i + 1}/{len(files)}: {f.name}")
    if progress:
        progress.empty()

    for name, msg in skipped:
        st.warning(f"**{name}** — skipped: {msg}")

    if not results:
        st.error("None of the uploaded files could be processed.")
        return

    st.success(f"Processed **{len(results)}** image(s) in **{mode}** mode.")

    # ---------- batch download (ZIP) at the top so it's easy to find
    if len(results) > 1:
        with st.expander("Download options", expanded=False):
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                for name, _, res in results:
                    base = name.rsplit(".", 1)[0]
                    z.writestr(f"{base}_enhanced.png", svc.encode_image(res["final"], "PNG"))
            st.download_button(
                "⬇️ Download all as ZIP (PNG)",
                buf.getvalue(),
                file_name="enhanced_images.zip",
                mime="application/zip",
                key="download_zip",
            )

    if len(results) > 1:
        show_all_images = st.session_state.get("show_all_images", False)
        button_label = "Hide all images together" if show_all_images else "View all images together"
        if st.button(button_label, key="toggle_all_images"):
            st.session_state["show_all_images"] = not show_all_images
            st.rerun()

        if st.session_state.get("show_all_images", False):
            st.subheader("All images together")
            combined_tab, enhanced_tab, grid_tab = st.tabs(
                ["Combined montage", "Enhanced-only montage", "Side-by-side grid"]
            )

            with combined_tab:
                paired_images = []
                for _, before, res in results:
                    paired_images.extend([before, res["final"]])
                combined = make_montage(paired_images, columns=2)
                st.image(combined, caption="Original and enhanced images", width="stretch", clamp=True)
                st.download_button(
                    "Download comparison montage (PNG)",
                    svc.encode_image(combined, "PNG"),
                    file_name="comparison_montage.png",
                    mime="image/png",
                    key="download_comparison_montage",
                )

            with enhanced_tab:
                enhanced_montage = make_montage(
                    [res["final"] for _, _, res in results],
                    columns=min(3, len(results)),
                )
                st.image(enhanced_montage, caption="Enhanced images", width="stretch", clamp=True)
                st.download_button(
                    "Download enhanced montage (PNG)",
                    svc.encode_image(enhanced_montage, "PNG"),
                    file_name="enhanced_montage.png",
                    mime="image/png",
                    key="download_enhanced_montage",
                )

            with grid_tab:
                for start in range(0, len(results), 2):
                    batch = results[start:start + 2]
                    cols = st.columns(2)
                    for col, (name, before, res) in zip(cols, batch):
                        with col:
                            st.caption(name)
                            original_col, enhanced_col = st.columns(2)
                            original_col.image(before, caption="Original", width="stretch", clamp=True)
                            enhanced_col.image(res["final"], caption="Enhanced", width="stretch", clamp=True)

            show_batch_statistics(results)

    # ---------- per-image detail
    single = len(results) == 1
    for name, before, res in results:
        after = res["final"]
        base = name.rsplit(".", 1)[0]
        with st.expander(f"📷 {name}", expanded=single):
            show_comparison(before, after, key_prefix=name)
            st.subheader("Download")
            c1, c2, _ = st.columns([1, 1, 3])
            c1.download_button(
                "⬇️ PNG (lossless)",
                svc.encode_image(after, "PNG"),
                file_name=f"{base}_enhanced.png",
                mime="image/png",
                key=f"png_{name}",
            )
            c2.download_button(
                "⬇️ JPEG",
                svc.encode_image(after, "JPEG", 95),
                file_name=f"{base}_enhanced.jpg",
                mime="image/jpeg",
                key=f"jpg_{name}",
            )
            show_analysis(before, after, res)


main()