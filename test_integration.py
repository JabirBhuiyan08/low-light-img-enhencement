"""
Integration and application tests.   Run:  pytest -v test_integration.py
"""
import io
import numpy as np
import pytest
from PIL import Image

import enhancement_service as svc


# ------------------------------------------------------------------ fixtures
def make_dark_image(h=240, w=320, seed=0):
    rng = np.random.default_rng(seed)
    x, y = np.linspace(0, 1, w), np.linspace(0, 1, h)
    img = np.stack([np.outer(y, x)] * 3, -1) * 0.35 * np.array([0.5, 1.0, 0.9])
    img[60:140, 80:200] += 0.15
    return np.clip(img + rng.normal(0, 0.015, img.shape), 0, 1).astype(np.float32)


def to_bytes(arr, fmt="PNG", mode="RGB"):
    pil = Image.fromarray((arr * 255).astype(np.uint8)).convert(mode)
    buf = io.BytesIO()
    pil.save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture(scope="module")
def dark():
    return make_dark_image()


# ------------------------------------------------------------------ I/O
@pytest.mark.parametrize("fmt,mode", [("PNG", "RGB"), ("JPEG", "RGB"), ("PNG", "RGBA"),
                                      ("PNG", "L"), ("BMP", "RGB"), ("WEBP", "RGB")])
def test_decode_various_formats(dark, fmt, mode):
    img = svc.decode_image(to_bytes(dark, fmt, mode))
    assert img.shape == dark.shape and img.dtype == np.float32
    assert 0.0 <= img.min() and img.max() <= 1.0


def test_decode_resizes_large(dark):
    big = np.tile(dark, (4, 4, 1))
    img = svc.decode_image(to_bytes(big), max_side=512)
    assert max(img.shape[:2]) == 512


def test_decode_invalid_bytes_raises():
    with pytest.raises(ValueError):
        svc.decode_image(b"this is not an image")


@pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
def test_encode_roundtrip(dark, fmt):
    out = svc.decode_image(svc.encode_image(dark, fmt))
    assert out.shape == dark.shape
    assert np.abs(out - dark).mean() < 0.02


# ------------------------------------------------------------------ enhancement
def test_auto_mode_improves_dark_image(dark):
    res = svc.run_enhancement(dark, "auto")
    out = res["final"]
    assert out.shape == dark.shape and np.isfinite(out).all()
    assert 0 <= out.min() and out.max() <= 1
    rows = {r["metric"]: r for r in svc.metric_table(dark, out)}
    assert rows["brightness"]["after"] > rows["brightness"]["before"]
    assert rows["entropy"]["after"] > rows["entropy"]["before"]
    assert {"input", "gamma", "sharpened"} <= set(res["steps"])


def test_manual_mode_defaults_run(dark):
    res = svc.run_enhancement(dark, "manual")
    assert res["final"].shape == dark.shape and np.isfinite(res["final"]).all()


def test_manual_gamma_slider_is_monotonic(dark):
    kw = dict(gamma_mode="manual", color_correction=False, contrast_stretch=False,
              local_strength=0.0, denoise_h=0.0, sharpen_amount=0.0)
    b1 = svc.manual_enhance(dark, gamma=1.0, **kw)["final"].mean()
    b2 = svc.manual_enhance(dark, gamma=2.0, **kw)["final"].mean()
    b3 = svc.manual_enhance(dark, gamma=3.0, **kw)["final"].mean()
    assert b1 < b2 < b3
    assert np.allclose(svc.manual_enhance(dark, gamma=1.0, **kw)["final"], dark, atol=1e-6)


def test_manual_all_stages_off_is_identity_with_gamma_1(dark):
    out = svc.manual_enhance(dark, gamma_mode="manual", gamma=1.0, color_correction=False,
                             contrast_stretch=False, local_strength=0, denoise_h=0, sharpen_amount=0)["final"]
    assert np.allclose(out, dark, atol=1e-6)


def test_manual_denoise_slider_reduces_noise(dark):
    off = svc.manual_enhance(dark, denoise_h=0.0, sharpen_amount=0.0)["final"]
    on = svc.manual_enhance(dark, denoise_h=10.0, sharpen_amount=0.0)["final"]
    from part1_image_analysis_traditional import estimate_noise_sigma
    assert estimate_noise_sigma(on) < estimate_noise_sigma(off)


def test_manual_sharpen_slider_increases_sharpness(dark):
    from part1_image_analysis_traditional import sharpness_laplacian_var
    a = svc.manual_enhance(dark, sharpen_amount=0.0)["final"]
    b = svc.manual_enhance(dark, sharpen_amount=2.5)["final"]
    assert sharpness_laplacian_var(b) > sharpness_laplacian_var(a)


def test_unknown_mode_raises(dark):
    with pytest.raises(ValueError):
        svc.run_enhancement(dark, "turbo")


# ------------------------------------------------------------------ edge cases
@pytest.mark.parametrize("name,img", [
    ("black", np.zeros((64, 64, 3), np.float32)),
    ("white", np.ones((64, 64, 3), np.float32)),
    ("flat_gray", np.full((64, 64, 3), 0.5, np.float32)),
    ("tiny", np.random.default_rng(0).random((16, 16, 3)).astype(np.float32)),
    ("non_square", np.random.default_rng(1).random((50, 300, 3)).astype(np.float32)),
])
@pytest.mark.parametrize("mode", ["auto", "manual"])
def test_edge_case_images_do_not_crash(name, img, mode):
    out = svc.run_enhancement(img, mode)["final"]
    assert out.shape == img.shape
    assert np.isfinite(out).all() and 0 <= out.min() and out.max() <= 1


# ------------------------------------------------------------------ comparison helpers
def test_blend_and_split(dark):
    after = np.clip(dark * 2, 0, 1)
    assert np.allclose(svc.blend(dark, after, 0.0), dark)
    assert np.allclose(svc.blend(dark, after, 1.0), after)
    s = svc.split_view(dark, after, 0.5)
    assert s.shape == dark.shape
    assert np.allclose(s[:, :10], dark[:, :10])
    assert np.allclose(s[:, -10:], after[:, -10:])


def test_histogram_counts_all_pixels(dark):
    assert svc.luminance_histogram(dark).sum() == dark.shape[0] * dark.shape[1]


# ------------------------------------------------------------------ full UI test
def test_streamlit_app_runs_without_upload():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("app.py", default_timeout=60).run()
    assert not at.exception
    assert any("Upload an image" in i.value for i in at.info)


def test_end_to_end_pipeline_upload_to_download(dark):
    """upload bytes -> decode -> enhance -> encode -> decode again."""
    data = to_bytes(dark, "JPEG")
    img = svc.decode_image(data, max_side=1280)
    res = svc.run_enhancement(img, "auto")
    png = svc.encode_image(res["final"], "PNG")
    back = svc.decode_image(png)
    assert back.shape == img.shape


# ------------------------------------------------------------------ UI test with a simulated upload
class _FakeUpload:
    name = "dark_test.png"

    def __init__(self, data):
        self._data = data

    def getvalue(self):
        return self._data


def _ui_script(payload):
    import streamlit as st

    class F:
        name = "dark_test.png"

        def getvalue(self):
            return payload

        def __len__(self):
            return 1

        def __iter__(self):
            yield self

    st.sidebar.file_uploader = lambda *a, **k: F()
    with open("app.py", encoding="utf-8") as app_file:
        exec(compile(app_file.read(), "app.py", "exec"), {"__name__": "__main__"})


def _app_with_upload(payload: bytes):
    """Run app.py with st.file_uploader patched to return an in-memory file."""
    from streamlit.testing.v1 import AppTest
    return AppTest.from_function(_ui_script, args=(payload,), default_timeout=120)


def test_ui_auto_mode_with_upload(dark):
    at = _app_with_upload(to_bytes(dark)).run()
    assert not at.exception, at.exception
    assert any("Analysis" in s.value for s in at.subheader)
    assert any("Download" in s.value for s in at.subheader)


def test_ui_manual_mode_sliders_and_rerun(dark):
    at = _app_with_upload(to_bytes(dark)).run()
    at.sidebar.radio[0].set_value("Manual").run()
    assert not at.exception, at.exception
    labels = [s.label for s in at.sidebar.slider]
    assert any("Denoise" in l for l in labels) and any("Sharpen amount" in l for l in labels)
    # move a slider and make sure the app re-renders cleanly
    s = next(s for s in at.sidebar.slider if "Sharpen amount" in s.label)
    s.set_value(2.0).run()
    assert not at.exception, at.exception


def test_ui_invalid_file_shows_error():
    at = _app_with_upload(b"not an image").run()
    assert not at.exception
    assert len(at.error) == 1
