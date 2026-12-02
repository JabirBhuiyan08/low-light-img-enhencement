"""
Integration layer between the algorithms (agcc_core, part1-3) and the Streamlit UI.
No Streamlit code here, so everything can be unit-tested.
"""
import io
import time
import numpy as np
import cv2
from PIL import Image

from agcc_core import to_float_rgb, adaptive_gamma_value, color_correction_rgb_mean, contrast_stretching
from part1_image_analysis_traditional import analyze_image, estimate_noise_sigma
from part2_denoise_sharpen import non_local_means, detail_preserving_sharpening
from part3_adaptive_algorithm import (
    adaptive_pipeline, adaptive_gamma, adaptive_local_contrast,
    illumination_analysis, select_parameters,
)

ALLOWED_TYPES = ["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"]
MAX_PIXELS = 150_000_000

# Default manual parameters (also used to initialise the sliders)
MANUAL_DEFAULTS = {
    "gamma_mode": "formula",     # "formula" (AGCC) | "manual"
    "gamma": 1.5,
    "local_gamma_blend": 0.0,
    "color_correction": True,
    "contrast_stretch": True,
    "clip_limit": 2.0,
    "tile": 8,
    "local_strength": 0.7,
    "denoise_h": 0.0,
    "sharpen_amount": 1.0,
    "sharpen_sigma": 1.5,
}


# ---------------------------------------------------------------- I/O
def decode_image(data: bytes, max_side=None) -> np.ndarray:
    """Bytes -> float32 RGB [0,1]. Handles RGBA/grayscale/palette and EXIF rotation."""
    try:
        pil = Image.open(io.BytesIO(data))
        pil.load()
    except Exception as exc:
        raise ValueError(f"Could not read the image: {exc}") from exc
    if pil.width * pil.height > MAX_PIXELS:
        raise ValueError("Image is too large (over 50 megapixels).")
    from PIL import ImageOps
    pil = ImageOps.exif_transpose(pil)
    if pil.mode in ("RGBA", "LA") or (pil.mode == "P" and "transparency" in pil.info):
        bg = Image.new("RGB", pil.size, (255, 255, 255))
        bg.paste(pil.convert("RGBA"), mask=pil.convert("RGBA").split()[-1])
        pil = bg
    img = np.asarray(pil.convert("RGB"), dtype=np.float32) / 255.0
    if max_side:
        h, w = img.shape[:2]
        s = max_side / max(h, w)
        if s < 1.0:
            img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img


def encode_image(image: np.ndarray, fmt="PNG", quality=95) -> bytes:
    """float RGB -> bytes for download."""
    arr = (to_float_rgb(image) * 255).round().astype(np.uint8)
    buf = io.BytesIO()
    kwargs = {"quality": quality} if fmt.upper() in ("JPEG", "JPG") else {}
    Image.fromarray(arr).save(buf, format="JPEG" if fmt.upper() == "JPG" else fmt.upper(), **kwargs)
    return buf.getvalue()


# ---------------------------------------------------------------- enhancement
def auto_enhance(image: np.ndarray) -> dict:
    """Fully automatic mode = proposed adaptive pipeline."""
    res = adaptive_pipeline(image, return_steps=True)
    res["params"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res["params"].items()}
    return res


def manual_enhance(image: np.ndarray, **overrides) -> dict:
    """Manual mode: every stage is controlled by a slider/toggle."""
    p = {**MANUAL_DEFAULTS, **overrides}
    start = time.time()
    image = to_float_rgb(image)
    steps = {"input": image}

    if p["gamma_mode"] == "manual":
        gamma = float(p["gamma"])
        cur = np.clip(np.power(image, 1.0 / max(gamma, 0.1)), 0, 1)
    else:
        illum = illumination_analysis(image)["illumination_map"]
        cur, gamma = adaptive_gamma(image, per_pixel_blend=p["local_gamma_blend"], illum_map=illum)
    steps["gamma"] = cur

    if p["color_correction"]:
        cur = color_correction_rgb_mean(cur)
        steps["color"] = cur
    if p["contrast_stretch"]:
        cur = contrast_stretching(cur)
        steps["stretch"] = cur
    if p["local_strength"] > 0:
        t = int(p["tile"])
        cur = adaptive_local_contrast(cur, p["clip_limit"], (t, t), p["local_strength"])
        steps["local_contrast"] = cur
    if p["denoise_h"] > 0:
        cur = non_local_means(cur, h=p["denoise_h"], h_color=p["denoise_h"])
        steps["denoised"] = cur
    if p["sharpen_amount"] > 0:
        cur = detail_preserving_sharpening(cur, sigma=p["sharpen_sigma"], amount=p["sharpen_amount"])
        steps["sharpened"] = cur

    return {"final": np.clip(cur, 0, 1), "gamma": gamma, "params": p,
            "steps": steps, "runtime": time.time() - start}


def run_enhancement(image: np.ndarray, mode="auto", **manual_params) -> dict:
    if mode == "auto":
        return auto_enhance(image)
    if mode == "manual":
        return manual_enhance(image, **manual_params)
    raise ValueError(f"Unknown mode: {mode}")


# ---------------------------------------------------------------- reporting
def metric_table(before: np.ndarray, after: np.ndarray) -> list:
    keys = ("brightness", "contrast_std", "entropy", "noise_sigma", "sharpness")
    a, b = analyze_image(before), analyze_image(after)
    return [{"metric": k, "before": a[k], "after": b[k], "change": b[k] - a[k]} for k in keys]


def luminance_histogram(image: np.ndarray, bins=64) -> np.ndarray:
    g = 0.2126 * image[..., 0] + 0.7152 * image[..., 1] + 0.0722 * image[..., 2]
    return np.histogram(g, bins=bins, range=(0, 1))[0]


def blend(before: np.ndarray, after: np.ndarray, alpha: float) -> np.ndarray:
    """alpha=0 -> before, alpha=1 -> after."""
    return np.clip((1 - alpha) * before + alpha * after, 0, 1)


def split_view(before: np.ndarray, after: np.ndarray, position: float) -> np.ndarray:
    """Left part (up to `position` in [0,1]) shows 'before', right part shows 'after', with a divider line."""
    out = after.copy()
    x = int(round(position * before.shape[1]))
    out[:, :x] = before[:, :x]
    if 0 < x < out.shape[1]:
        lw = max(1, out.shape[1] // 400)
        out[:, max(0, x - lw):x + lw] = 1.0
    return out
