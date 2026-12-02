"""
Part 3: Proposed Adaptive Algorithm
- Adaptive gamma correction
- Illumination analysis
- Adaptive local contrast enhancement
- Automatic parameter selection
- Integrating denoising and sharpening
- Final adaptive pipeline
"""
import os
import time
import cv2
import numpy as np

from agcc_core import (
    to_float_rgb, adaptive_gamma_value, color_correction_rgb_mean, contrast_stretching,
)
from part1_image_analysis_traditional import (
    analyze_image, estimate_noise_sigma, to_gray, load_image,
)
from part2_denoise_sharpen import (
    non_local_means, bilateral_filter, detail_preserving_sharpening, edge_density,
)


# ----------------------------------------------------------------------------
# 1. Illumination analysis
# ----------------------------------------------------------------------------
def illumination_analysis(image):
    """
    Characterise lighting using luminance statistics and a smooth illumination map.
    Returns dict with: mean, dark_ratio, bright_ratio, unevenness, category.
    """
    g = to_gray(image)
    illum = cv2.GaussianBlur(g, (0, 0), max(g.shape) / 30.0)   # low-frequency illumination
    mean = float(g.mean())
    dark_ratio = float(np.mean(g < 0.2))
    bright_ratio = float(np.mean(g > 0.8))
    unevenness = float(np.std(illum) / (np.mean(illum) + 1e-8))   # coefficient of variation

    if mean < 0.25:
        category = "very_dark"
    elif mean < 0.40:
        category = "dark"
    elif mean > 0.70:
        category = "bright"
    else:
        category = "normal"
    return {"mean": mean, "dark_ratio": dark_ratio, "bright_ratio": bright_ratio,
            "unevenness": unevenness, "category": category, "illumination_map": illum}


# ----------------------------------------------------------------------------
# 2. Adaptive gamma correction
# ----------------------------------------------------------------------------
def adaptive_gamma(image, gamma_control=2.0, per_pixel_blend=0.0, illum_map=None):
    """
    Global gamma from the AGCC formula. Optionally blend in a spatially varying gamma
    (darker regions get a stronger correction) via per_pixel_blend in [0, 1].
    """
    image = to_float_rgb(image)
    gamma = adaptive_gamma_value(image, gamma_control)
    global_out = np.power(image, 1.0 / gamma)
    if per_pixel_blend <= 0 or illum_map is None:
        return np.clip(global_out, 0, 1), gamma
    local_gamma = 1.0 + (gamma - 1.0) * (1.0 - illum_map)[..., None]     # dark -> larger gamma
    local_out = np.power(image, 1.0 / np.maximum(local_gamma, 0.1))
    out = (1 - per_pixel_blend) * global_out + per_pixel_blend * local_out
    return np.clip(out, 0, 1), gamma


# ----------------------------------------------------------------------------
# 3. Adaptive local contrast enhancement
# ----------------------------------------------------------------------------
def adaptive_local_contrast(image, clip_limit=2.0, tile_grid=(8, 8), strength=1.0):
    """CLAHE on LAB-L, blended with the input by `strength` in [0, 1]."""
    image = to_float_rgb(image)
    img8 = (image * 255).astype(np.uint8)
    lab = cv2.cvtColor(img8, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid).apply(lab[:, :, 0])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0
    return np.clip((1 - strength) * image + strength * enhanced, 0, 1)


# ----------------------------------------------------------------------------
# 4. Automatic parameter selection
# ----------------------------------------------------------------------------
def select_parameters(image):
    """
    Derive every parameter from image statistics - no manual tuning.
      * clip_limit      <- low global contrast / low entropy => stronger CLAHE
      * contrast blend  <- strong enhancement only for dark / low contrast images
      * denoise h       <- proportional to estimated noise sigma
      * sharpen amount  <- lower for noisy images, higher for blurry ones
    """
    stats = analyze_image(image)
    illum = illumination_analysis(image)
    sigma_n = stats["noise_sigma"]

    # contrast: std ~0.05 (flat) .. 0.25 (good)
    contrast_deficit = float(np.clip((0.25 - stats["contrast_std"]) / 0.20, 0, 1))
    clip_limit = 1.5 + 2.5 * contrast_deficit                      # 1.5 .. 4.0
    local_strength = 0.4 + 0.5 * contrast_deficit                  # 0.4 .. 0.9
    if illum["category"] == "bright":
        local_strength *= 0.6

    # uneven lighting -> mix in some spatially varying gamma
    per_pixel_blend = float(np.clip(illum["unevenness"] * 1.5, 0.0, 0.5))

    # noise measured in 8-bit units for NLM strength
    sigma_255 = sigma_n * 255.0
    nlm_h = float(np.clip(0.8 * sigma_255, 0, 12))
    denoise = nlm_h > 1.5

    # sharpness: noisy images get gentler sharpening
    noise_factor = float(np.clip(1.0 - sigma_255 / 15.0, 0.3, 1.0))
    sharpen_amount = 1.4 * noise_factor

    tile = (8, 8) if min(image.shape[:2]) >= 256 else (4, 4)
    return {
        "illumination": illum["category"], "noise_sigma_255": sigma_255,
        "clip_limit": clip_limit, "local_strength": local_strength, "tile_grid": tile,
        "per_pixel_gamma_blend": per_pixel_blend,
        "denoise": denoise, "nlm_h": nlm_h,
        "sharpen_amount": sharpen_amount,
    }


# ----------------------------------------------------------------------------
# 5/6. Final adaptive pipeline (gamma -> colour -> stretch -> local contrast -> denoise -> sharpen)
# ----------------------------------------------------------------------------
def adaptive_pipeline(image, return_steps=False, params=None):
    """
    Proposed pipeline:
      1. Illumination analysis + automatic parameter selection
      2. Adaptive gamma correction (global + optional local)
      3. Colour correction (channel-mean compensation)
      4. Contrast stretching
      5. Adaptive local contrast (CLAHE, strength auto-selected)
      6. Noise-aware denoising (NLM strength follows estimated noise; skipped for clean images)
      7. Detail-preserving sharpening (edge-guided, luminance only)
    """
    start = time.time()
    image = to_float_rgb(image)
    illum = illumination_analysis(image)
    p = params or select_parameters(image)

    s1, gamma = adaptive_gamma(image, per_pixel_blend=p["per_pixel_gamma_blend"],
                               illum_map=illum["illumination_map"])
    s2 = color_correction_rgb_mean(s1)
    s3 = contrast_stretching(s2)
    s4 = adaptive_local_contrast(s3, p["clip_limit"], p["tile_grid"], p["local_strength"])

    # Contrast enhancement amplifies noise, so denoise the *enhanced* result.
    noise_after = estimate_noise_sigma(s4) * 255.0
    h = float(np.clip(0.8 * noise_after, 0, 12))
    s5 = non_local_means(s4, h=h, h_color=h) if h > 1.5 else s4

    s6 = detail_preserving_sharpening(s5, amount=p["sharpen_amount"])
    out = np.clip(s6, 0, 1)

    result = {"final": out, "gamma": gamma, "params": p, "runtime": time.time() - start}
    if return_steps:
        result["steps"] = {"input": image, "gamma": s1, "color": s2, "stretch": s3,
                           "local_contrast": s4, "denoised": s5, "sharpened": s6}
    return result


def compare_with_baselines(image, reference=None):
    """Compare proposed pipeline against original AGCC and the earlier hybrid."""
    from agcc_core import original_agcc, improved_hybrid_agcc, evaluate_with_reference
    outs = {
        "Original": to_float_rgb(image),
        "AGCC": original_agcc(image)["final"],
        "AGCC+CLAHE+Bilateral": improved_hybrid_agcc(image)["final"],
        "Proposed adaptive": adaptive_pipeline(image)["final"],
    }
    rows = []
    for name, out in outs.items():
        row = {"method": name}
        a = analyze_image(out)
        row.update({k: a[k] for k in ("brightness", "contrast_std", "entropy", "noise_sigma", "sharpness")})
        if reference is not None:
            row.update(evaluate_with_reference(out, reference))
        rows.append(row)
    return outs, rows


if __name__ == "__main__":
    import sys
    from part1_image_analysis_traditional import print_table, plot_comparison, save_image
    if len(sys.argv) < 2:
        print("Usage: python part3_adaptive_algorithm.py <image_path> [reference_path]")
        sys.exit(1)
    img = load_image(sys.argv[1], max_side=1024)
    ref = load_image(sys.argv[2], max_side=1024) if len(sys.argv) > 2 else None
    res = adaptive_pipeline(img, return_steps=True)
    print("Selected parameters:")
    for k, v in res["params"].items():
        print(f"  {k}: {v}")
    print(f"Gamma = {res['gamma']:.3f}, runtime = {res['runtime']:.2f}s\n")
    outs, rows = compare_with_baselines(img, ref)
    print_table(rows)
    os.makedirs("results", exist_ok=True)
    plot_comparison(outs, "results/part3_comparison.png")
    plot_comparison(res["steps"], "results/part3_steps.png")
    save_image(res["final"], "results/part3_final.png")
    print("\nSaved results to ./results")
