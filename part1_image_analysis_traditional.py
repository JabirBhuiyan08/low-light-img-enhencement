"""
Part 1: Image Analysis and Traditional Methods
- Image loading and preprocessing
- Brightness, contrast, entropy and noise analysis
- Gamma correction
- Histogram equalization
- CLAHE
- Baseline comparison
"""
import os
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from agcc_core import to_float_rgb, original_agcc


# ----------------------------------------------------------------------------
# 1. Loading and preprocessing
# ----------------------------------------------------------------------------
def load_image(path, max_side=None):
    """Load an image as float32 RGB in [0, 1]. Optionally resize so the longest side <= max_side."""
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return preprocess(rgb, max_side=max_side)


def preprocess(image, max_side=None):
    """Convert to float RGB [0,1] and optionally resize (keeps aspect ratio)."""
    image = to_float_rgb(image)
    if max_side is not None:
        h, w = image.shape[:2]
        scale = max_side / max(h, w)
        if scale < 1.0:
            image = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return image


def save_image(image, path):
    img8 = (to_float_rgb(image) * 255).round().astype(np.uint8)
    cv2.imwrite(path, cv2.cvtColor(img8, cv2.COLOR_RGB2BGR))


def to_gray(image):
    """Luminance (Rec.709) in [0, 1]."""
    image = to_float_rgb(image)
    return 0.2126 * image[:, :, 0] + 0.7152 * image[:, :, 1] + 0.0722 * image[:, :, 2]


# ----------------------------------------------------------------------------
# 2. Image analysis: brightness, contrast, entropy, noise
# ----------------------------------------------------------------------------
def brightness(image):
    """Mean luminance in [0, 1]."""
    return float(np.mean(to_gray(image)))


def contrast(image):
    """Global contrast = standard deviation of luminance."""
    return float(np.std(to_gray(image)))


def michelson_contrast(image):
    g = to_gray(image)
    lo, hi = np.percentile(g, 1), np.percentile(g, 99)
    return float((hi - lo) / (hi + lo + 1e-8))


def entropy(image):
    """Shannon entropy (bits) of the 8-bit luminance histogram. Max = 8."""
    g8 = (to_gray(image) * 255).astype(np.uint8)
    hist = np.bincount(g8.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def estimate_noise_sigma(image):
    """
    Fast noise standard deviation estimate (Immerkaer 1996), result in [0, 1] intensity units.
    Robust to image structure because the kernel cancels smooth gradients and edges.
    """
    g = to_gray(image).astype(np.float64)
    h, w = g.shape
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    conv = cv2.filter2D(g, -1, kernel, borderType=cv2.BORDER_REFLECT)
    sigma = np.sum(np.abs(conv[1:-1, 1:-1])) * np.sqrt(0.5 * np.pi) / (6.0 * (w - 2) * (h - 2))
    return float(sigma)


def sharpness_laplacian_var(image):
    """Variance of Laplacian - a standard focus/sharpness measure."""
    g8 = (to_gray(image) * 255).astype(np.uint8)
    return float(cv2.Laplacian(g8, cv2.CV_64F).var())


def analyze_image(image):
    """Return a dictionary with all analysis measures."""
    image = to_float_rgb(image)
    return {
        "brightness": brightness(image),
        "contrast_std": contrast(image),
        "contrast_michelson": michelson_contrast(image),
        "entropy": entropy(image),
        "noise_sigma": estimate_noise_sigma(image),
        "sharpness": sharpness_laplacian_var(image),
        "red_mean": float(image[:, :, 0].mean()),
        "green_mean": float(image[:, :, 1].mean()),
        "blue_mean": float(image[:, :, 2].mean()),
    }


# ----------------------------------------------------------------------------
# 3. Traditional enhancement methods
# ----------------------------------------------------------------------------
def gamma_correction(image, gamma=1.5):
    """Fixed gamma correction. gamma > 1 brightens, gamma < 1 darkens (out = in^(1/gamma))."""
    return np.clip(np.power(to_float_rgb(image), 1.0 / gamma), 0.0, 1.0)


def histogram_equalization(image, mode="lab"):
    """
    Global histogram equalization.
    mode='lab' equalizes only luminance (preserves colour); mode='rgb' equalizes each channel.
    """
    img8 = (to_float_rgb(image) * 255).astype(np.uint8)
    if mode == "rgb":
        out = np.dstack([cv2.equalizeHist(img8[:, :, c]) for c in range(3)])
    else:
        lab = cv2.cvtColor(img8, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = cv2.equalizeHist(lab[:, :, 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return out.astype(np.float32) / 255.0


def clahe(image, clip_limit=2.0, tile_grid_size=(8, 8)):
    """CLAHE applied on the L channel of LAB."""
    img8 = (to_float_rgb(image) * 255).astype(np.uint8)
    lab = cv2.cvtColor(img8, cv2.COLOR_RGB2LAB)
    eq = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    lab[:, :, 0] = eq.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0


# ----------------------------------------------------------------------------
# 4. Baseline comparison
# ----------------------------------------------------------------------------
def traditional_methods(image):
    """Run all baselines and return {name: output_image}."""
    image = to_float_rgb(image)
    return {
        "Original": image,
        "Gamma (1.5)": gamma_correction(image, 1.5),
        "Hist. Equalization": histogram_equalization(image),
        "CLAHE": clahe(image),
        "AGCC (original)": original_agcc(image)["final"],
    }


def baseline_comparison(image, reference=None):
    """
    Compare all baselines. Returns a list of dict rows (one per method).
    PSNR/SSIM are added only if a reference image is provided.
    """
    rows = []
    for name, out in traditional_methods(image).items():
        row = {"method": name}
        row.update(analyze_image(out))
        if reference is not None:
            ref = to_float_rgb(reference)
            row["psnr"] = float(peak_signal_noise_ratio(ref, out, data_range=1.0))
            row["ssim"] = float(structural_similarity(ref, out, channel_axis=2, data_range=1.0))
        rows.append(row)
    return rows


def print_table(rows, columns=None):
    columns = columns or [k for k in rows[0].keys() if k not in ("red_mean", "green_mean", "blue_mean")]
    print(" | ".join(f"{c:>18}" for c in columns))
    print("-" * (21 * len(columns)))
    for r in rows:
        print(" | ".join(f"{r[c]:>18}" if isinstance(r[c], str) else f"{r[c]:>18.4f}" for c in columns))


def plot_comparison(results, path=None, show=False):
    """Grid of images + luminance histograms."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(results)
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 5.5))
    for i, (name, img) in enumerate(results.items()):
        axes[0, i].imshow(img)
        axes[0, i].set_title(name, fontsize=9)
        axes[0, i].axis("off")
        axes[1, i].hist(to_gray(img).ravel(), bins=64, range=(0, 1), color="gray")
        axes[1, i].set_yticks([])
    plt.tight_layout()
    if path:
        plt.savefig(path, dpi=130)
    if show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python part1_image_analysis_traditional.py <image_path> [reference_path]")
        sys.exit(1)
    img = load_image(sys.argv[1], max_side=1024)
    ref = load_image(sys.argv[2], max_side=1024) if len(sys.argv) > 2 else None
    print_table(baseline_comparison(img, ref))
    os.makedirs("results", exist_ok=True)
    plot_comparison(traditional_methods(img), "results/part1_comparison.png")
    print("Saved results/part1_comparison.png")
