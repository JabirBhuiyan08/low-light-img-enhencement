"""
Part 2: Denoising and Sharpening
- Gaussian and median filtering
- Bilateral filtering
- Non-local means
- Unsharp masking
- Sobel edge detection
- Detail-preserving sharpening
"""
import os
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from agcc_core import to_float_rgb


def _u8(image):
    return (to_float_rgb(image) * 255).round().astype(np.uint8)


def _f32(image_u8):
    return image_u8.astype(np.float32) / 255.0


# ----------------------------------------------------------------------------
# Noise helper (for testing the denoisers)
# ----------------------------------------------------------------------------
def add_gaussian_noise(image, sigma=0.03, seed=0):
    rng = np.random.default_rng(seed)
    image = to_float_rgb(image)
    return np.clip(image + rng.normal(0, sigma, image.shape).astype(np.float32), 0, 1)


# ----------------------------------------------------------------------------
# Denoising
# ----------------------------------------------------------------------------
def gaussian_filter(image, ksize=5, sigma=1.0):
    ksize = ksize if ksize % 2 == 1 else ksize + 1
    return cv2.GaussianBlur(to_float_rgb(image), (ksize, ksize), sigma)


def median_filter(image, ksize=3):
    ksize = ksize if ksize % 2 == 1 else ksize + 1
    return _f32(cv2.medianBlur(_u8(image), ksize))


def bilateral_filter(image, d=7, sigma_color=50, sigma_space=50):
    return _f32(cv2.bilateralFilter(_u8(image), d, sigma_color, sigma_space))


def non_local_means(image, h=5, h_color=5, template_window=7, search_window=21):
    """Colour non-local means. h controls filter strength (higher = more smoothing)."""
    bgr = cv2.cvtColor(_u8(image), cv2.COLOR_RGB2BGR)
    out = cv2.fastNlMeansDenoisingColored(bgr, None, h, h_color, template_window, search_window)
    return _f32(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))


# ----------------------------------------------------------------------------
# Sharpening
# ----------------------------------------------------------------------------
def unsharp_mask(image, sigma=1.5, amount=1.0, threshold=0.0):
    """
    Classic unsharp masking:  out = img + amount * (img - blur(img)).
    Differences smaller than `threshold` are ignored (avoids amplifying noise).
    """
    image = to_float_rgb(image)
    blur = cv2.GaussianBlur(image, (0, 0), sigma)
    detail = image - blur
    if threshold > 0:
        detail = np.where(np.abs(detail) < threshold, 0.0, detail)
    return np.clip(image + amount * detail, 0.0, 1.0)


def sobel_edges(image, ksize=3, normalize=True):
    """Return Sobel gradient magnitude map (H x W) computed on luminance."""
    g = cv2.cvtColor(_u8(image), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=ksize)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    if normalize:
        mag = mag / (mag.max() + 1e-8)
    return mag


def edge_density(image, threshold=0.15):
    """Fraction of pixels whose normalised Sobel magnitude exceeds `threshold`."""
    return float(np.mean(sobel_edges(image) > threshold))


def detail_preserving_sharpening(image, sigma=1.5, amount=1.2, edge_low=0.05, edge_high=0.30, max_boost=0.15):
    """
    Edge-guided sharpening applied on luminance only.
      * Sobel edge map is turned into a soft mask: flat areas -> 0 (noise is not boosted),
        real edges -> 1.
      * The detail layer is clipped to +/- max_boost to prevent halos / overshoot.
      * Chroma is untouched, so colours are preserved.
    """
    image = to_float_rgb(image)
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)          # float32 input: L in [0,100]
    L = lab[:, :, 0] / 100.0

    edges = sobel_edges(image)
    edges = cv2.GaussianBlur(edges, (0, 0), 1.0)
    mask = np.clip((edges - edge_low) / (edge_high - edge_low + 1e-8), 0.0, 1.0)

    detail = L - cv2.GaussianBlur(L, (0, 0), sigma)
    detail = np.clip(detail, -max_boost, max_boost)
    L_new = np.clip(L + amount * mask * detail, 0.0, 1.0)

    lab[:, :, 0] = L_new * 100.0
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0.0, 1.0)


# ----------------------------------------------------------------------------
# Comparison utilities
# ----------------------------------------------------------------------------
def denoising_methods(noisy):
    return {
        "Noisy": noisy,
        "Gaussian": gaussian_filter(noisy, 5, 1.0),
        "Median": median_filter(noisy, 3),
        "Bilateral": bilateral_filter(noisy),
        "Non-local means": non_local_means(noisy),
    }


def sharpening_methods(image):
    return {
        "Input": image,
        "Unsharp mask": unsharp_mask(image),
        "Detail-preserving": detail_preserving_sharpening(image),
    }


def evaluate_denoising(clean, results):
    rows = []
    for name, out in results.items():
        rows.append({
            "method": name,
            "psnr": float(peak_signal_noise_ratio(clean, out, data_range=1.0)),
            "ssim": float(structural_similarity(clean, out, channel_axis=2, data_range=1.0)),
        })
    return rows


def plot_results(results, path=None, show=False, extra_edge_map=None):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    items = list(results.items())
    if extra_edge_map is not None:
        items.append(("Sobel edges", extra_edge_map))
    fig, axes = plt.subplots(1, len(items), figsize=(3.2 * len(items), 3.4))
    axes = np.atleast_1d(axes)
    for ax, (name, img) in zip(axes, items):
        ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
        ax.set_title(name, fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    if path:
        plt.savefig(path, dpi=130)
    if show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    import sys
    from part1_image_analysis_traditional import load_image
    if len(sys.argv) < 2:
        print("Usage: python part2_denoise_sharpen.py <image_path>")
        sys.exit(1)
    clean = load_image(sys.argv[1], max_side=768)
    noisy = add_gaussian_noise(clean, 0.04)
    den = denoising_methods(noisy)
    print("Denoising (vs. clean image):")
    for r in evaluate_denoising(clean, den):
        print(f"  {r['method']:<18} PSNR={r['psnr']:.2f}  SSIM={r['ssim']:.4f}")
    os.makedirs("results", exist_ok=True)
    plot_results(den, "results/part2_denoising.png")
    plot_results(sharpening_methods(clean), "results/part2_sharpening.png", extra_edge_map=sobel_edges(clean))
    print("Saved results/part2_denoising.png and results/part2_sharpening.png")
