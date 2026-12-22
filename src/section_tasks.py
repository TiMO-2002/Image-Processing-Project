"""All 37 Section Tasks from `Tasks - Sheet1.pdf` supporting Gray, RGB, and Binary images.

Implemented cleanly using vectorized NumPy and sliding-window operations following the exact
mathematical formulas and directional masks taught in Labs 1-9 (FCAI Benha University).
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


# =============================================================================
# Internal Helpers
# =============================================================================

def _ensure_uint8(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.dtype == np.uint8:
        return arr
    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def _clip_uint8(arr: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def _odd_ksize(ksize: int) -> int:
    k = max(1, int(ksize))
    return k if k % 2 == 1 else k + 1


def apply_channelwise(img: np.ndarray, fn_2d) -> np.ndarray:
    """Apply a 2D grayscale function transparently to either 2D (Gray) or 3D (RGB) images."""
    arr = np.asarray(img)
    if arr.ndim == 2:
        return fn_2d(arr)
    if arr.ndim == 3:
        channels = [fn_2d(arr[:, :, c]) for c in range(arr.shape[2])]
        return np.stack(channels, axis=2)
    raise ValueError(f"Expected 2D Grayscale or 3D RGB image, got shape {arr.shape}")


def is_binary_image(img: np.ndarray) -> bool:
    arr = np.asarray(img)
    if arr.ndim != 2:
        return False
    uniq = np.unique(arr)
    return len(uniq) <= 2 and set(uniq.tolist()).issubset({0, 1, 255})


# =============================================================================
# 1. Conversion
# =============================================================================

def rgb2gray(img: np.ndarray, method: str = "luminance") -> np.ndarray:
    """Convert an RGB image to grayscale (or return copy if already grayscale).

    Methods:
    - "luminance": 0.299*R + 0.587*G + 0.114*B (standard ITU-R BT.601 luminance)
    - "weighted_lab": 0.4*R + 0.3*G + 0.3*B (Lab 1 option 2)
    - "average": (R + G + B) / 3 (Lab 1 option 1)
    - "red" / "green" / "blue": single channel (Lab 1 options 3-5)
    """
    arr = np.asarray(img)
    if arr.ndim == 2:
        return _ensure_uint8(arr).copy()
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Invalid image shape for rgb2gray: {arr.shape}")

    r = arr[:, :, 0].astype(np.float64)
    g = arr[:, :, 1].astype(np.float64)
    b = arr[:, :, 2].astype(np.float64)

    m = method.lower()
    if m == "luminance":
        gray = 0.299 * r + 0.587 * g + 0.114 * b
    elif m == "weighted_lab":
        gray = 0.4 * r + 0.3 * g + 0.3 * b
    elif m == "average":
        gray = (r + g + b) / 3.0
    elif m == "red":
        gray = r
    elif m == "green":
        gray = g
    elif m == "blue":
        gray = b
    else:
        raise ValueError(f"Unknown rgb2gray method: {method}")

    return _clip_uint8(gray)


def _otsu_threshold(gray: np.ndarray) -> int:
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = gray.size
    if total == 0:
        return 128
    sum_total = np.sum(np.arange(256, dtype=np.float64) * hist)
    weight_bg = 0.0
    sum_bg = 0.0
    max_var = -1.0
    best_t = 128

    for t in range(256):
        weight_bg += hist[t]
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break
        sum_bg += t * hist[t]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        between_var = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if between_var > max_var:
            max_var = between_var
            best_t = t
    return best_t


def gray2binary(
    img: np.ndarray,
    threshold: int = 128,
    method: str = "manual",
    window_size: int = 15,
    c_offset: float = 5.0,
) -> np.ndarray:
    """Convert a grayscale image to binary (0 or 255 uint8).

    Methods: "manual", "otsu", "adaptive".
    """
    gray = rgb2gray(img) if np.asarray(img).ndim == 3 else _ensure_uint8(img)
    m = method.lower()
    if m == "manual":
        return np.where(gray >= threshold, 255, 0).astype(np.uint8)
    if m == "otsu":
        t = _otsu_threshold(gray)
        return np.where(gray >= t, 255, 0).astype(np.uint8)
    if m == "adaptive":
        k = _odd_ksize(window_size)
        pad = k // 2
        padded = np.pad(gray.astype(np.float64), pad, mode="edge")
        windows = sliding_window_view(padded, (k, k))
        local_mean = np.mean(windows, axis=(-2, -1))
        return np.where(gray.astype(np.float64) > (local_mean - c_offset), 255, 0).astype(np.uint8)
    raise ValueError(f"Unknown gray2binary method: {method}")


def rgb2binary(
    img: np.ndarray,
    threshold: int = 128,
    gray_method: str = "luminance",
    thresh_method: str = "manual",
) -> np.ndarray:
    """Convert an RGB image to binary via grayscale conversion + thresholding."""
    gray = rgb2gray(img, method=gray_method)
    return gray2binary(gray, threshold=threshold, method=thresh_method)


# =============================================================================
# 2. Point Processing (Gray, RGB, and Binary for Negative)
# =============================================================================

def brightness(img: np.ndarray, offset: float = 50.0) -> np.ndarray:
    """Adjust brightness: s = clip(r + offset, 0, 255). Works for Gray and RGB."""
    arr = _ensure_uint8(img).astype(np.float64)
    return _clip_uint8(arr + float(offset))


def negative(img: np.ndarray) -> np.ndarray:
    """Image negative for Binary (0/1 or 0/255), Grayscale, and RGB."""
    arr = np.asarray(img)
    if arr.max() <= 1 and arr.min() >= 0:
        return (1 - arr).astype(np.uint8)
    return (255 - _ensure_uint8(arr)).astype(np.uint8)


def log_transform(img: np.ndarray, c: float = 1.0) -> np.ndarray:
    """Logarithmic transformation: s = c * log2(1 + r_norm) * 255. Works for Gray and RGB."""
    r = _ensure_uint8(img).astype(np.float64) / 255.0
    s = float(c) * np.log2(1.0 + r)
    return _clip_uint8(s * 255.0)


def inverse_log_root(img: np.ndarray, c: float = 1.0) -> np.ndarray:
    """Inverse Log transformation (Lab 3): s = c * (2^r_norm - 1) * 255. Works for Gray and RGB."""
    r = _ensure_uint8(img).astype(np.float64) / 255.0
    s = float(c) * (np.power(2.0, r) - 1.0)
    return _clip_uint8(s * 255.0)


def gamma_correction(img: np.ndarray, gamma: float = 0.5, c: float = 1.0) -> np.ndarray:
    """Power-law (Gamma) transformation: s = c * (r_norm ^ gamma) * 255. Works for Gray and RGB."""
    g = max(float(gamma), 1e-4)
    r = _ensure_uint8(img).astype(np.float64) / 255.0
    s = float(c) * np.power(r, g)
    return _clip_uint8(s * 255.0)


def power_transform(img: np.ndarray, power: float = 2.0, c: float = 1.0) -> np.ndarray:
    """nth-Power transformation: s = c * (r_norm ^ power) * 255. Works for RGB and Gray."""
    return gamma_correction(img, gamma=float(power), c=c)


def root_transform(img: np.ndarray, root: float = 2.0, c: float = 1.0) -> np.ndarray:
    """nth-Root transformation: s = c * (r_norm ^ (1/root)) * 255. Works for RGB and Gray."""
    n = max(float(root), 1e-4)
    return gamma_correction(img, gamma=1.0 / n, c=c)


# =============================================================================
# 3. Histogram (Gray, RGB)
# =============================================================================

def compute_histogram(img: np.ndarray) -> dict[str, np.ndarray]:
    """Compute intensity histogram(s) for Grayscale or RGB images."""
    arr = _ensure_uint8(img)
    if arr.ndim == 2:
        return {"Gray": np.bincount(arr.ravel(), minlength=256)}
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return {
            "R": np.bincount(arr[:, :, 0].ravel(), minlength=256),
            "G": np.bincount(arr[:, :, 1].ravel(), minlength=256),
            "B": np.bincount(arr[:, :, 2].ravel(), minlength=256),
        }
    raise ValueError(f"Unsupported image shape for histogram: {arr.shape}")


def contrast_stretching(
    img: np.ndarray,
    new_min: float = 0.0,
    new_max: float = 255.0,
) -> np.ndarray:
    """Linear contrast stretching per channel (Gray and RGB)."""
    def _stretch_2d(ch: np.ndarray) -> np.ndarray:
        ch_f = ch.astype(np.float64)
        old_min = float(ch_f.min())
        old_max = float(ch_f.max())
        if old_max - old_min < 1e-8:
            return _clip_uint8(ch_f)
        out = ((ch_f - old_min) / (old_max - old_min)) * (new_max - new_min) + new_min
        return _clip_uint8(out)

    return apply_channelwise(_ensure_uint8(img), _stretch_2d)


def histogram_equalization(img: np.ndarray) -> np.ndarray:
    """Global Histogram Equalization using CDF mapping per channel (Gray and RGB)."""
    def _eq_2d(ch: np.ndarray) -> np.ndarray:
        hist = np.bincount(ch.ravel(), minlength=256).astype(np.float64)
        pdf = hist / float(ch.size)
        cdf = np.cumsum(pdf)
        lut = np.clip(np.rint(255.0 * cdf), 0, 255).astype(np.uint8)
        return lut[ch]

    return apply_channelwise(_ensure_uint8(img), _eq_2d)


# =============================================================================
# 4. Linear Filtering (Gray, RGB)
# =============================================================================

def pad_image(
    img: np.ndarray,
    pad_h: int = 1,
    pad_w: int = 1,
    mode: str = "zero",
) -> np.ndarray:
    """Pad a Grayscale or RGB image with zero, replicate, reflect, or wrap borders."""
    arr = _ensure_uint8(img)
    ph = max(0, int(pad_h))
    pw = max(0, int(pad_w))
    pad_width = ((ph, ph), (pw, pw)) if arr.ndim == 2 else ((ph, ph), (pw, pw), (0, 0))

    m = mode.lower()
    if m == "zero":
        return np.pad(arr, pad_width, mode="constant", constant_values=0)
    if m == "replicate":
        return np.pad(arr, pad_width, mode="edge")
    if m == "reflect":
        return np.pad(arr, pad_width, mode="reflect")
    if m == "wrap":
        return np.pad(arr, pad_width, mode="wrap")
    raise ValueError(f"Unknown padding mode: {mode}")


def correlation(
    img: np.ndarray,
    mask: np.ndarray,
    pad_mode: str = "replicate",
    post_process: str = "clip",
) -> np.ndarray:
    """2D Spatial Correlation (sliding-window sum of products) for Gray and RGB."""
    kernel = np.asarray(mask, dtype=np.float64)
    if kernel.ndim != 2:
        raise ValueError(f"Mask must be 2D, got shape {kernel.shape}")
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2

    def _corr_2d(ch: np.ndarray) -> np.ndarray:
        padded = pad_image(ch, ph, pw, mode=pad_mode).astype(np.float64)
        # Ensure exact output shape even for even-sized masks
        H, W = ch.shape
        padded = padded[: H + kh - 1, : W + kw - 1]
        windows = sliding_window_view(padded, (kh, kw))
        out = np.einsum("ijkl,kl->ij", windows, kernel, optimize=True)
        if post_process == "abs_clip":
            out = np.abs(out)
        return _clip_uint8(out)

    return apply_channelwise(_ensure_uint8(img), _corr_2d)


def mean_filter(img: np.ndarray, ksize: int = 3, pad_mode: str = "replicate") -> np.ndarray:
    """Box / Arithmetic Mean linear filter (Gray and RGB)."""
    k = _odd_ksize(ksize)
    mask = np.ones((k, k), dtype=np.float64) / float(k * k)
    return correlation(img, mask, pad_mode=pad_mode, post_process="clip")


def weight_filter(
    img: np.ndarray,
    ksize: int = 3,
    sigma: float = 1.0,
    use_lab_mask: bool = True,
    pad_mode: str = "replicate",
) -> np.ndarray:
    """Weighted average / Gaussian smoothing spatial filter (Gray and RGB)."""
    k = _odd_ksize(ksize)
    if k == 3 and use_lab_mask:
        mask = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float64) / 16.0
    else:
        sig = max(float(sigma), 1e-4)
        ax = np.arange(-(k // 2), k // 2 + 1, dtype=np.float64)
        xx, yy = np.meshgrid(ax, ax)
        mask = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sig ** 2))
        mask /= mask.sum()
    return correlation(img, mask, pad_mode=pad_mode, post_process="clip")


def point_detection(img: np.ndarray, connectivity: int = 8, pad_mode: str = "replicate") -> np.ndarray:
    """Laplacian Point/Edge Detection filter (Lab 5 Slide 11)."""
    if int(connectivity) == 4:
        mask = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float64)
    else:
        mask = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=np.float64)
    return correlation(img, mask, pad_mode=pad_mode, post_process="abs_clip")


def point_sharpening(img: np.ndarray, connectivity: int = 8, pad_mode: str = "replicate") -> np.ndarray:
    """Laplacian Point Sharpening filter (Lab 4 Slide 16 & Lab 5 Slide 15-16)."""
    if int(connectivity) == 4:
        mask = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float64)
    else:
        mask = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]], dtype=np.float64)
    return correlation(img, mask, pad_mode=pad_mode, post_process="clip")


_SOBEL_MASKS = {
    "H": np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64),
    "V": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64),
    "DL": np.array([[0, -1, -2], [1, 0, -1], [2, 1, 0]], dtype=np.float64),
    "DR": np.array([[2, 1, 0], [1, 0, -1], [0, -1, -2]], dtype=np.float64),
}

_ROBERT_MASKS = {
    "H": np.array([[0, 1, 0], [0, 0, 0], [0, -1, 0]], dtype=np.float64),
    "V": np.array([[0, 0, 0], [1, 0, -1], [0, 0, 0]], dtype=np.float64),
    "DL": np.array([[1, 0, 0], [0, 0, 0], [0, 0, -1]], dtype=np.float64),
    "DR": np.array([[0, 0, 1], [0, 0, 0], [-1, 0, 0]], dtype=np.float64),
}

_LINE_SHARP_MASKS = {
    "H": np.array([[0, 1, 0], [0, 1, 0], [0, -1, 0]], dtype=np.float64),
    "V": np.array([[0, 0, 0], [1, 1, -1], [0, 0, 0]], dtype=np.float64),
    "DL": np.array([[1, 0, 0], [0, 1, 0], [0, 0, -1]], dtype=np.float64),
    "DR": np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=np.float64),
}


def line_detection(
    img: np.ndarray,
    direction: str = "H",
    mask_type: str = "sobel",
    pad_mode: str = "replicate",
) -> np.ndarray:
    """Line Detection (H, V, DL, DR, or ALL) using Sobel or Robert masks (Lab 5 Slide 12)."""
    mt = mask_type.lower()
    d = direction.upper()
    masks = _SOBEL_MASKS if mt == "sobel" else _ROBERT_MASKS if mt == "robert" else None
    if masks is None:
        raise ValueError(f"Unknown mask_type: {mask_type}. Use 'sobel' or 'robert'.")

    if d == "ALL":
        gx = correlation(img, masks["V"], pad_mode=pad_mode, post_process="abs_clip").astype(np.float64)
        gy = correlation(img, masks["H"], pad_mode=pad_mode, post_process="abs_clip").astype(np.float64)
        return _clip_uint8(np.sqrt(gx ** 2 + gy ** 2))

    if d not in masks:
        raise ValueError(f"Unknown direction: {direction}. Use H, V, DL, DR, or ALL.")
    return correlation(img, masks[d], pad_mode=pad_mode, post_process="abs_clip")


def line_sharpening(
    img: np.ndarray,
    direction: str = "H",
    pad_mode: str = "replicate",
) -> np.ndarray:
    """Directional Line Sharpening (H, V, DL, DR) using Lab 4/5 masks."""
    d = direction.upper()
    if d not in _LINE_SHARP_MASKS:
        raise ValueError(f"Unknown direction: {direction}. Use H, V, DL, or DR.")
    return correlation(img, _LINE_SHARP_MASKS[d], pad_mode=pad_mode, post_process="clip")


# =============================================================================
# 5. Non-linear Filtering (Gray, RGB)
# =============================================================================

def _rank_filter(img: np.ndarray, ksize: int, mode: str) -> np.ndarray:
    k = _odd_ksize(ksize)
    pad = k // 2

    def _fn_2d(ch: np.ndarray) -> np.ndarray:
        padded = np.pad(ch, pad, mode="edge")
        windows = sliding_window_view(padded, (k, k))
        if mode == "min":
            out = np.min(windows, axis=(-2, -1))
        elif mode == "max":
            out = np.max(windows, axis=(-2, -1))
        elif mode == "median":
            out = np.median(windows, axis=(-2, -1))
        elif mode == "midpoint":
            mn = np.min(windows, axis=(-2, -1)).astype(np.float64)
            mx = np.max(windows, axis=(-2, -1)).astype(np.float64)
            out = 0.5 * (mn + mx)
        else:
            raise ValueError(f"Unknown rank filter mode: {mode}")
        return _clip_uint8(out)

    return apply_channelwise(_ensure_uint8(img), _fn_2d)


def min_filter(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Min rank filter (Gray and RGB)."""
    return _rank_filter(img, ksize, "min")


def max_filter(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Max rank filter (Gray and RGB)."""
    return _rank_filter(img, ksize, "max")


def median_filter(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Median rank filter (Gray and RGB)."""
    return _rank_filter(img, ksize, "median")


def midpoint_filter(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Midpoint filter: (min + max) / 2 (Gray and RGB)."""
    return _rank_filter(img, ksize, "midpoint")


# =============================================================================
# 6. Frequency Domain & 7. Filtering in Frequency Domain (Gray, RGB)
# =============================================================================

def fourier_transform(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute shifted 2D FFT and normalized log-magnitude spectrum (uint8) for Gray or RGB."""
    arr = _ensure_uint8(img).astype(np.float64)
    if arr.ndim == 2:
        f_shift = np.fft.fftshift(np.fft.fft2(arr))
        mag = 20.0 * np.log1p(np.abs(f_shift))
        mx = mag.max()
        vis = _clip_uint8(255.0 * mag / mx) if mx > 0 else np.zeros_like(arr, dtype=np.uint8)
        return f_shift, vis
    if arr.ndim == 3:
        f_channels = []
        vis_channels = []
        for c in range(arr.shape[2]):
            fc = np.fft.fftshift(np.fft.fft2(arr[:, :, c]))
            mag = 20.0 * np.log1p(np.abs(fc))
            mx = mag.max()
            vc = _clip_uint8(255.0 * mag / mx) if mx > 0 else np.zeros(arr.shape[:2], dtype=np.uint8)
            f_channels.append(fc)
            vis_channels.append(vc)
        return np.stack(f_channels, axis=2), np.stack(vis_channels, axis=2)
    raise ValueError(f"Unsupported image shape for FFT: {arr.shape}")


def inverse_fourier_transform(f_shift: np.ndarray) -> np.ndarray:
    """Reconstruct spatial-domain uint8 image from shifted 2D FFT (Gray or RGB)."""
    arr = np.asarray(f_shift)
    if arr.ndim == 2:
        rec = np.real(np.fft.ifft2(np.fft.ifftshift(arr)))
        return _clip_uint8(rec)
    if arr.ndim == 3:
        channels = [
            _clip_uint8(np.real(np.fft.ifft2(np.fft.ifftshift(arr[:, :, c]))))
            for c in range(arr.shape[2])
        ]
        return np.stack(channels, axis=2)
    raise ValueError(f"Unsupported FFT shape: {arr.shape}")


def _freq_distance_grid(h: int, w: int) -> np.ndarray:
    u = np.arange(h, dtype=np.float64) - (h / 2.0)
    v = np.arange(w, dtype=np.float64) - (w / 2.0)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    return np.sqrt(uu ** 2 + vv ** 2)


def _apply_frequency_filter(img: np.ndarray, H: np.ndarray) -> np.ndarray:
    def _fd_2d(ch: np.ndarray) -> np.ndarray:
        f_shift = np.fft.fftshift(np.fft.fft2(ch.astype(np.float64)))
        filtered = f_shift * H
        rec = np.real(np.fft.ifft2(np.fft.ifftshift(filtered)))
        return _clip_uint8(rec)

    return apply_channelwise(_ensure_uint8(img), _fd_2d)


def ideal_low_pass_filter(img: np.ndarray, d0: float = 30.0) -> np.ndarray:
    """Ideal Low-Pass Filter in Frequency Domain (Gray and RGB)."""
    h, w = img.shape[:2]
    D = _freq_distance_grid(h, w)
    H = (D <= float(d0)).astype(np.float64)
    return _apply_frequency_filter(img, H)


def ideal_high_pass_filter(img: np.ndarray, d0: float = 30.0) -> np.ndarray:
    """Ideal High-Pass Filter in Frequency Domain (Gray and RGB)."""
    h, w = img.shape[:2]
    D = _freq_distance_grid(h, w)
    H = (D > float(d0)).astype(np.float64)
    return _apply_frequency_filter(img, H)


def butterworth_low_pass_filter(img: np.ndarray, d0: float = 30.0, n: int = 2) -> np.ndarray:
    """Butterworth Low-Pass Filter in Frequency Domain (Gray and RGB)."""
    h, w = img.shape[:2]
    D = _freq_distance_grid(h, w)
    cutoff = max(float(d0), 1e-6)
    H = 1.0 / (1.0 + np.power(D / cutoff, 2.0 * float(n)))
    return _apply_frequency_filter(img, H)


def butterworth_high_pass_filter(img: np.ndarray, d0: float = 30.0, n: int = 2) -> np.ndarray:
    """Butterworth High-Pass Filter in Frequency Domain (Gray and RGB)."""
    h, w = img.shape[:2]
    D = _freq_distance_grid(h, w)
    cutoff = max(float(d0), 1e-6)
    H_lp = 1.0 / (1.0 + np.power(D / cutoff, 2.0 * float(n)))
    H = 1.0 - H_lp
    return _apply_frequency_filter(img, H)


def gaussian_low_pass_filter(img: np.ndarray, d0: float = 30.0) -> np.ndarray:
    """Gaussian Low-Pass Filter in Frequency Domain (Gray and RGB)."""
    h, w = img.shape[:2]
    D = _freq_distance_grid(h, w)
    cutoff = max(float(d0), 1e-6)
    H = np.exp(-(D ** 2) / (2.0 * cutoff ** 2))
    return _apply_frequency_filter(img, H)


def gaussian_high_pass_filter(img: np.ndarray, d0: float = 30.0) -> np.ndarray:
    """Gaussian High-Pass Filter in Frequency Domain (Gray and RGB)."""
    h, w = img.shape[:2]
    D = _freq_distance_grid(h, w)
    cutoff = max(float(d0), 1e-6)
    H = 1.0 - np.exp(-(D ** 2) / (2.0 * cutoff ** 2))
    return _apply_frequency_filter(img, H)


# =============================================================================
# 9. Noise Removal Filters (Gray, RGB)
# (Defined before Section 8 so noise remove modes can call them directly)
# =============================================================================

def geometric_mean_filter(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Geometric Mean Filter (Lab 8 Slide 19) using log-mean-exp for numerical stability."""
    k = _odd_ksize(ksize)
    pad = k // 2

    def _geo_2d(ch: np.ndarray) -> np.ndarray:
        padded = np.pad(ch.astype(np.float64), pad, mode="edge")
        windows = sliding_window_view(padded, (k, k))
        out = np.exp(np.mean(np.log(np.maximum(windows, 1.0)), axis=(-2, -1)))
        return _clip_uint8(out)

    return apply_channelwise(_ensure_uint8(img), _geo_2d)


def harmonic_mean_filter(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Harmonic Mean Filter (Lab 8 Slide 20): mn / sum(1 / (g + eps))."""
    k = _odd_ksize(ksize)
    pad = k // 2
    mn = float(k * k)

    def _harm_2d(ch: np.ndarray) -> np.ndarray:
        padded = np.pad(ch.astype(np.float64), pad, mode="edge")
        windows = sliding_window_view(padded, (k, k))
        denom = np.sum(1.0 / (windows + 1e-6), axis=(-2, -1))
        out = mn / np.maximum(denom, 1e-6)
        return _clip_uint8(out)

    return apply_channelwise(_ensure_uint8(img), _harm_2d)


def contraharmonic_mean_filter(img: np.ndarray, ksize: int = 3, Q: float = 1.5) -> np.ndarray:
    """Contraharmonic Mean Filter (Lab 8 Slide 21): sum(g^(Q+1)) / sum(g^Q).

    Q > 0 eliminates pepper noise; Q < 0 eliminates salt noise; Q = 0 is arithmetic mean.
    """
    k = _odd_ksize(ksize)
    pad = k // 2
    q = float(Q)

    def _contra_2d(ch: np.ndarray) -> np.ndarray:
        padded = np.pad(ch.astype(np.float64), pad, mode="edge")
        windows = sliding_window_view(padded, (k, k))
        safe_w = np.maximum(windows, 1e-3) if q < 0 else windows
        num = np.sum(np.power(safe_w, q + 1.0), axis=(-2, -1))
        den = np.sum(np.power(safe_w, q), axis=(-2, -1))
        out = num / np.where(np.abs(den) < 1e-8, 1e-8, den)
        return _clip_uint8(out)

    return apply_channelwise(_ensure_uint8(img), _contra_2d)


def adaptive_local_noise_filter(
    img: np.ndarray,
    ksize: int = 5,
    noise_var: float | None = None,
) -> np.ndarray:
    """Spatial Adaptive Local Noise Reduction (Adaptive Wiener) Filter (Gray and RGB)."""
    k = _odd_ksize(ksize)
    pad = k // 2

    def _adp_2d(ch: np.ndarray) -> np.ndarray:
        ch_f = ch.astype(np.float64)
        padded = np.pad(ch_f, pad, mode="reflect")
        windows = sliding_window_view(padded, (k, k))
        local_mean = np.mean(windows, axis=(-2, -1))
        local_var = np.var(windows, axis=(-2, -1))
        est_noise = float(np.mean(local_var)) if noise_var is None else float(noise_var)

        gain = np.zeros_like(local_var)
        mask = local_var > est_noise
        gain[mask] = (local_var[mask] - est_noise) / local_var[mask]
        restored = local_mean + gain * (ch_f - local_mean)
        return _clip_uint8(restored)

    return apply_channelwise(_ensure_uint8(img), _adp_2d)


def adaptive_median_filter(img: np.ndarray, max_ksize: int = 7) -> np.ndarray:
    """Vectorized Adaptive Median Filter (Lab 8 Slides 40-41 Stage A & Stage B) for Gray and RGB."""
    s_max = _odd_ksize(max(3, int(max_ksize)))

    def _adp_med_2d(ch: np.ndarray) -> np.ndarray:
        z_xy = ch.astype(np.float64)
        out = np.zeros_like(z_xy)
        undecided = np.ones(ch.shape, dtype=bool)
        z_med_last = z_xy.copy()

        for k in range(3, s_max + 1, 2):
            if not np.any(undecided):
                break
            pad = k // 2
            padded = np.pad(z_xy, pad, mode="edge")
            windows = sliding_window_view(padded, (k, k))
            z_min = np.min(windows, axis=(-2, -1))
            z_max = np.max(windows, axis=(-2, -1))
            z_med = np.median(windows, axis=(-2, -1))
            z_med_last = z_med

            # Stage A: check if z_med is not an impulse
            stage_a_ok = undecided & (z_med > z_min) & (z_med < z_max)
            # Stage B: check if z_xy is not an impulse
            stage_b_keep = stage_a_ok & (z_xy > z_min) & (z_xy < z_max)
            stage_b_med = stage_a_ok & (~stage_b_keep)

            out[stage_b_keep] = z_xy[stage_b_keep]
            out[stage_b_med] = z_med[stage_b_med]
            undecided[stage_a_ok] = False

        if np.any(undecided):
            out[undecided] = z_med_last[undecided]
        return _clip_uint8(out)

    return apply_channelwise(_ensure_uint8(img), _adp_med_2d)


def adaptive_filter(
    img: np.ndarray,
    method: str = "local_wiener",
    ksize: int = 5,
    max_ksize: int = 7,
    noise_var: float | None = None,
) -> np.ndarray:
    """Unified Adaptive Filter supporting both 'local_wiener' and 'adaptive_median' (Gray & RGB)."""
    m = method.lower()
    if m == "local_wiener":
        return adaptive_local_noise_filter(img, ksize=ksize, noise_var=noise_var)
    if m == "adaptive_median":
        return adaptive_median_filter(img, max_ksize=max_ksize)
    raise ValueError(f"Unknown adaptive filter method: {method}")


# =============================================================================
# 8. Noise Models (Gray | RGB — BOTH add & remove)
# =============================================================================

def salt_and_pepper_noise(
    img: np.ndarray,
    ps: float = 0.05,
    pp: float = 0.05,
    mode: str = "add",
    ksize: int = 5,
    seed: int | None = None,
) -> np.ndarray:
    """Salt & Pepper noise: add (with Ps, Pp) or remove (Adaptive Median)."""
    if mode.lower() == "remove":
        return adaptive_median_filter(img, max_ksize=max(5, _odd_ksize(ksize)))

    rng = np.random.default_rng(seed)
    out = _ensure_uint8(img).copy()
    ps_c = float(np.clip(ps, 0.0, 1.0))
    pp_c = float(np.clip(pp, 0.0, 1.0 - ps_c))
    u = rng.random(out.shape[:2])
    salt_mask = u < ps_c
    pepper_mask = (u >= ps_c) & (u < ps_c + pp_c)
    out[salt_mask] = 255
    out[pepper_mask] = 0
    return out


def uniform_noise(
    img: np.ndarray,
    a: float = -30.0,
    b: float = 30.0,
    perc: float = 0.5,
    mode: str = "add",
    ksize: int = 3,
    seed: int | None = None,
) -> np.ndarray:
    """Uniform noise: add U(a, b) to `perc` fraction of pixels, or remove (Midpoint Filter)."""
    if mode.lower() == "remove":
        return midpoint_filter(img, ksize=ksize)

    rng = np.random.default_rng(seed)
    arr = _ensure_uint8(img).astype(np.float64)
    lo, hi = (float(a), float(b)) if a <= b else (float(b), float(a))
    p = float(perc) / 100.0 if perc > 1.0 else float(np.clip(perc, 0.0, 1.0))
    noise = rng.uniform(lo, hi, size=arr.shape)
    mask = rng.random(arr.shape[:2]) < p
    if arr.ndim == 3:
        mask = mask[:, :, np.newaxis]
    out = np.where(mask, arr + noise, arr)
    return _clip_uint8(out)


def gaussian_noise(
    img: np.ndarray,
    sig: float = 20.0,
    m: float = 0.0,
    mode: str = "add",
    ksize: int = 5,
    seed: int | None = None,
) -> np.ndarray:
    """Gaussian noise: add N(m, sig^2) or remove (Adaptive Local Wiener Filter)."""
    if mode.lower() == "remove":
        return adaptive_local_noise_filter(img, ksize=ksize)

    rng = np.random.default_rng(seed)
    arr = _ensure_uint8(img).astype(np.float64)
    noise = rng.normal(loc=float(m), scale=max(float(sig), 0.0), size=arr.shape)
    return _clip_uint8(arr + noise)


def rayleigh_noise(
    img: np.ndarray,
    a: float = 0.0,
    b: float = 400.0,
    mode: str = "add",
    ksize: int = 3,
    seed: int | None = None,
) -> np.ndarray:
    """Rayleigh noise (Lab 8 Slide 8): z = a + sqrt(-b * ln(1 - U)), or remove (Adaptive Wiener)."""
    if mode.lower() == "remove":
        return adaptive_local_noise_filter(img, ksize=max(3, ksize))

    rng = np.random.default_rng(seed)
    arr = _ensure_uint8(img).astype(np.float64)
    u = rng.uniform(1e-7, 1.0 - 1e-7, size=arr.shape)
    noise = float(a) + np.sqrt(-max(float(b), 1e-6) * np.log(1.0 - u))
    return _clip_uint8(arr + noise)


def exponential_noise(
    img: np.ndarray,
    a: float = 0.05,
    b: float = 1.0,
    mode: str = "add",
    ksize: int = 3,
    seed: int | None = None,
) -> np.ndarray:
    """Exponential noise (Lab 8 Slide 10): z = -(b/a) * ln(1 - U), or remove (Harmonic Mean)."""
    if mode.lower() == "remove":
        return harmonic_mean_filter(img, ksize=ksize)

    rng = np.random.default_rng(seed)
    arr = _ensure_uint8(img).astype(np.float64)
    u = rng.uniform(1e-7, 1.0 - 1e-7, size=arr.shape)
    rate = max(float(a), 1e-4)
    noise = -(float(b) / rate) * np.log(1.0 - u)
    return _clip_uint8(arr + noise)


def gamma_noise(
    img: np.ndarray,
    a: float = 0.1,
    b: float = 3.0,
    mode: str = "add",
    ksize: int = 3,
    seed: int | None = None,
) -> np.ndarray:
    """Erlang/Gamma noise (Lab 8 Slide 9): shape=b, scale=1/a, or remove (Geometric Mean)."""
    if mode.lower() == "remove":
        return geometric_mean_filter(img, ksize=ksize)

    rng = np.random.default_rng(seed)
    arr = _ensure_uint8(img).astype(np.float64)
    shape = max(float(b), 0.1)
    scale = 1.0 / max(float(a), 1e-4)
    noise = rng.gamma(shape=shape, scale=scale, size=arr.shape)
    return _clip_uint8(arr + noise)
