"""Grayscale License Plate Image Enhancement Methods for the LPBlur Project.

Implements all 6 techniques listed in `image student project 27.pdf` Task 2:
1. Histogram Equalization
2. CLAHE (Contrast Limited Adaptive Histogram Equalization)
3. Gamma Correction
4. Unsharp Masking
5. Wiener Filtering (Frequency-Domain Motion/Gaussian PSF + Spatial Adaptive Wiener)
6. Gaussian and Median Filtering
Plus a Combined Restoration Pipeline for comparative analysis.
"""

from __future__ import annotations

import cv2
import numpy as np

from src.section_tasks import (
    adaptive_local_noise_filter,
    gamma_correction,
    histogram_equalization,
    median_filter,
    rgb2gray,
)


def to_grayscale_luminance(img: np.ndarray) -> np.ndarray:
    """Mandatory consistent luminance grayscale conversion for both blurred & reference plates."""
    return rgb2gray(img, method="luminance")


def enhance_hist_eq(gray: np.ndarray) -> np.ndarray:
    """1. Global Histogram Equalization on grayscale license plate."""
    return histogram_equalization(to_grayscale_luminance(gray))


def enhance_clahe(
    gray: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """2. Contrast Limited Adaptive Histogram Equalization (CLAHE)."""
    g = to_grayscale_luminance(gray)
    grid = (max(2, int(tile_grid_size[0])), max(2, int(tile_grid_size[1])))
    clahe = cv2.createCLAHE(clipLimit=max(0.1, float(clip_limit)), tileGridSize=grid)
    return clahe.apply(g)


def enhance_gamma(gray: np.ndarray, gamma: float = 0.85, auto_low_light: bool = False) -> np.ndarray:
    """3. Gamma Correction (with optional adaptive gamma for low-light license plates)."""
    g = to_grayscale_luminance(gray)
    eff_gamma = float(gamma)
    if auto_low_light:
        mean_val = float(np.mean(g))
        if mean_val < 95.0:
            # Brighten dark plates gently toward mid-tone target ~115
            eff_gamma = float(np.clip(np.log(115.0 / 255.0) / np.log(max(mean_val, 15.0) / 255.0), 0.45, 0.95))
    return gamma_correction(g, gamma=eff_gamma, c=1.0)


def enhance_unsharp(
    gray: np.ndarray,
    sigma: float = 1.2,
    amount: float = 1.2,
) -> np.ndarray:
    """4. Unsharp Masking: g = clip(f + amount * (f - GaussianBlur(f, sigma)), 0, 255)."""
    g = to_grayscale_luminance(gray).astype(np.float64)
    sig = max(0.3, float(sigma))
    blurred = cv2.GaussianBlur(g, ksize=(0, 0), sigmaX=sig, sigmaY=sig, borderType=cv2.BORDER_REFLECT_101)
    sharpened = g + float(amount) * (g - blurred)
    return np.clip(np.rint(sharpened), 0, 255).astype(np.uint8)


def build_motion_psf(length: int = 7, angle_deg: float = 0.0) -> np.ndarray:
    """Build a normalized linear motion-blur Point Spread Function (PSF)."""
    L = max(3, int(length))
    size = L | 1  # force odd size
    psf = np.zeros((size, size), dtype=np.float64)
    c = size // 2
    theta = np.deg2rad(float(angle_deg))
    for t in np.linspace(-L / 2.0, L / 2.0, L * 4):
        x = int(round(c + t * np.cos(theta)))
        y = int(round(c - t * np.sin(theta)))
        if 0 <= x < size and 0 <= y < size:
            psf[y, x] = 1.0
    total = psf.sum()
    return psf / total if total > 0 else np.ones((size, size), dtype=np.float64) / (size * size)


def build_gaussian_psf(ksize: int = 5, sigma: float = 1.0) -> np.ndarray:
    """Build a normalized 2D Gaussian blur PSF."""
    k = max(3, int(ksize)) | 1
    k1d = cv2.getGaussianKernel(ksize=k, sigma=max(0.2, float(sigma)))
    psf = (k1d @ k1d.T).astype(np.float64)
    return psf / psf.sum()


def enhance_wiener(
    gray: np.ndarray,
    mode: str = "frequency",
    psf_type: str = "motion",
    length: int = 5,
    angle: float = 0.0,
    sigma: float = 1.0,
    K: float = 0.05,
    win_size: int = 5,
) -> np.ndarray:
    """5. Wiener Filtering (Frequency-domain deconvolution or Spatial adaptive Wiener)."""
    g = to_grayscale_luminance(gray)
    if mode.lower() == "spatial":
        return adaptive_local_noise_filter(g, ksize=win_size)

    if psf_type.lower() == "motion":
        psf = build_motion_psf(length=length, angle_deg=angle)
    else:
        psf = build_gaussian_psf(ksize=max(3, int(length) | 1), sigma=sigma)

    rows, cols = g.shape
    kh, kw = psf.shape
    psf_padded = np.zeros((rows, cols), dtype=np.float64)
    y0 = rows // 2 - kh // 2
    x0 = cols // 2 - kw // 2
    psf_padded[y0 : y0 + kh, x0 : x0 + kw] = psf
    psf_shifted = np.fft.ifftshift(psf_padded)

    G = np.fft.fft2(g.astype(np.float64))
    H = np.fft.fft2(psf_shifted)
    wiener_transfer = np.conj(H) / (np.abs(H) ** 2 + max(float(K), 1e-6))
    restored = np.real(np.fft.ifft2(wiener_transfer * G))
    return np.clip(np.rint(restored), 0, 255).astype(np.uint8)


def enhance_gaussian_median(
    gray: np.ndarray,
    method: str = "median",
    ksize: int = 3,
    sigma: float = 0.8,
) -> np.ndarray:
    """6. Gaussian or Median Filtering for noise suppression."""
    g = to_grayscale_luminance(gray)
    k = max(3, int(ksize)) | 1
    m = method.lower()
    if m == "median":
        return median_filter(g, ksize=k)
    if m == "gaussian":
        return cv2.GaussianBlur(g, ksize=(k, k), sigmaX=max(0.2, float(sigma)), borderType=cv2.BORDER_REFLECT_101)
    if m == "both":
        med = median_filter(g, ksize=k)
        return cv2.GaussianBlur(med, ksize=(k, k), sigmaX=max(0.2, float(sigma)), borderType=cv2.BORDER_REFLECT_101)
    raise ValueError(f"Unknown gaussian/median method: {method}")


def enhance_retinex(
    gray: np.ndarray,
    sigmas: tuple[float, ...] = (15.0, 80.0, 150.0),
) -> np.ndarray:
    """7. Multi-Scale Grayscale Retinex (MSR) from Suggested Workflow Step 3.

    Separates illumination from reflectance: R(x,y) = sum_i w_i * [log(I+1) - log(G_sigma_i * I + 1)],
    then normalizes robustly via 1st-99th percentiles to [0, 255].
    """
    g = to_grayscale_luminance(gray).astype(np.float64) + 1.0
    log_g = np.log(g)
    retinex = np.zeros_like(g, dtype=np.float64)
    w = 1.0 / float(len(sigmas))
    for sig in sigmas:
        illum = cv2.GaussianBlur(g, ksize=(0, 0), sigmaX=max(1.0, float(sig)), borderType=cv2.BORDER_REFLECT_101)
        retinex += w * (log_g - np.log(np.maximum(illum, 1.0)))

    p_lo, p_hi = np.percentile(retinex, (1.0, 99.0))
    if p_hi - p_lo < 1e-8:
        return to_grayscale_luminance(gray)
    norm = (retinex - p_lo) / (p_hi - p_lo) * 255.0
    return np.clip(np.rint(norm), 0, 255).astype(np.uint8)


def enhance_combined_pipeline(
    gray: np.ndarray,
    wiener_length: int = 5,
    wiener_K: float = 0.08,
    unsharp_sigma: float = 1.0,
    unsharp_amount: float = 0.9,
    clahe_clip: float = 1.5,
) -> np.ndarray:
    """Combined classical restoration: gentle Wiener deblur + Unsharp + mild CLAHE."""
    step1 = enhance_wiener(gray, mode="frequency", psf_type="motion", length=wiener_length, angle=0.0, K=wiener_K)
    step2 = enhance_unsharp(step1, sigma=unsharp_sigma, amount=unsharp_amount)
    step3 = enhance_clahe(step2, clip_limit=clahe_clip, tile_grid_size=(8, 8))
    return step3
