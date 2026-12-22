"""Quantitative Image Quality Metrics (MSE, PSNR, SSIM, MAE) and Optional Tesseract OCR."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile

import cv2
import numpy as np

from src.lpblur_enhancement import to_grayscale_luminance


def _resolve_default_tesseract() -> str:
    """Locate Tesseract-OCR portably across Windows/Linux/macOS machines."""
    found = shutil.which("tesseract")
    if found and os.path.isfile(found):
        return found
    local_app = os.environ.get("LOCALAPPDATA", "")
    candidates = [
        os.path.join(local_app, "Programs", "Tesseract-OCR", "tesseract.exe"),
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return candidates[0]


TESSERACT_DEFAULT_PATH = _resolve_default_tesseract()


def _prepare_pair(ref_img: np.ndarray, est_img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ref = to_grayscale_luminance(ref_img).astype(np.float64)
    est = to_grayscale_luminance(est_img).astype(np.float64)
    if ref.shape != est.shape:
        est = cv2.resize(est, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_LINEAR)
    return ref, est


def compute_mse(ref_img: np.ndarray, est_img: np.ndarray) -> float:
    """Mean Squared Error (lower is better; 0 = identical)."""
    ref, est = _prepare_pair(ref_img, est_img)
    return float(np.mean((ref - est) ** 2))


def compute_mae(ref_img: np.ndarray, est_img: np.ndarray) -> float:
    """Mean Absolute Error (lower is better; 0 = identical)."""
    ref, est = _prepare_pair(ref_img, est_img)
    return float(np.mean(np.abs(ref - est)))


def compute_psnr(ref_img: np.ndarray, est_img: np.ndarray, max_val: float = 255.0) -> float:
    """Peak Signal-to-Noise Ratio in dB (higher is better)."""
    mse = compute_mse(ref_img, est_img)
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * np.log10((max_val ** 2) / mse))


def compute_ssim(ref_img: np.ndarray, est_img: np.ndarray, data_range: float = 255.0) -> float:
    """Structural Similarity Index (Wang et al. 2004, 11x11 Gaussian window, sigma=1.5)."""
    ref, est = _prepare_pair(ref_img, est_img)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    ksize = (11, 11)
    sigma = 1.5
    mu1 = cv2.GaussianBlur(ref, ksize, sigmaX=sigma, borderType=cv2.BORDER_REFLECT_101)
    mu2 = cv2.GaussianBlur(est, ksize, sigmaX=sigma, borderType=cv2.BORDER_REFLECT_101)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = np.maximum(
        cv2.GaussianBlur(ref * ref, ksize, sigmaX=sigma, borderType=cv2.BORDER_REFLECT_101) - mu1_sq,
        0.0,
    )
    sigma2_sq = np.maximum(
        cv2.GaussianBlur(est * est, ksize, sigmaX=sigma, borderType=cv2.BORDER_REFLECT_101) - mu2_sq,
        0.0,
    )
    sigma12 = cv2.GaussianBlur(ref * est, ksize, sigmaX=sigma, borderType=cv2.BORDER_REFLECT_101) - mu1_mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = num / np.where(np.abs(den) < 1e-12, 1e-12, den)
    return float(np.mean(ssim_map))


def compute_edge_similarity(ref_img: np.ndarray, est_img: np.ndarray) -> float:
    """Edge Preservation Index: cosine similarity of Sobel gradient magnitudes (0 to 1, higher is better)."""
    ref, est = _prepare_pair(ref_img, est_img)
    gx1 = cv2.Sobel(ref, cv2.CV_64F, 1, 0, ksize=3)
    gy1 = cv2.Sobel(ref, cv2.CV_64F, 0, 1, ksize=3)
    mag1 = np.sqrt(gx1 * gx1 + gy1 * gy1).ravel()

    gx2 = cv2.Sobel(est, cv2.CV_64F, 1, 0, ksize=3)
    gy2 = cv2.Sobel(est, cv2.CV_64F, 0, 1, ksize=3)
    mag2 = np.sqrt(gx2 * gx2 + gy2 * gy2).ravel()

    denom = float(np.linalg.norm(mag1) * np.linalg.norm(mag2))
    if denom < 1e-12:
        return 1.0
    return float(np.clip(np.dot(mag1, mag2) / denom, 0.0, 1.0))


def evaluate_all_metrics(ref_img: np.ndarray, est_img: np.ndarray) -> dict[str, float]:
    """Compute PSNR, SSIM, MSE, MAE, and Edge Similarity between reference and enhanced grayscale images."""
    return {
        "PSNR": compute_psnr(ref_img, est_img),
        "SSIM": compute_ssim(ref_img, est_img),
        "MSE": compute_mse(ref_img, est_img),
        "MAE": compute_mae(ref_img, est_img),
        "EdgeSim": compute_edge_similarity(ref_img, est_img),
    }


def is_tesseract_available(tesseract_path: str = TESSERACT_DEFAULT_PATH) -> bool:
    return os.path.isfile(tesseract_path)


def recognize_plate_ocr(gray_img: np.ndarray, tesseract_path: str = TESSERACT_DEFAULT_PATH) -> str:
    """Run optional Tesseract-OCR on a grayscale license plate image (single-line alphanumeric)."""
    if not os.path.isfile(tesseract_path):
        return "N/A"
    g = to_grayscale_luminance(gray_img)
    # Upscale 2x for better Tesseract legibility on 224x112 plates
    up = cv2.resize(g, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = tmp.name
        cv2.imwrite(tmp_path, up)
        cmd = [
            tesseract_path,
            tmp_path,
            "stdout",
            "--psm",
            "7",
            "-c",
            "tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=8)
        cleaned = re.sub(r"[^A-Z0-9]", "", (res.stdout or "").upper())
        return cleaned if cleaned else "(none)"
    except Exception:
        return "N/A"
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def char_similarity(pred: str, target: str) -> float:
    """Normalized Levenshtein character similarity in [0, 1] between two OCR strings."""
    p = "" if pred in ("N/A", "(none)") else pred
    t = "" if target in ("N/A", "(none)") else target
    if not t and not p:
        return 0.0
    if not t or not p:
        return 0.0
    m, n = len(p), len(t)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            temp = dp[j]
            cost = 0 if p[i - 1] == t[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    dist = dp[n]
    return max(0.0, 1.0 - dist / max(m, n))
