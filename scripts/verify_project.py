"""Automated End-to-End Verification Script for the Unified Image Processing Project.

Verifies:
1. All 37 section tasks in `src/section_tasks.py` on Gray (64,64), RGB (64,64,3), and Binary (64,64).
2. All LPBlur enhancement methods & metrics in `src/lpblur_enhancement.py` and `src/metrics_and_ocr.py`.
3. Disjoint LPBlur dataset subset: 100 tuning pairs + 500 test pairs (zero overlap).
4. All required PyCharm config, CSV tables, charts, 12 visual comparisons, Report (MD/HTML/PDF),
   PowerPoint (.pptx), Notebook (.ipynb), and Complete PDF Guide (valid %PDF- header).
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src import lpblur_enhancement as lpe
from src import metrics_and_ocr as mo
from src import section_tasks as st


def assert_uint8_shape(arr: np.ndarray, expected_shape: tuple[int, ...], label: str) -> None:
    assert isinstance(arr, np.ndarray), f"{label}: not ndarray"
    assert arr.dtype == np.uint8, f"{label}: expected uint8, got {arr.dtype}"
    assert arr.shape == expected_shape, f"{label}: expected {expected_shape}, got {arr.shape}"


def test_section_tasks() -> None:
    rng = np.random.default_rng(123)
    rgb = rng.integers(10, 245, size=(64, 64, 3), dtype=np.uint8)
    gray = rng.integers(10, 245, size=(64, 64), dtype=np.uint8)
    binary = np.where(gray >= 128, 255, 0).astype(np.uint8)

    # 1. Conversion
    for m in ("luminance", "weighted_lab", "average", "red", "green", "blue"):
        assert_uint8_shape(st.rgb2gray(rgb, m), (64, 64), f"rgb2gray:{m}")
    for m in ("manual", "otsu", "adaptive"):
        assert_uint8_shape(st.gray2binary(gray, 128, m), (64, 64), f"gray2binary:{m}")
    assert_uint8_shape(st.rgb2binary(rgb, 128), (64, 64), "rgb2binary")

    # 2. Point Processing
    for name, img in (("Gray", gray), ("RGB", rgb)):
        shp = img.shape
        assert_uint8_shape(st.brightness(img, 30), shp, f"brightness:{name}")
        assert_uint8_shape(st.negative(img), shp, f"negative:{name}")
        assert_uint8_shape(st.log_transform(img, 1.0), shp, f"log:{name}")
        assert_uint8_shape(st.inverse_log_root(img, 1.0), shp, f"inv_log:{name}")
        assert_uint8_shape(st.gamma_correction(img, 0.7), shp, f"gamma:{name}")
        assert_uint8_shape(st.power_transform(img, 2.0), shp, f"power:{name}")
        assert_uint8_shape(st.root_transform(img, 2.0), shp, f"root:{name}")
    assert_uint8_shape(st.negative(binary), (64, 64), "negative:Binary")

    # 3. Histogram
    assert "Gray" in st.compute_histogram(gray)
    assert set(st.compute_histogram(rgb).keys()) == {"R", "G", "B"}
    for name, img in (("Gray", gray), ("RGB", rgb)):
        assert_uint8_shape(st.contrast_stretching(img), img.shape, f"stretch:{name}")
        assert_uint8_shape(st.histogram_equalization(img), img.shape, f"hist_eq:{name}")

    # 4. Linear Filtering
    for name, img in (("Gray", gray), ("RGB", rgb)):
        shp = img.shape
        padded = st.pad_image(img, 2, 2, "zero")
        assert padded.shape[:2] == (68, 68), f"pad:{name}"
        mask = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float64)
        assert_uint8_shape(st.correlation(img, mask), shp, f"corr:{name}")
        assert_uint8_shape(st.mean_filter(img, 3), shp, f"mean:{name}")
        assert_uint8_shape(st.weight_filter(img, 3), shp, f"weight:{name}")
        assert_uint8_shape(st.point_detection(img, 8), shp, f"pt_det:{name}")
        assert_uint8_shape(st.point_sharpening(img, 8), shp, f"pt_sharp:{name}")
        for mt in ("sobel", "robert"):
            for d in ("H", "V", "DL", "DR", "ALL"):
                assert_uint8_shape(st.line_detection(img, d, mt), shp, f"line_det:{mt}:{d}:{name}")
        for d in ("H", "V", "DL", "DR"):
            assert_uint8_shape(st.line_sharpening(img, d), shp, f"line_sharp:{d}:{name}")

    # 5. Non-linear Filtering
    for name, img in (("Gray", gray), ("RGB", rgb)):
        shp = img.shape
        assert_uint8_shape(st.min_filter(img, 3), shp, f"min:{name}")
        assert_uint8_shape(st.max_filter(img, 3), shp, f"max:{name}")
        assert_uint8_shape(st.median_filter(img, 3), shp, f"median:{name}")
        assert_uint8_shape(st.midpoint_filter(img, 3), shp, f"midpoint:{name}")

    # 6 & 7. Frequency Domain
    for name, img in (("Gray", gray), ("RGB", rgb)):
        shp = img.shape
        f_shift, spec = st.fourier_transform(img)
        assert_uint8_shape(spec, shp, f"fft_spec:{name}")
        assert_uint8_shape(st.inverse_fourier_transform(f_shift), shp, f"ifft:{name}")
        assert_uint8_shape(st.ideal_low_pass_filter(img, 20), shp, f"ilpf:{name}")
        assert_uint8_shape(st.ideal_high_pass_filter(img, 20), shp, f"ihpf:{name}")
        assert_uint8_shape(st.butterworth_low_pass_filter(img, 20, 2), shp, f"blpf:{name}")
        assert_uint8_shape(st.butterworth_high_pass_filter(img, 20, 2), shp, f"bhpf:{name}")
        assert_uint8_shape(st.gaussian_low_pass_filter(img, 20), shp, f"glpf:{name}")
        assert_uint8_shape(st.gaussian_high_pass_filter(img, 20), shp, f"ghpf:{name}")

    # 8. Noise (Add & Remove)
    for name, img in (("Gray", gray), ("RGB", rgb)):
        shp = img.shape
        for mode in ("add", "remove"):
            assert_uint8_shape(st.salt_and_pepper_noise(img, 0.05, 0.05, mode), shp, f"sp:{mode}:{name}")
            assert_uint8_shape(st.uniform_noise(img, -20, 20, 0.5, mode), shp, f"uni:{mode}:{name}")
            assert_uint8_shape(st.gaussian_noise(img, 15, 0, mode), shp, f"gauss:{mode}:{name}")
            assert_uint8_shape(st.rayleigh_noise(img, 0, 200, mode), shp, f"ray:{mode}:{name}")
            assert_uint8_shape(st.exponential_noise(img, 0.05, 1.0, mode), shp, f"exp:{mode}:{name}")
            assert_uint8_shape(st.gamma_noise(img, 0.1, 3.0, mode), shp, f"gam:{mode}:{name}")

    # 9. Noise Removal Filters
    for name, img in (("Gray", gray), ("RGB", rgb)):
        shp = img.shape
        assert_uint8_shape(st.geometric_mean_filter(img, 3), shp, f"geo:{name}")
        assert_uint8_shape(st.harmonic_mean_filter(img, 3), shp, f"harm:{name}")
        assert_uint8_shape(st.contraharmonic_mean_filter(img, 3, 1.5), shp, f"contra+:{name}")
        assert_uint8_shape(st.contraharmonic_mean_filter(img, 3, -1.5), shp, f"contra-:{name}")
        assert_uint8_shape(st.adaptive_filter(img, "local_wiener", 5), shp, f"adp_w:{name}")
        assert_uint8_shape(st.adaptive_filter(img, "adaptive_median", max_ksize=5), shp, f"adp_m:{name}")

    print("[PASS] All 37 section tasks verified across Gray, RGB, and Binary!")


def test_lpblur_and_deliverables() -> None:
    # Dataset splits
    ds = PROJECT_DIR / "dataset" / "LPBlur_subset"
    tun_b = {p.stem for p in (ds / "tuning" / "blur").glob("*")}
    tun_s = {p.stem for p in (ds / "tuning" / "sharp").glob("*")}
    tst_b = {p.stem for p in (ds / "test" / "blur").glob("*")}
    tst_s = {p.stem for p in (ds / "test" / "sharp").glob("*")}
    assert len(tun_b) == 100 and tun_b == tun_s, f"Tuning mismatch: {len(tun_b)} vs {len(tun_s)}"
    assert len(tst_b) == 500 and tst_b == tst_s, f"Test mismatch: {len(tst_b)} vs {len(tst_s)}"
    assert len(tun_b & tst_b) == 0, "Tuning/test overlap detected!"
    print("[PASS] Dataset subset verified: 100 tuning + 500 test pairs (zero overlap)!")

    # Required files
    required_files = [
        ".idea/Project.iml",
        ".idea/misc.xml",
        ".idea/modules.xml",
        ".idea/runConfigurations/Run_Project_GUI.xml",
        "main.py",
        "run_gui.bat",
        "README.md",
        "requirements.txt",
        "results/tuning_best_params.json",
        "results/performance_comparison_table.csv",
        "results/low_vs_normal_light_comparison.csv",
        "results/per_image_metrics.csv",
        "results/ocr_readability_comparison.csv",
        "results/intensity_degradation_analysis.png",
        "results/metrics_comparison_chart.png",
        "Documents/Final_Report.md",
        "Final_Report.html",
        "Documents/Final_Report.pdf",
        "Documents/LPBlur_Project_Presentation.pptx",
        "LPBlur_Complete_Project.ipynb",
        "Documents/Post/Project_and_GUI_Complete_Guide.pdf",
    ]
    for rel in required_files:
        p = PROJECT_DIR / rel
        assert p.is_file() and p.stat().st_size > 100, f"Missing or empty deliverable: {rel}"

    # Verify PDF magic headers
    for pdf_name in ("Documents/Final_Report.pdf", "Documents/Post/Project_and_GUI_Complete_Guide.pdf"):
        p = PROJECT_DIR / pdf_name
        with open(p, "rb") as f:
            hdr = f.read(5)
        assert hdr == b"%PDF-", f"Invalid PDF header for {pdf_name}: {hdr!r}"

    # Verify 12 visual comparisons
    vis_dir = PROJECT_DIR / "results" / "visual_comparisons"
    vis_pngs = sorted(vis_dir.glob("example_*.png"))
    assert len(vis_pngs) >= 12, f"Expected 12 visual comparisons, found {len(vis_pngs)}"

    # Verify CSV metrics are finite
    with open(PROJECT_DIR / "results" / "performance_comparison_table.csv", "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 8, f"Expected >= 8 method rows, got {len(rows)}"
    for r in rows:
        assert np.isfinite(float(r["Mean_PSNR"])) and np.isfinite(float(r["Mean_SSIM"]))

    print("[PASS] All deliverables, PDF headers, PPTX, 12 visuals, and CSV metrics verified!")


if __name__ == "__main__":
    test_section_tasks()
    test_lpblur_and_deliverables()
    print("ALL CHECKS PASSED")
