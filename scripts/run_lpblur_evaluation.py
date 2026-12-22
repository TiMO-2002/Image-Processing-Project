"""LPBlur Dataset Parameter Tuning (100 tuning pairs ONLY) & Final Evaluation (500 test pairs ONLY).

Strictly enforces all constraints of `image student project 27.pdf`:
1. Mandatory Grayscale luminance processing (identical formula for blurred & sharp reference).
2. Disjoint tuning (100 pairs) vs test (500 pairs) — zero test images used for tuning!
3. Evaluates all 6 required techniques + Retinex (MSR) + Combined Classical Restoration.
4. Generates:
   - results/tuning_best_params.json
   - results/degradation_stats.json
   - results/intensity_degradation_analysis.png
   - results/dataset_pairs_overview.png
   - results/performance_comparison_table.csv
   - results/low_vs_normal_light_comparison.csv
   - results/per_image_metrics.csv
   - results/metrics_comparison_chart.png
   - results/ocr_readability_comparison.csv
   - results/ocr_comparison_chart.png
   - results/visual_comparisons/example_01.png .. example_12.png
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.lpblur_enhancement import (
    enhance_clahe,
    enhance_combined_pipeline,
    enhance_gamma,
    enhance_gaussian_median,
    enhance_hist_eq,
    enhance_retinex,
    enhance_unsharp,
    enhance_wiener,
    to_grayscale_luminance,
)
from src.metrics_and_ocr import (
    char_similarity,
    evaluate_all_metrics,
    is_tesseract_available,
    recognize_plate_ocr,
)

LOW_LIGHT_THRESHOLD = 85.0


def load_grayscale_pairs(split_dir: Path) -> list[tuple[str, np.ndarray, np.ndarray]]:
    blur_dir = split_dir / "blur"
    sharp_dir = split_dir / "sharp"
    blur_files = sorted(p for p in blur_dir.iterdir() if p.is_file())
    sharp_by_stem = {p.stem: p for p in sharp_dir.iterdir() if p.is_file()}

    pairs = []
    for bp in blur_files:
        sp = sharp_by_stem.get(bp.stem)
        if sp is None:
            continue
        b_bgr = cv2.imread(str(bp), cv2.IMREAD_COLOR)
        s_bgr = cv2.imread(str(sp), cv2.IMREAD_COLOR)
        if b_bgr is None or s_bgr is None:
            continue
        b_rgb = cv2.cvtColor(b_bgr, cv2.COLOR_BGR2RGB)
        s_rgb = cv2.cvtColor(s_bgr, cv2.COLOR_BGR2RGB)
        b_gray = to_grayscale_luminance(b_rgb)
        s_gray = to_grayscale_luminance(s_rgb)
        if b_gray.shape != s_gray.shape:
            b_gray = cv2.resize(b_gray, (s_gray.shape[1], s_gray.shape[0]), interpolation=cv2.INTER_LINEAR)
        pairs.append((bp.stem, b_gray, s_gray))
    return pairs


def balanced_score(metrics: dict[str, float]) -> float:
    return 0.5 * (metrics["PSNR"] / 35.0) + 0.5 * metrics["SSIM"]


def tune_parameters(tuning_pairs: list[tuple[str, np.ndarray, np.ndarray]]) -> dict:
    """Grid-search parameters EXCLUSIVELY on the 100 tuning pairs."""
    print(f"Tuning parameters on {len(tuning_pairs)} tuning pairs (ZERO test images used)...")
    best_params: dict = {}

    # 1. CLAHE
    best_score = -1e9
    for clip in (1.2, 1.5, 2.0, 2.5, 3.0):
        for grid in ((4, 4), (8, 8)):
            sc = np.mean([balanced_score(evaluate_all_metrics(s, enhance_clahe(b, clip, grid))) for _, b, s in tuning_pairs])
            if sc > best_score:
                best_score = sc
                best_params["CLAHE"] = {"clip_limit": clip, "tile_grid_size": list(grid)}

    # 2. Gamma Correction
    best_score = -1e9
    for gamma in (0.65, 0.75, 0.85, 0.95, 1.05, 1.15):
        for auto_ll in (False, True):
            sc = np.mean([balanced_score(evaluate_all_metrics(s, enhance_gamma(b, gamma, auto_ll))) for _, b, s in tuning_pairs])
            if sc > best_score:
                best_score = sc
                best_params["Gamma"] = {"gamma": gamma, "auto_low_light": auto_ll}

    # 3. Unsharp Masking
    best_score = -1e9
    for sig in (0.8, 1.2, 1.6):
        for amt in (0.5, 0.8, 1.2, 1.5):
            sc = np.mean([balanced_score(evaluate_all_metrics(s, enhance_unsharp(b, sig, amt))) for _, b, s in tuning_pairs])
            if sc > best_score:
                best_score = sc
                best_params["Unsharp"] = {"sigma": sig, "amount": amt}

    # 4. Wiener Filtering (Frequency)
    best_score = -1e9
    for psf_type in ("motion", "gaussian"):
        for length in (3, 5, 7):
            for K in (0.03, 0.08, 0.15, 0.25):
                sc = np.mean([
                    balanced_score(
                        evaluate_all_metrics(
                            s, enhance_wiener(b, mode="frequency", psf_type=psf_type, length=length, angle=0.0, sigma=1.0, K=K)
                        )
                    )
                    for _, b, s in tuning_pairs
                ])
                if sc > best_score:
                    best_score = sc
                    best_params["Wiener_Freq"] = {"psf_type": psf_type, "length": length, "angle": 0.0, "sigma": 1.0, "K": K}

    # 5. Wiener Filtering (Spatial)
    best_score = -1e9
    for win in (3, 5):
        sc = np.mean([balanced_score(evaluate_all_metrics(s, enhance_wiener(b, mode="spatial", win_size=win))) for _, b, s in tuning_pairs])
        if sc > best_score:
            best_score = sc
            best_params["Wiener_Spatial"] = {"win_size": win}

    # 6. Median & Gaussian
    best_score = -1e9
    for k in (3, 5):
        sc = np.mean([balanced_score(evaluate_all_metrics(s, enhance_gaussian_median(b, method="median", ksize=k))) for _, b, s in tuning_pairs])
        if sc > best_score:
            best_score = sc
            best_params["Median"] = {"ksize": k}

    best_score = -1e9
    for sig in (0.6, 0.9, 1.2):
        sc = np.mean([balanced_score(evaluate_all_metrics(s, enhance_gaussian_median(b, method="gaussian", ksize=3, sigma=sig))) for _, b, s in tuning_pairs])
        if sc > best_score:
            best_score = sc
            best_params["Gaussian"] = {"ksize": 3, "sigma": sig}

    # 7. Combined Pipeline
    best_score = -1e9
    for amt in (0.5, 0.8, 1.1):
        for clip in (1.2, 1.5, 2.0):
            sc = np.mean([
                balanced_score(
                    evaluate_all_metrics(
                        s,
                        enhance_combined_pipeline(
                            b,
                            wiener_length=best_params["Wiener_Freq"]["length"],
                            wiener_K=best_params["Wiener_Freq"]["K"],
                            unsharp_sigma=best_params["Unsharp"]["sigma"],
                            unsharp_amount=amt,
                            clahe_clip=clip,
                        ),
                    )
                )
                for _, b, s in tuning_pairs
            ])
            if sc > best_score:
                best_score = sc
                best_params["Combined"] = {
                    "wiener_length": best_params["Wiener_Freq"]["length"],
                    "wiener_K": best_params["Wiener_Freq"]["K"],
                    "unsharp_sigma": best_params["Unsharp"]["sigma"],
                    "unsharp_amount": amt,
                    "clahe_clip": clip,
                }

    print("Best tuned parameters:", json.dumps(best_params, indent=2))
    return best_params


def build_methods_dict(params: dict) -> dict:
    cp = params["CLAHE"]
    gp = params["Gamma"]
    up = params["Unsharp"]
    wf = params["Wiener_Freq"]
    ws = params["Wiener_Spatial"]
    mp = params["Median"]
    gsp = params["Gaussian"]
    cmb = params["Combined"]

    return {
        "Blurred (Baseline)": lambda img: img,
        "Histogram Equalization": lambda img: enhance_hist_eq(img),
        "CLAHE": lambda img: enhance_clahe(img, clip_limit=cp["clip_limit"], tile_grid_size=tuple(cp["tile_grid_size"])),
        "Gamma Correction": lambda img: enhance_gamma(img, gamma=gp["gamma"], auto_low_light=gp["auto_low_light"]),
        "Unsharp Masking": lambda img: enhance_unsharp(img, sigma=up["sigma"], amount=up["amount"]),
        "Wiener Filter (Freq)": lambda img: enhance_wiener(
            img, mode="frequency", psf_type=wf["psf_type"], length=wf["length"], angle=wf["angle"], sigma=wf["sigma"], K=wf["K"]
        ),
        "Wiener Filter (Spatial)": lambda img: enhance_wiener(img, mode="spatial", win_size=ws["win_size"]),
        "Median Filter": lambda img: enhance_gaussian_median(img, method="median", ksize=mp["ksize"]),
        "Gaussian Filter": lambda img: enhance_gaussian_median(img, method="gaussian", ksize=gsp["ksize"], sigma=gsp["sigma"]),
        "Retinex (MSR)": lambda img: enhance_retinex(img),
        "Combined Restoration": lambda img: enhance_combined_pipeline(
            img,
            wiener_length=cmb["wiener_length"],
            wiener_K=cmb["wiener_K"],
            unsharp_sigma=cmb["unsharp_sigma"],
            unsharp_amount=cmb["unsharp_amount"],
            clahe_clip=cmb["clahe_clip"],
        ),
    }


def generate_degradation_analysis(test_pairs: list[tuple[str, np.ndarray, np.ndarray]], results_dir: Path) -> dict:
    """Task 1 Deliverable: Intensity distribution & degradation analysis + dataset pairs overview."""
    blur_hists = np.zeros(256, dtype=np.float64)
    sharp_hists = np.zeros(256, dtype=np.float64)
    blur_means, sharp_means = [], []
    blur_stds, sharp_stds = [], []
    blur_lap_vars, sharp_lap_vars = [], []

    for _, b, s in test_pairs:
        blur_hists += np.bincount(b.ravel(), minlength=256)
        sharp_hists += np.bincount(s.ravel(), minlength=256)
        blur_means.append(float(np.mean(b)))
        sharp_means.append(float(np.mean(s)))
        blur_stds.append(float(np.std(b)))
        sharp_stds.append(float(np.std(s)))
        blur_lap_vars.append(float(cv2.Laplacian(b, cv2.CV_64F).var()))
        sharp_lap_vars.append(float(cv2.Laplacian(s, cv2.CV_64F).var()))

    blur_hists /= len(test_pairs)
    sharp_hists /= len(test_pairs)
    low_light_count = sum(1 for m in blur_means if m < LOW_LIGHT_THRESHOLD)

    stats = {
        "num_test_pairs": len(test_pairs),
        "low_light_count": low_light_count,
        "normal_light_count": len(test_pairs) - low_light_count,
        "blur_mean_intensity": float(np.mean(blur_means)),
        "sharp_mean_intensity": float(np.mean(sharp_means)),
        "blur_mean_contrast_std": float(np.mean(blur_stds)),
        "sharp_mean_contrast_std": float(np.mean(sharp_stds)),
        "blur_mean_laplacian_var": float(np.mean(blur_lap_vars)),
        "sharp_mean_laplacian_var": float(np.mean(sharp_lap_vars)),
        "sharpness_drop_pct": float(100.0 * (1.0 - np.mean(blur_lap_vars) / max(np.mean(sharp_lap_vars), 1e-6))),
    }

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=150)
    fig.suptitle("LPBlur Dataset (500 Test Pairs) — Grayscale Degradation & Intensity Analysis", fontsize=14, fontweight="bold")

    # 1. Average Intensity Histograms
    axes[0, 0].plot(blur_hists, label="Blurred Input", color="#d9534f", lw=1.8)
    axes[0, 0].fill_between(range(256), blur_hists, color="#d9534f", alpha=0.2)
    axes[0, 0].plot(sharp_hists, label="Sharp Reference", color="#2b6cb0", lw=1.8)
    axes[0, 0].fill_between(range(256), sharp_hists, color="#2b6cb0", alpha=0.2)
    axes[0, 0].set_title("Mean Grayscale Intensity Distribution")
    axes[0, 0].set_xlabel("Pixel Intensity (0–255)")
    axes[0, 0].set_ylabel("Average Pixel Count")
    axes[0, 0].legend()
    axes[0, 0].grid(True, linestyle="--", alpha=0.4)

    # 2. Brightness Distribution
    axes[0, 1].hist(blur_means, bins=30, alpha=0.65, label="Blurred", color="#d9534f")
    axes[0, 1].axvline(LOW_LIGHT_THRESHOLD, color="#111111", linestyle="--", lw=1.5, label=f"Low-Light Cutoff ({LOW_LIGHT_THRESHOLD:.0f})")
    axes[0, 1].set_title(f"Illumination Spread (Low-Light: {low_light_count}, Normal: {len(test_pairs)-low_light_count})")
    axes[0, 1].set_xlabel("Mean Plate Intensity")
    axes[0, 1].set_ylabel("Number of Plates")
    axes[0, 1].legend()
    axes[0, 1].grid(True, linestyle="--", alpha=0.4)

    # 3. Contrast (Std-Dev) Comparison
    axes[1, 0].scatter(sharp_stds, blur_stds, s=14, alpha=0.55, color="#3182ce")
    mx_std = max(max(sharp_stds), max(blur_stds))
    axes[1, 0].plot([0, mx_std], [0, mx_std], "k--", lw=1.2, label="No Contrast Loss (y=x)")
    axes[1, 0].set_title("Contrast Degradation (Std-Dev: Blurred vs Sharp)")
    axes[1, 0].set_xlabel("Sharp Reference Contrast (Std-Dev)")
    axes[1, 0].set_ylabel("Blurred Input Contrast (Std-Dev)")
    axes[1, 0].legend()
    axes[1, 0].grid(True, linestyle="--", alpha=0.4)

    # 4. Sharpness (Laplacian Variance)
    axes[1, 1].boxplot([blur_lap_vars, sharp_lap_vars], tick_labels=["Blurred Input", "Sharp Reference"], showfliers=False)
    axes[1, 1].set_title(f"Edge Sharpness (Laplacian Var Drop: {stats['sharpness_drop_pct']:.1f}%)")
    axes[1, 1].set_ylabel("Laplacian Variance (Higher = Sharper)")
    axes[1, 1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(results_dir / "intensity_degradation_analysis.png", dpi=150)
    plt.close(fig)

    # Dataset pairs overview (6 diverse blurred vs sharp examples)
    order = np.argsort(blur_means)
    picks = [order[i] for i in np.linspace(0, len(order) - 1, 6, dtype=int)]
    fig2, axes2 = plt.subplots(6, 2, figsize=(9, 10), dpi=140)
    fig2.suptitle("Sample LPBlur Grayscale Pairs (Blurred Input vs Sharp Ground-Truth)", fontsize=13, fontweight="bold")
    for row, idx in enumerate(picks):
        name, b, s = test_pairs[idx]
        axes2[row, 0].imshow(b, cmap="gray", vmin=0, vmax=255)
        axes2[row, 0].set_title(f"Blurred: {name[:26]} (mean={np.mean(b):.0f})", fontsize=8.5)
        axes2[row, 0].axis("off")
        axes2[row, 1].imshow(s, cmap="gray", vmin=0, vmax=255)
        axes2[row, 1].set_title(f"Sharp Reference (std={np.std(s):.1f})", fontsize=8.5)
        axes2[row, 1].axis("off")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(results_dir / "dataset_pairs_overview.png", dpi=140)
    plt.close(fig2)

    return stats


def save_visual_comparisons(
    test_pairs: list[tuple[str, np.ndarray, np.ndarray]],
    methods: dict,
    out_dir: Path,
    count: int = 12,
) -> None:
    """Deliverable #2: Generate 12 diverse visual comparison figures (>= 10 required)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    means = [float(np.mean(b)) for _, b, _ in test_pairs]
    order = np.argsort(means)
    # Pick 4 low-light, 4 mid-light, 4 normal/bright plates
    idxs = [int(order[i]) for i in np.linspace(2, len(order) - 3, count, dtype=int)]

    display_keys = [
        "Blurred (Baseline)",
        "Histogram Equalization",
        "CLAHE",
        "Gamma Correction",
        "Unsharp Masking",
        "Wiener Filter (Freq)",
        "Wiener Filter (Spatial)",
        "Median Filter",
        "Gaussian Filter",
        "Retinex (MSR)",
        "Combined Restoration",
    ]

    for k_i, idx in enumerate(idxs, start=1):
        name, b, s = test_pairs[idx]
        cond = "Low-Light" if np.mean(b) < LOW_LIGHT_THRESHOLD else "Normal-Light"
        fig, axes = plt.subplots(3, 4, figsize=(15, 7.8), dpi=140)
        fig.suptitle(f"Visual Comparison #{k_i:02d} — {name} ({cond}, Mean Intensity={np.mean(b):.1f})", fontsize=12, fontweight="bold")
        flat_ax = axes.ravel()

        # Panel 0: Sharp Reference GT
        flat_ax[0].imshow(s, cmap="gray", vmin=0, vmax=255)
        flat_ax[0].set_title("Sharp Ground Truth (Ref)", fontsize=9.5, fontweight="bold", color="#1a365d")
        flat_ax[0].axis("off")

        for panel_idx, m_name in enumerate(display_keys, start=1):
            est = methods[m_name](b)
            met = evaluate_all_metrics(s, est)
            flat_ax[panel_idx].imshow(est, cmap="gray", vmin=0, vmax=255)
            flat_ax[panel_idx].set_title(
                f"{m_name}\nPSNR={met['PSNR']:.2f}dB | SSIM={met['SSIM']:.3f} | MSE={met['MSE']:.0f}",
                fontsize=8.2,
            )
            flat_ax[panel_idx].axis("off")

        plt.tight_layout(rect=[0, 0, 1, 0.94])
        plt.savefig(out_dir / f"example_{k_i:02d}.png", dpi=140)
        plt.close(fig)


def plot_summary_charts(summary_rows: list[dict], results_dir: Path) -> None:
    names = [r["Method"] for r in summary_rows]
    psnrs = [r["Mean_PSNR"] for r in summary_rows]
    ssims = [r["Mean_SSIM"] for r in summary_rows]
    mses = [r["Mean_MSE"] for r in summary_rows]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), dpi=150)
    fig.suptitle("LPBlur Quantitative Performance Comparison (500 Grayscale Test Images)", fontsize=13, fontweight="bold")
    colors = ["#718096" if n.startswith("Blurred") else "#2b6cb0" for n in names]

    for ax, vals, title, xlabel in [
        (axes[0], psnrs, "Mean PSNR (dB) — Higher is Better", "PSNR (dB)"),
        (axes[1], ssims, "Mean SSIM — Higher is Better", "SSIM"),
        (axes[2], mses, "Mean MSE — Lower is Better", "MSE"),
    ]:
        y_pos = np.arange(len(names))
        bars = ax.barh(y_pos, vals, color=colors, alpha=0.88)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        for bar, v in zip(bars, vals):
            fmt = f"{v:.3f}" if "SSIM" in title else f"{v:.2f}"
            ax.text(v, bar.get_y() + bar.get_height() / 2.0, f" {fmt}", va="center", fontsize=7.5)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(results_dir / "metrics_comparison_chart.png", dpi=150)
    plt.close(fig)


def run_ocr_evaluation(
    test_pairs: list[tuple[str, np.ndarray, np.ndarray]],
    methods: dict,
    results_dir: Path,
    target_samples: int = 50,
) -> list[dict]:
    """Suggested Workflow Step 5: Tesseract-OCR character readability before & after enhancement."""
    if not is_tesseract_available():
        print("Tesseract-OCR not found; skipping OCR evaluation.")
        return []

    print("Running Tesseract-OCR readability benchmark on LPBlur test plates...")
    usable: list[tuple[str, np.ndarray, np.ndarray, str]] = []
    # Scan up to 200 plates to collect up to `target_samples` plates where Sharp GT has >=3 readable chars
    for name, b, s in test_pairs[:200]:
        gt_txt = recognize_plate_ocr(s)
        if gt_txt not in ("N/A", "(none)") and len(gt_txt) >= 3:
            usable.append((name, b, s, gt_txt))
            if len(usable) >= target_samples:
                break

    if not usable:
        # Fallback to first 30 plates even if OCR is challenging on small plates
        for name, b, s in test_pairs[:30]:
            gt_txt = recognize_plate_ocr(s)
            usable.append((name, b, s, gt_txt))

    print(f"OCR evaluation sample size: {len(usable)} plates")
    ocr_rows = []
    baseline_sims = []
    for _, b, _, gt_txt in usable:
        b_txt = recognize_plate_ocr(b)
        baseline_sims.append(char_similarity(b_txt, gt_txt))

    for m_name, fn in methods.items():
        sims = []
        non_empty = 0
        improved = 0
        for i, (_, b, _, gt_txt) in enumerate(usable):
            est = fn(b)
            pred_txt = recognize_plate_ocr(est)
            sim = char_similarity(pred_txt, gt_txt)
            sims.append(sim)
            if pred_txt not in ("N/A", "(none)"):
                non_empty += 1
            if sim > baseline_sims[i]:
                improved += 1
        ocr_rows.append(
            {
                "Method": m_name,
                "Plates_Evaluated": len(usable),
                "Mean_Char_Similarity_Pct": round(100.0 * float(np.mean(sims)), 2),
                "Readable_Detection_Rate_Pct": round(100.0 * non_empty / max(len(usable), 1), 2),
                "Improved_Over_Blurred_Count": improved,
            }
        )

    csv_path = results_dir / "ocr_readability_comparison.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ocr_rows[0].keys()))
        writer.writeheader()
        writer.writerows(ocr_rows)

    # Plot OCR chart
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=150)
    m_names = [r["Method"] for r in ocr_rows]
    m_vals = [r["Mean_Char_Similarity_Pct"] for r in ocr_rows]
    cols = ["#718096" if n.startswith("Blurred") else "#2f855a" for n in m_names]
    y_pos = np.arange(len(m_names))
    bars = ax.barh(y_pos, m_vals, color=cols, alpha=0.88)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(m_names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Mean Character Similarity vs Sharp GT OCR (%)")
    ax.set_title(f"OCR Character Readability Comparison (Tesseract-OCR on {len(usable)} LPBlur Test Plates)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for bar, v in zip(bars, m_vals):
        ax.text(v, bar.get_y() + bar.get_height() / 2.0, f" {v:.1f}%", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(results_dir / "ocr_comparison_chart.png", dpi=150)
    plt.close(fig)

    return ocr_rows


def main() -> None:
    dataset_root = PROJECT_DIR / "dataset" / "LPBlur_subset"
    results_dir = PROJECT_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    tuning_pairs = load_grayscale_pairs(dataset_root / "tuning")
    test_pairs = load_grayscale_pairs(dataset_root / "test")

    # Verify strict disjointness (Constraint #4)
    tuning_names = {p[0] for p in tuning_pairs}
    test_names = {p[0] for p in test_pairs}
    assert len(tuning_names & test_names) == 0, "Data leakage detected between tuning and test splits!"
    assert len(test_pairs) >= 500, f"Expected >= 500 test pairs, got {len(test_pairs)}"
    print(f"Verified disjoint splits: {len(tuning_pairs)} tuning pairs, {len(test_pairs)} test pairs.")

    # 1. Tune hyperparameters ONLY on tuning split
    best_params = tune_parameters(tuning_pairs)
    with open(results_dir / "tuning_best_params.json", "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=2)

    # 2. Degradation analysis (Task 1)
    deg_stats = generate_degradation_analysis(test_pairs, results_dir)
    with open(results_dir / "degradation_stats.json", "w", encoding="utf-8") as f:
        json.dump(deg_stats, f, indent=2)

    # 3. Evaluate all methods on all 500 test pairs
    methods = build_methods_dict(best_params)
    per_image_rows = []
    agg = {m: {"PSNR": [], "SSIM": [], "MSE": [], "MAE": [], "EdgeSim": []} for m in methods}
    agg_low = {m: {"PSNR": [], "SSIM": [], "MSE": [], "EdgeSim": []} for m in methods}
    agg_norm = {m: {"PSNR": [], "SSIM": [], "MSE": [], "EdgeSim": []} for m in methods}

    print(f"Evaluating {len(methods)} methods across {len(test_pairs)} test images...")
    for idx, (name, b, s) in enumerate(test_pairs, start=1):
        is_low = float(np.mean(b)) < LOW_LIGHT_THRESHOLD
        for m_name, fn in methods.items():
            est = fn(b)
            met = evaluate_all_metrics(s, est)
            per_image_rows.append(
                {
                    "Image": name,
                    "Condition": "Low-Light" if is_low else "Normal-Light",
                    "Method": m_name,
                    "PSNR": round(met["PSNR"], 4),
                    "SSIM": round(met["SSIM"], 4),
                    "MSE": round(met["MSE"], 4),
                    "MAE": round(met["MAE"], 4),
                    "EdgeSim": round(met["EdgeSim"], 4),
                }
            )
            for k in ("PSNR", "SSIM", "MSE", "MAE", "EdgeSim"):
                agg[m_name][k].append(met[k])
            bucket = agg_low if is_low else agg_norm
            for k in ("PSNR", "SSIM", "MSE", "EdgeSim"):
                bucket[m_name][k].append(met[k])
        if idx % 100 == 0:
            print(f"  Processed {idx}/{len(test_pairs)} test images...")

    # Save per-image metrics CSV
    with open(results_dir / "per_image_metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_image_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_image_rows)

    # Save overall summary CSV
    summary_rows = []
    for m_name in methods:
        summary_rows.append(
            {
                "Method": m_name,
                "Mean_PSNR": round(float(np.mean(agg[m_name]["PSNR"])), 3),
                "Std_PSNR": round(float(np.std(agg[m_name]["PSNR"])), 3),
                "Mean_SSIM": round(float(np.mean(agg[m_name]["SSIM"])), 4),
                "Std_SSIM": round(float(np.std(agg[m_name]["SSIM"])), 4),
                "Mean_MSE": round(float(np.mean(agg[m_name]["MSE"])), 2),
                "Mean_MAE": round(float(np.mean(agg[m_name]["MAE"])), 2),
                "Mean_EdgeSim": round(float(np.mean(agg[m_name]["EdgeSim"])), 4),
            }
        )
    with open(results_dir / "performance_comparison_table.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # Save Low-Light vs Normal-Light stratified CSV
    cond_rows = []
    for m_name in methods:
        cond_rows.append(
            {
                "Method": m_name,
                "LowLight_PSNR": round(float(np.mean(agg_low[m_name]["PSNR"])), 3) if agg_low[m_name]["PSNR"] else 0.0,
                "LowLight_SSIM": round(float(np.mean(agg_low[m_name]["SSIM"])), 4) if agg_low[m_name]["SSIM"] else 0.0,
                "LowLight_MSE": round(float(np.mean(agg_low[m_name]["MSE"])), 2) if agg_low[m_name]["MSE"] else 0.0,
                "NormalLight_PSNR": round(float(np.mean(agg_norm[m_name]["PSNR"])), 3) if agg_norm[m_name]["PSNR"] else 0.0,
                "NormalLight_SSIM": round(float(np.mean(agg_norm[m_name]["SSIM"])), 4) if agg_norm[m_name]["SSIM"] else 0.0,
                "NormalLight_MSE": round(float(np.mean(agg_norm[m_name]["MSE"])), 2) if agg_norm[m_name]["MSE"] else 0.0,
            }
        )
    with open(results_dir / "low_vs_normal_light_comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(cond_rows[0].keys()))
        writer.writeheader()
        writer.writerows(cond_rows)

    # 4. Charts & 12 Visual Comparisons
    plot_summary_charts(summary_rows, results_dir)
    save_visual_comparisons(test_pairs, methods, results_dir / "visual_comparisons", count=12)

    # 5. OCR Readability Evaluation
    run_ocr_evaluation(test_pairs, methods, results_dir, target_samples=50)

    print("\n=== EVALUATION SUMMARY (500 TEST IMAGES) ===")
    for r in summary_rows:
        print(
            f"{r['Method']:26s} | PSNR={r['Mean_PSNR']:6.2f} dB | SSIM={r['Mean_SSIM']:.4f} | "
            f"MSE={r['Mean_MSE']:7.2f} | MAE={r['Mean_MAE']:5.2f} | EdgeSim={r['Mean_EdgeSim']:.4f}"
        )
    print("ALL EVALUATION ARTIFACTS GENERATED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
