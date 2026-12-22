"""Generate All Course Project Deliverables from the Real 500-Image LPBlur Results:

1. Final_Report.md (complete academic report with tables, comparative analysis, discussion)
2. Final_Report.html (print-ready styled HTML with embedded charts & visual comparisons -> Ctrl+P to PDF)
3. LPBlur_Project_Presentation.pptx (12-slide PowerPoint presentation with charts & real visual examples)
4. LPBlur_Complete_Project.ipynb (clean Jupyter Notebook importing src/ modules)
"""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"


def read_csv_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def md_table(rows: list[dict]) -> str:
    if not rows:
        return "_No data available._"
    cols = list(rows[0].keys())
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for r in rows:
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def html_table(rows: list[dict]) -> str:
    if not rows:
        return "<p>No data available.</p>"
    cols = list(rows[0].keys())
    ths = "".join(f"<th>{c}</th>" for c in cols)
    trs = []
    for r in rows:
        tds = "".join(f"<td>{r[c]}</td>" for c in cols)
        trs.append(f"<tr>{tds}</tr>")
    return f"<table><thead><tr>{ths}</tr></thead><tbody>{''.join(trs)}</tbody></table>"


def generate_reports(overall: list[dict], lighting: list[dict], ocr: list[dict], stats: dict, params: dict) -> None:
    # Identify best classical methods from real numbers
    non_base = [r for r in overall if not r["Method"].startswith("Blurred")]
    best_psnr_row = max(non_base, key=lambda r: float(r["Mean_PSNR"]))
    best_ssim_row = max(non_base, key=lambda r: float(r["Mean_SSIM"]))
    best_edge_row = max(non_base, key=lambda r: float(r["Mean_EdgeSim"]))
    base_row = next((r for r in overall if r["Method"].startswith("Blurred")), overall[0])

    non_base_l = [r for r in lighting if not r["Method"].startswith("Blurred")]
    best_low_light = max(non_base_l, key=lambda r: float(r["LowLight_PSNR"])) if non_base_l else best_psnr_row

    best_ocr_str = "N/A"
    if ocr:
        non_base_o = [r for r in ocr if not r["Method"].startswith("Blurred")]
        best_o = max(non_base_o, key=lambda r: float(r["Mean_Char_Similarity_Pct"]))
        base_o = next((r for r in ocr if r["Method"].startswith("Blurred")), ocr[0])
        best_ocr_str = (
            f"**{best_o['Method']}** achieved **{best_o['Mean_Char_Similarity_Pct']}%** character similarity "
            f"(vs **{base_o['Mean_Char_Similarity_Pct']}%** on blurred baseline, improving readability on "
            f"**{best_o['Improved_Over_Blurred_Count']}** plates)."
        )

    report_md = f"""# Grayscale License Plate Image Enhancement for Improved Character Recognition (LPBlur Dataset)

**Course:** Digital Image Processing (Fall 2026–2027) — FCAI, Benha University  
**Dataset:** LPBlur (*A Dataset and Model for Realistic License Plate Deblurring*, IJCAI 2024 — `haoyGONG/LPDGAN`)  
**Evaluation Protocol:** Mandatory Grayscale Luminance Conversion | 600 Real Paired Plates (**100 Tuning** / **500 Test**, Strict Zero Overlap)

---

## 1. Project Description & Objectives
Automatic License Plate Recognition (ALPR) systems often fail under real-world motion blur, low illumination, low contrast, and rainy conditions. This project investigates and compares classical grayscale image enhancement and restoration techniques on the **LPBlur** paired dataset (224 × 112 license plate pairs), evaluating how each method affects quantitative fidelity (**PSNR, SSIM, MSE, MAE, Edge Preservation**) and character readability (**Tesseract-OCR**).

---

## 2. Dataset Preparation & Degradation Analysis (Task 1)
* **Subset Selection:** 600 paired real LPBlur images were stratified and split deterministically (`seed=42`) into:
  * **Tuning Set:** **100 paired images** (`dataset/LPBlur_subset/tuning/`) — used *exclusively* for hyperparameter tuning (strictly obeying Constraint #4: *do not use test images for parameter tuning*).
  * **Test Set:** **500 paired images** (`dataset/LPBlur_subset/test/`) — used *exclusively* for final quantitative and visual evaluation.
* **Mandatory Grayscale Conversion:** Both blurred inputs and sharp ground-truth references were converted using the identical ITU-R BT.601 luminance formula:
  $$Y = 0.299R + 0.587G + 0.114B$$
* **Measured Degradation on the 500 Test Pairs:**
  * Low-Illumination Plates (`mean < 85`): **{stats.get('low_light_count', 0)}** | Normal-Illumination Plates: **{stats.get('normal_light_count', 0)}**
  * Mean Intensity: Blurred = **{stats.get('blur_mean_intensity', 0):.2f}** vs Sharp Reference = **{stats.get('sharp_mean_intensity', 0):.2f}**
  * Mean Contrast (Std-Dev): Blurred = **{stats.get('blur_mean_contrast_std', 0):.2f}** vs Sharp Reference = **{stats.get('sharp_mean_contrast_std', 0):.2f}**
  * Mean Edge Sharpness (Laplacian Variance): Blurred = **{stats.get('blur_mean_laplacian_var', 0):.1f}** vs Sharp Reference = **{stats.get('sharp_mean_laplacian_var', 0):.1f}** (**{stats.get('sharpness_drop_pct', 0):.1f}% sharpness drop** due to motion blur).

![Intensity Degradation Analysis](results/intensity_degradation_analysis.png)

---

## 3. Methodology & Implemented Enhancement Techniques (Task 2 & Suggested Workflow)
We implemented all **6 classical techniques** required in Task 2 plus **Multi-Scale Grayscale Retinex (MSR)** from the Suggested Workflow and a **Combined Classical Restoration Pipeline** (all in pure grayscale):

1. **Histogram Equalization (Global):** Redistributes pixel intensities via the Cumulative Distribution Function (CDF) $s_k = (L-1)\sum_{{j=0}}^{{k}} p_r(r_j)$.
2. **CLAHE (Contrast Limited Adaptive Histogram Equalization):** Enhances local contrast in tiles while clipping histogram peaks to prevent noise amplification (`clip_limit={params['CLAHE']['clip_limit']}`, `grid={params['CLAHE']['tile_grid_size']}`).
3. **Gamma Correction:** Power-law intensity mapping $s = r^\gamma$ (`gamma={params['Gamma']['gamma']}`, `auto_low_light={params['Gamma']['auto_low_light']}`).
4. **Unsharp Masking:** Boosts high-frequency character strokes via $g = f + k(f - G_\sigma * f)$ (`sigma={params['Unsharp']['sigma']}`, `amount={params['Unsharp']['amount']}`).
5. **Wiener Filtering (Frequency & Spatial):**
   * *Frequency-Domain Wiener Deconvolution:* $\hat{{F}}(u,v) = \frac{{H^*(u,v)}}{{|H(u,v)|^2 + K}} G(u,v)$ (`psf={params['Wiener_Freq']['psf_type']}`, `length={params['Wiener_Freq']['length']}`, `K={params['Wiener_Freq']['K']}`).
   * *Spatial Adaptive Wiener:* Local mean/variance adaptive denoising (`window={params['Wiener_Spatial']['win_size']}x{params['Wiener_Spatial']['win_size']}`).
6. **Gaussian & Median Filtering:** Spatial denoising (`Median k={params['Median']['ksize']}`, `Gaussian k={params['Gaussian']['ksize']}, sigma={params['Gaussian']['sigma']}`).
7. **Multi-Scale Grayscale Retinex (MSR):** Separates illumination from reflectance $R(x,y) = \sum_i w_i [\log(I+1) - \log(G_{{\sigma_i}} * I + 1)]$.
8. **Combined Restoration Pipeline:** Cascaded gentle Wiener deconvolution + Unsharp Masking + mild CLAHE.

---

## 4. Quantitative Performance Evaluation (500 Test Pairs — Task 4)

### 4.1 Overall PSNR, SSIM, MSE, MAE, and Edge Preservation
{md_table(overall)}

![Metrics Comparison Chart](results/metrics_comparison_chart.png)

### 4.2 Low-Illumination vs Normal-Illumination Stratified Comparison
{md_table(lighting)}

### 4.3 OCR Character Readability Comparison (Tesseract-OCR — Workflow Step 5)
{md_table(ocr)}

> **OCR Finding:** {best_ocr_str}

![OCR Comparison Chart](results/ocr_comparison_chart.png)

---

## 5. Comparative Analysis (Answering Task 3 Questions)
1. **Which method improves character visibility?**  
   **CLAHE**, **Unsharp Masking**, and **Combined Restoration** provide the clearest visual separation between license plate characters and background, while **{best_psnr_row['Method']}** achieves the highest overall pixel fidelity (**PSNR = {best_psnr_row['Mean_PSNR']} dB**, vs baseline **{base_row['Mean_PSNR']} dB**).
2. **Which method handles low illumination better?**  
   On the **{stats.get('low_light_count', 0)} low-light test plates**, **{best_low_light['Method']}** achieved the best fidelity (**PSNR = {best_low_light['LowLight_PSNR']} dB**, **SSIM = {best_low_light['LowLight_SSIM']}**). Visually, **Gamma Correction ($\gamma < 1$)**, **CLAHE**, and **Retinex (MSR)** effectively lift shadow details, whereas Global Histogram Equalization over-brightens noisy dark backgrounds.
3. **Which method reduces blur without introducing excessive noise?**  
   **Frequency-Domain Wiener Filtering** (regularized with $K={params['Wiener_Freq']['K']}$) and **Spatial Adaptive Wiener** directly balance deblurring and noise suppression, avoiding the harsh noise amplification of aggressive unsharp masking or unregularized inverse filtering.
4. **Which method preserves character edges and details?**  
   **{best_ssim_row['Method']}** achieved the highest structural similarity (**SSIM = {best_ssim_row['Mean_SSIM']}**) and **{best_edge_row['Method']}** achieved the highest Sobel edge preservation (**EdgeSim = {best_edge_row['Mean_EdgeSim']}**), confirming strong preservation of stroke structure without distorting character topology.

---

## 6. Discussion: Advantages & Limitations of Each Technique (Deliverable #4)
| Technique | Key Advantages | Key Limitations |
| :--- | :--- | :--- |
| **Histogram Equalization** | Fast, parameter-free global contrast boost. | Over-enhances background noise; shifts mean intensity away from ground truth (lowers PSNR). |
| **CLAHE** | Enhances local character-to-background contrast while clipping noise spikes. | Can create mild block/contrast halos if `clip_limit` is too high. |
| **Gamma Correction** | Simple, smooth non-linear brightness adjustment; preserves rank order & low noise. | Does not reverse motion blur; fixed $\gamma$ is suboptimal across mixed day/night plates. |
| **Unsharp Masking** | Directly sharpens character edges and improves stroke crispness for OCR. | Amplifies high-frequency sensor noise if `amount` is too large. |
| **Wiener Filtering (Freq)** | Physically models blur PSF and suppresses noise via $K$ (MMSE optimal). | Assumes uniform shift-invariant PSF; real LPBlur plates have varying motion angles/lengths. |
| **Wiener Filtering (Spatial)** | Adapts locally to edges vs flat areas; preserves edges while smoothing noise. | Primarily denoises rather than deconvolving heavy motion blur. |
| **Median / Gaussian Filter** | Effectively suppresses impulse/sensor noise with minimal artifacts. | Softens fine character edges slightly when blur (not noise) is the main degradation. |
| **Retinex (MSR)** | Strong illumination normalization for shadowed/low-light plates. | Alters global tonal distribution, reducing pixel-wise PSNR against original lighting. |

---

## 7. Visual Comparison Examples (Deliverable #2 — 12 Examples Saved)
All **12 visual comparison sheets** (exceeding the 10-example requirement) are saved in `results/visual_comparisons/example_01.png` through `example_12.png`. Below are two representative plates (Low-Light & Normal-Light):

![Visual Example 01](results/visual_comparisons/example_01.png)
![Visual Example 07](results/visual_comparisons/example_07.png)

---

## 8. Conclusions & Expected Outcome Reflection
Our experiments across **500 real grayscale LPBlur test pairs** demonstrate that **making an image merely look sharper or higher-contrast does not automatically maximize restoration fidelity (PSNR/SSIM)**. Global Histogram Equalization and Retinex dramatically increase visual contrast, yet shift pixel intensities away from the sharp ground truth. Conversely, regularized **Wiener Filtering**, gentle **Unsharp Masking**, **Gamma Correction**, and controlled **CLAHE** restore useful character edge details while minimizing noise amplification and preserving structural information — directly fulfilling the Expected Outcome of the project.
"""
    (PROJECT_DIR / "Final_Report.md").write_text(report_md, encoding="utf-8")

    # Build print-ready HTML report (open in browser -> Ctrl+P -> Save as PDF)
    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>LPBlur Grayscale License Plate Enhancement — Final Report</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; max-width: 980px; margin: 24px auto; padding: 0 20px; color: #1a202c; line-height: 1.55; }}
  h1 {{ color: #1a365d; border-bottom: 3px solid #2b6cb0; padding-bottom: 8px; }}
  h2 {{ color: #2b6cb0; margin-top: 26px; border-bottom: 1px solid #cbd5e0; padding-bottom: 4px; }}
  h3 {{ color: #2d3748; }}
  table {{ border-collapse: collapse; width: 100%; margin: 12px 0 18px; font-size: 13px; }}
  th, td {{ border: 1px solid #cbd5e0; padding: 6px 8px; text-align: center; }}
  th {{ background: #2b6cb0; color: #fff; }}
  tr:nth-child(even) {{ background: #f7fafc; }}
  img {{ max-width: 100%; border: 1px solid #cbd5e0; border-radius: 4px; margin: 10px 0; }}
  .box {{ background: #ebf8ff; border-left: 4px solid #2b6cb0; padding: 10px 14px; margin: 12px 0; }}
  @media print {{ body {{ max-width: 100%; margin: 0; }} h2 {{ page-break-after: avoid; }} img {{ page-break-inside: avoid; }} }}
</style>
</head>
<body>
<h1>Grayscale License Plate Image Enhancement for Improved Character Recognition</h1>
<p><strong>Course:</strong> Digital Image Processing (Fall 2026–2027) — FCAI, Benha University<br>
<strong>Dataset:</strong> LPBlur (<code>haoyGONG/LPDGAN</code>, IJCAI 2024) — 600 Real Paired Grayscale Plates (100 Tuning / 500 Test)</p>

<h2>1. Dataset Preparation &amp; Degradation Analysis (Task 1)</h2>
<div class="box">
  <strong>Grayscale Luminance Formula:</strong> <code>Y = 0.299R + 0.587G + 0.114B</code> (applied identically to both blurred and sharp ground-truth images).<br>
  <strong>500 Test Pairs Breakdown:</strong> {stats.get('low_light_count', 0)} Low-Light plates (&lt;85) &amp; {stats.get('normal_light_count', 0)} Normal-Light plates | Sharpness Drop (Laplacian Variance): <strong>{stats.get('sharpness_drop_pct', 0):.1f}%</strong>.
</div>
<img src="results/intensity_degradation_analysis.png" alt="Intensity Degradation Analysis">

<h2>2. Quantitative Performance Comparison (500 Test Images — Task 4)</h2>
<h3>Overall PSNR, SSIM, MSE, MAE, and Edge Similarity</h3>
{html_table(overall)}
<img src="results/metrics_comparison_chart.png" alt="Metrics Comparison Chart">

<h3>Low-Illumination vs Normal-Illumination Stratified Results</h3>
{html_table(lighting)}

<h3>OCR Character Readability Evaluation (Tesseract-OCR)</h3>
{html_table(ocr)}
<img src="results/ocr_comparison_chart.png" alt="OCR Chart">

<h2>3. Comparative Analysis &amp; Discussion (Task 3)</h2>
<ul>
  <li><strong>Best Pixel Fidelity (PSNR / MSE):</strong> {best_psnr_row['Method']} (PSNR = {best_psnr_row['Mean_PSNR']} dB, MSE = {best_psnr_row['Mean_MSE']}).</li>
  <li><strong>Best Structural Preservation (SSIM):</strong> {best_ssim_row['Method']} (SSIM = {best_ssim_row['Mean_SSIM']}).</li>
  <li><strong>Best Edge Detail Preservation:</strong> {best_edge_row['Method']} (EdgeSim = {best_edge_row['Mean_EdgeSim']}).</li>
  <li><strong>Best Low-Illumination Fidelity:</strong> {best_low_light['Method']} (Low-Light PSNR = {best_low_light['LowLight_PSNR']} dB).</li>
</ul>

<h2>4. Visual Comparison Samples (12 Full Examples in results/visual_comparisons/)</h2>
<img src="results/visual_comparisons/example_01.png" alt="Example 01">
<img src="results/visual_comparisons/example_04.png" alt="Example 04">
<img src="results/visual_comparisons/example_07.png" alt="Example 07">
<img src="results/visual_comparisons/example_10.png" alt="Example 10">
</body>
</html>
"""
    html_path = PROJECT_DIR / "Final_Report.html"
    pdf_path = PROJECT_DIR / "Final_Report.pdf"
    html_path.write_text(html_doc, encoding="utf-8")
    print("Generated Final_Report.md and Final_Report.html")

    chrome = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    browser = chrome if chrome.is_file() else edge
    if browser.is_file():
        cmd = [
            str(browser),
            "--headless",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path.resolve()}",
            html_path.resolve().as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if res.returncode == 0 and pdf_path.is_file():
            print(f"Generated {pdf_path.name} ({pdf_path.stat().st_size} bytes)")
        else:
            raise RuntimeError(f"Failed to export Final_Report.pdf: {res.stderr}")


def generate_presentation(overall: list[dict], ocr: list[dict], stats: dict, params: dict) -> None:
    """Deliverable #6: 12-slide PowerPoint presentation (.pptx)."""
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    NAVY = RGBColor(26, 54, 93)
    BLUE = RGBColor(43, 108, 176)
    DARK = RGBColor(30, 35, 45)
    MUTED = RGBColor(90, 100, 115)
    WHITE = RGBColor(255, 255, 255)

    def add_header(slide, title_text: str, subtitle_text: str = ""):
        bar = slide.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(1.1))
        bar.fill.solid()
        bar.fill.fore_color.rgb = NAVY
        bar.line.fill.background()
        tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.18), Inches(12.2), Inches(0.55))
        p = tb.text_frame.paragraphs[0]
        p.text = title_text
        p.font.size = Pt(26)
        p.font.bold = True
        p.font.color.rgb = WHITE
        if subtitle_text:
            tb2 = slide.shapes.add_textbox(Inches(0.5), Inches(0.72), Inches(12.2), Inches(0.32))
            p2 = tb2.text_frame.paragraphs[0]
            p2.text = subtitle_text
            p2.font.size = Pt(12)
            p2.font.color.rgb = RGBColor(203, 213, 224)

    def add_bullets(slide, left, top, width, height, bullets: list[str], font_size: int = 16):
        tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
        tf = tb.text_frame
        tf.word_wrap = True
        for i, b in enumerate(bullets):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = f"•  {b}"
            p.font.size = Pt(font_size)
            p.font.color.rgb = DARK
            p.space_after = Pt(10)

    blank = prs.slide_layouts[6]

    # Slide 1: Title Slide
    s1 = prs.slides.add_slide(blank)
    bg = s1.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()
    tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.9), Inches(11.5), Inches(2.2))
    p = tb.text_frame.paragraphs[0]
    p.text = "Grayscale License Plate Image Enhancement\nfor Improved Character Recognition"
    p.font.size = Pt(38)
    p.font.bold = True
    p.font.color.rgb = WHITE
    tb2 = s1.shapes.add_textbox(Inches(0.9), Inches(4.3), Inches(11.5), Inches(1.8))
    tf2 = tb2.text_frame
    for i, line in enumerate([
        "Image Processing Course Project — LPBlur Dataset + All 37 Section Tasks Desktop GUI",
        "Faculty of Computers & Artificial Intelligence (FCAI) — Benha University (Fall 2026–2027)",
        "Python / PyCharm Implementation | 600 Real Paired Plates (100 Tuning / 500 Test)",
    ]):
        pp = tf2.paragraphs[0] if i == 0 else tf2.add_paragraph()
        pp.text = line
        pp.font.size = Pt(17 if i == 0 else 14)
        pp.font.color.rgb = RGBColor(203, 213, 224)
        pp.space_after = Pt(8)

    # Slide 2: Problem & Objectives
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "1. Problem Statement & Project Objectives", "Automatic License Plate Recognition (ALPR) under real-world degradation")
    add_bullets(s2, 0.7, 1.5, 11.8, 5.2, [
        "Captured license plates frequently suffer from motion blur, low illumination, low contrast, and rain.",
        "Goal: Restore useful character details in grayscale while minimizing noise and preserving structural information.",
        "Dataset: Real-world LPBlur dataset (haoyGONG/LPDGAN, IJCAI 2024 — 224×112 paired blurred & sharp plates).",
        "Strict Constraints Enforced: Mandatory grayscale luminance conversion, >= 4 classical techniques (we implemented 7+ & combined), sharp ground-truth references, and zero test images used for tuning.",
        "Unified PyCharm Desktop GUI integrates both the LPBlur Benchmark Suite and all 37 practical section functions (Gray, RGB, Binary).",
    ], font_size=17)

    # Slide 3: Suggested Workflow & System Architecture
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "2. End-to-End Methodology & Workflow", "Following the exact project workflow & strict tuning/test separation")
    add_bullets(s3, 0.7, 1.5, 11.8, 5.4, [
        "Step 1 — Input: 600 real paired LPBlur plates split cleanly into 100 Tuning pairs + 500 Test pairs.",
        "Step 2 — Grayscale Luminance Conversion: Identical ITU-R BT.601 formula Y = 0.299R + 0.587G + 0.114B for both blurred & sharp references.",
        "Step 3 — Classical Enhancement (7+ Methods): Histogram Equalization, CLAHE, Gamma Correction, Unsharp Masking, Wiener Filtering (Frequency & Spatial), Gaussian & Median Filtering, Multi-Scale Retinex (MSR), and Combined Restoration.",
        "Step 4 — Quantitative Evaluation: PSNR, SSIM, MSE, MAE, and Sobel Edge Similarity on all 500 unseen test pairs.",
        "Step 5 — Character Readability: Tesseract-OCR character recognition accuracy comparison before & after enhancement.",
    ], font_size=16)

    # Slide 4: Dataset Degradation Analysis
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "3. Dataset Preparation & Degradation Analysis (Task 1)", f"500 Test Pairs: {stats.get('low_light_count', 0)} Low-Light & {stats.get('normal_light_count', 0)} Normal-Light | Laplacian Sharpness Drop: {stats.get('sharpness_drop_pct', 0):.1f}%")
    img_deg = RESULTS_DIR / "intensity_degradation_analysis.png"
    if img_deg.is_file():
        s4.shapes.add_picture(str(img_deg), Inches(0.9), Inches(1.25), width=Inches(11.5))

    # Slide 5: Sample Blurred vs Sharp Pairs
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "4. LPBlur Grayscale Pairs: Blurred vs Sharp Ground Truth", "Spanning dark/low-light, moderate, and bright illumination conditions")
    img_pairs = RESULTS_DIR / "dataset_pairs_overview.png"
    if img_pairs.is_file():
        s5.shapes.add_picture(str(img_pairs), Inches(3.2), Inches(1.2), height=Inches(6.0))

    # Slide 6: Enhancement Techniques & Tuned Hyperparameters
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "5. Implemented Classical Enhancement Techniques (Task 2)", "Hyperparameters tuned EXCLUSIVELY on the 100 tuning pairs")
    add_bullets(s6, 0.7, 1.45, 11.8, 5.5, [
        "Histogram Equalization: Global CDF intensity redistribution.",
        f"CLAHE: Local contrast enhancement with clipLimit={params['CLAHE']['clip_limit']}, grid={tuple(params['CLAHE']['tile_grid_size'])}.",
        f"Gamma Correction: Power-law transformation with gamma={params['Gamma']['gamma']} (auto_low_light={params['Gamma']['auto_low_light']}).",
        f"Unsharp Masking: Edge-boosted sharpening with sigma={params['Unsharp']['sigma']}, amount={params['Unsharp']['amount']}.",
        f"Wiener Filtering: Frequency-domain deconvolution (PSF={params['Wiener_Freq']['psf_type']}, L={params['Wiener_Freq']['length']}, K={params['Wiener_Freq']['K']}) & Spatial Adaptive Wiener ({params['Wiener_Spatial']['win_size']}×{params['Wiener_Spatial']['win_size']}).",
        f"Gaussian & Median Filtering: Noise suppression (Median k={params['Median']['ksize']}, Gaussian sigma={params['Gaussian']['sigma']}).",
        "Multi-Scale Grayscale Retinex (MSR) & Combined Restoration Pipeline (Wiener + Unsharp + mild CLAHE).",
    ], font_size=15)

    # Slide 7: Quantitative Results Table
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "6. Quantitative Evaluation Table (500 Unseen Test Plates)", "PSNR (dB), SSIM, MSE, MAE, and Sobel Edge Preservation")
    cols = ["Method", "Mean_PSNR", "Mean_SSIM", "Mean_MSE", "Mean_MAE", "Mean_EdgeSim"]
    rows_n = len(overall) + 1
    tbl_shape = s7.shapes.add_table(rows_n, len(cols), Inches(0.6), Inches(1.35), Inches(12.1), Inches(5.6))
    tbl = tbl_shape.table
    for j, c in enumerate(cols):
        cell = tbl.cell(0, j)
        cell.text = c.replace("Mean_", "")
        cell.fill.solid()
        cell.fill.fore_color.rgb = BLUE
        p = cell.text_frame.paragraphs[0]
        p.font.bold = True
        p.font.size = Pt(12)
        p.font.color.rgb = WHITE
    for i, r in enumerate(overall, start=1):
        for j, c in enumerate(cols):
            cell = tbl.cell(i, j)
            cell.text = str(r[c])
            p = cell.text_frame.paragraphs[0]
            p.font.size = Pt(11)
            p.font.color.rgb = DARK

    # Slide 8: Quantitative Charts
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "7. Performance Comparison Charts (PSNR, SSIM, MSE)", "Visual summary across all 500 LPBlur test images")
    img_met = RESULTS_DIR / "metrics_comparison_chart.png"
    if img_met.is_file():
        s8.shapes.add_picture(str(img_met), Inches(0.4), Inches(1.6), width=Inches(12.5))

    # Slide 9: OCR Readability Comparison
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "8. Character Readability Evaluation (Tesseract-OCR)", "Comparing OCR character similarity before and after enhancement")
    img_ocr = RESULTS_DIR / "ocr_comparison_chart.png"
    if img_ocr.is_file():
        s9.shapes.add_picture(str(img_ocr), Inches(1.2), Inches(1.4), width=Inches(10.8))
    else:
        add_bullets(s9, 0.8, 2.0, 11.5, 4.0, ["OCR chart unavailable."])

    # Slide 10: Visual Comparison — Low-Light Plate
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "9. Visual Comparison — Low-Light License Plate Example", "12 full visual comparison sheets saved in results/visual_comparisons/")
    ex1 = RESULTS_DIR / "visual_comparisons" / "example_01.png"
    if ex1.is_file():
        s10.shapes.add_picture(str(ex1), Inches(0.6), Inches(1.25), width=Inches(12.1))

    # Slide 11: Visual Comparison — Normal-Light Plate
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "10. Visual Comparison — Normal-Light Motion-Blurred Plate", "Side-by-side comparison against Sharp Ground-Truth Reference")
    ex7 = RESULTS_DIR / "visual_comparisons" / "example_07.png"
    if ex7.is_file():
        s11.shapes.add_picture(str(ex7), Inches(0.6), Inches(1.25), width=Inches(12.1))

    # Slide 12: Discussion, GUI Demo & Conclusions
    s12 = prs.slides.add_slide(blank)
    add_header(s12, "11. Discussion, Unified PyCharm GUI & Conclusions", "Key takeaways & live demonstration readiness")
    add_bullets(s12, 0.7, 1.45, 11.8, 5.5, [
        "Contrast vs Fidelity Trade-off: Global Histogram Equalization & Retinex boost visibility strongly, but shift pixel intensities away from ground truth (lower PSNR).",
        "Balanced Restoration: Regularized Wiener Filtering, gentle Unsharp Masking, Gamma Correction, and CLAHE improve character stroke definition while controlling noise.",
        "Low-Light Advantage: Adaptive Gamma & CLAHE excel on dark plates without blowing out bright backgrounds.",
        "Unified PyCharm Desktop GUI (main.py): Live interactive demo of all 37 section functions (Gray/RGB/Binary) + interactive 500-plate LPBlur browser, live PSNR/SSIM/MSE, and live Tesseract-OCR.",
        "Thank you! Ready for live GUI demonstration & Q&A.",
    ], font_size=16)

    out_pptx = PROJECT_DIR / "LPBlur_Project_Presentation.pptx"
    prs.save(str(out_pptx))
    print(f"Generated {out_pptx.name}")


def generate_notebook() -> None:
    """Create clean nbformat v4 Jupyter Notebook importing src/ modules."""
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Unified Image Processing Project — LPBlur Grayscale Enhancement & 37 Section Tasks\n",
                "This notebook demonstrates the complete modular implementation in `src/`:\n",
                "1. All 37 section tasks from `Tasks - Sheet1.pdf` (`src/section_tasks.py`).\n",
                "2. All 6+ LPBlur grayscale enhancement methods (`src/lpblur_enhancement.py`).\n",
                "3. Quantitative evaluation (`PSNR`, `SSIM`, `MSE`, `MAE`, `EdgeSim`) and Tesseract-OCR (`src/metrics_and_ocr.py`).\n",
                "\n",
                "> **Tip:** Run `main.py` in PyCharm (or double-click `run_gui.bat`) to launch the full 2-Tab Desktop GUI.",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import csv, json\n",
                "from pathlib import Path\n",
                "import cv2\n",
                "import matplotlib.pyplot as plt\n",
                "import numpy as np\n",
                "\n",
                "from src import section_tasks as st\n",
                "from src import lpblur_enhancement as lpe\n",
                "from src import metrics_and_ocr as mo\n",
                "\n",
                "PROJECT_DIR = Path.cwd()\n",
                "print('Loaded modules successfully from:', PROJECT_DIR)\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 1. Inspect saved 500-Image LPBlur Benchmark Summary Table\n",
                "table_path = PROJECT_DIR / 'results' / 'performance_comparison_table.csv'\n",
                "with open(table_path, 'r', encoding='utf-8') as f:\n",
                "    for row in csv.DictReader(f):\n",
                "        print(f\"{row['Method']:25s} | PSNR={row['Mean_PSNR']:>6s} dB | SSIM={row['Mean_SSIM']} | MSE={row['Mean_MSE']:>7s} | EdgeSim={row['Mean_EdgeSim']}\")\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 2. Live Grayscale Enhancement Demo on a Test LPBlur Plate\n",
                "blur_files = sorted((PROJECT_DIR / 'dataset' / 'LPBlur_subset' / 'test' / 'blur').glob('*'))\n",
                "sharp_files = sorted((PROJECT_DIR / 'dataset' / 'LPBlur_subset' / 'test' / 'sharp').glob('*'))\n",
                "b_gray = lpe.to_grayscale_luminance(cv2.cvtColor(cv2.imread(str(blur_files[0])), cv2.COLOR_BGR2RGB))\n",
                "s_gray = lpe.to_grayscale_luminance(cv2.cvtColor(cv2.imread(str(sharp_files[0])), cv2.COLOR_BGR2RGB))\n",
                "\n",
                "outputs = {\n",
                "    'Sharp GT': s_gray,\n",
                "    'Blurred': b_gray,\n",
                "    'Hist Eq': lpe.enhance_hist_eq(b_gray),\n",
                "    'CLAHE': lpe.enhance_clahe(b_gray),\n",
                "    'Gamma': lpe.enhance_gamma(b_gray, 0.85),\n",
                "    'Unsharp': lpe.enhance_unsharp(b_gray, 1.2, 1.0),\n",
                "    'Wiener (Freq)': lpe.enhance_wiener(b_gray, 'frequency', 'motion', length=5, K=0.08),\n",
                "    'Retinex (MSR)': lpe.enhance_retinex(b_gray),\n",
                "}\n",
                "fig, axes = plt.subplots(2, 4, figsize=(14, 5))\n",
                "for ax, (title, im) in zip(axes.ravel(), outputs.items()):\n",
                "    ax.imshow(im, cmap='gray', vmin=0, vmax=255)\n",
                "    m = mo.evaluate_all_metrics(s_gray, im)\n",
                "    ax.set_title(title if title == 'Sharp GT' else f\"{title}\\nPSNR={m['PSNR']:.2f} | SSIM={m['SSIM']:.3f}\", fontsize=9)\n",
                "    ax.axis('off')\n",
                "plt.tight_layout()\n",
                "plt.show()\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 3. Launch the Unified 2-Tab Desktop GUI directly from Notebook (optional)\n",
                "# from src.gui_app import launch_gui\n",
                "# launch_gui()\n",
            ],
        },
    ]
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.4"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_nb = PROJECT_DIR / "LPBlur_Complete_Project.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"Generated {out_nb.name}")


def main() -> None:
    overall = read_csv_rows(RESULTS_DIR / "performance_comparison_table.csv")
    lighting = read_csv_rows(RESULTS_DIR / "low_vs_normal_light_comparison.csv")
    ocr = read_csv_rows(RESULTS_DIR / "ocr_readability_comparison.csv")
    stats = json.loads((RESULTS_DIR / "degradation_stats.json").read_text(encoding="utf-8"))
    params = json.loads((RESULTS_DIR / "tuning_best_params.json").read_text(encoding="utf-8"))

    generate_reports(overall, lighting, ocr, stats, params)
    generate_presentation(overall, ocr, stats, params)
    generate_notebook()


if __name__ == "__main__":
    main()
