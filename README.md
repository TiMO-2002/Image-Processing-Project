# Image Processing Unified Course & Section Project (PyCharm + Desktop GUI)

> **FCAI — Benha University | Fall 2026–2027**  
> Combines **all 37 practical section functions** (`Documents/Pre/Tasks - Sheet1.pdf`, supporting Gray / RGB / Binary) AND the **LPBlur Grayscale License Plate Image Enhancement Project** (`Documents/Pre/image student project 27.pdf`).

---

## 🚀 Quick Start for the Team (إزاي تشغّل البروجكت فوراً)

### 1. Download & Install Dependencies
1. Clone this repository (or click **Code → Download ZIP** and extract it):
   ```bash
   git clone https://github.com/TiMO-2002/Image-Processing-Project.git
   cd Image-Processing-Project
   ```
2. Install required Python packages (Python 3.10+ recommended):
   ```bash
   pip install -r requirements.txt
   ```
   *(Optional: Install **Tesseract-OCR** if you want to run live OCR checks in Tab 2; all precomputed 50-plate OCR tables and 500-image benchmark results are already included in `results/`.)*

### 2. Run in PyCharm (Recommended)
1. Open **PyCharm** → **File → Open** → select the `Image-Processing-Project` folder.
2. Select your Python 3.10+ interpreter if prompted.
3. Click the green **▶ Run** button with the preconfigured **`Run Project GUI`** configuration (`main.py`).

### 3. Quick Launch on Windows
* Double-click **`run_gui.bat`** in the project root folder, or run:
  ```bash
  python main.py
  ```

---

## 📂 Project Structure (تنظيم ملفات البروجكت)

| Path | Description (الوظيفة) |
| :--- | :--- |
| `main.py` | Main entry point launching the 2-Tab Desktop GUI |
| `run_gui.bat` | One-click Windows launcher for the GUI |
| `requirements.txt` | Python dependencies (`numpy`, `opencv-python`, `Pillow`, `matplotlib`, `python-pptx`, `gdown`) |
| `.idea/` | Shared PyCharm project configuration & Run Configurations (`Run Project GUI`, `Run LPBlur Evaluation`) |
| `src/section_tasks.py` | All **37 practical section tasks** supporting `Grayscale`, `RGB`, and `Binary` images |
| `src/lpblur_enhancement.py` | Mandatory luminance grayscale conversion + classical enhancement methods (Histogram Eq, CLAHE, Gamma, Unsharp, Wiener Freq & Spatial, Median/Gaussian, Multi-Scale Retinex, Combined) |
| `src/metrics_and_ocr.py` | Quantitative quality metrics (`PSNR`, `SSIM`, `MSE`, `MAE`, `EdgeSim`) + optional `Tesseract-OCR` evaluation |
| `src/gui_app.py` | 2-Tab Tkinter/Matplotlib Desktop GUI (Tab 1: 37 Section Tasks \| Tab 2: LPBlur 500-Plate Dashboard & Benchmarks) |
| `dataset/LPBlur_subset/` | **600 real LPBlur image pairs**: `tuning/` (100 pairs, tuning only) + `test/` (500 pairs, test only — zero overlap) |
| `dataset/sample_images/` | Sample `RGB`, `Gray`, `Binary`, and LPBlur images for Tab 1 testing |
| `results/` | Full 500-image benchmark CSVs, charts, OCR tables, and **12 visual comparison figures** (`visual_comparisons/example_01..12.png`) |
| `Documents/Final_Report.pdf` | Complete Final Report (PDF & Markdown in `Documents/Final_Report.md`, HTML at `Final_Report.html`) |
| `Documents/LPBlur_Project_Presentation.pptx` | Ready-to-present 12-slide PowerPoint presentation |
| `Documents/Post/Project_and_GUI_Complete_Guide.pdf` | Comprehensive Arabic/English Defense & Code Guide (GUI map, line-by-line code, variables, keywords, Report/PPTX summary, and 18 Q&As; HTML version at `Project_and_GUI_Complete_Guide.html`) |
| `Documents/Pre/` | Original project specifications (`image student project 27.pdf`, `Tasks - Sheet1.pdf`, `requirements.txt`) |
| `LPBlur_Complete_Project.ipynb` | Organized Jupyter Notebook showcasing the pipeline, tables, and visual results |
| `scripts/` | Reproducible evaluation, deliverable generation, PDF guide generation, and verification scripts |

---

## 📊 Key 500-Image LPBlur Benchmark Highlights

| Metric | Best Classical Method | Value (vs. Blurred Baseline) |
| :--- | :--- | :--- |
| **PSNR (dB)** ↑ | Wiener Filter (Spatial) | **22.63 dB** (vs. 22.60 dB) |
| **SSIM** ↑ | Wiener Filter (Spatial) | **0.7035** (vs. 0.6989) |
| **MAE** ↓ | Wiener Filter (Spatial) | **16.68** (vs. 16.70) |
| **MSE** ↓ | Gamma Correction | **572.71** (vs. 575.28) |
| **EdgeSim** ↑ | CLAHE | **0.7537** (vs. 0.7497) |
| **OCR Readable Rate (50 plates)** ↑ | Gaussian Filter | **56.0%** (vs. 50.0%) |
