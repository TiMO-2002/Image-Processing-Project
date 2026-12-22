"""Unified Image Processing Desktop GUI (PyCharm / Tkinter + ttk + Matplotlib + Pillow).

Tab 1: Section Tasks Toolbox — All 37 practical tasks from `Tasks - Sheet1.pdf` (Gray, RGB, Binary)
Tab 2: LPBlur License Plate Project — Grayscale Enhancement, Metrics (PSNR/SSIM/MSE/MAE),
       OCR Readability Check, Visual Comparisons, and 500-Image Benchmark Tables.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np
from PIL import Image, ImageTk

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src import lpblur_enhancement as lpe
from src import metrics_and_ocr as mo
from src import section_tasks as st

BG_DARK = "#1a202c"
BG_PANEL = "#f7fafc"
BG_CARD = "#ffffff"
ACCENT = "#2b6cb0"
ACCENT_HOVER = "#2c5282"
TEXT_MAIN = "#1a202c"
TEXT_MUTED = "#4a5568"
SUCCESS = "#2f855a"
DANGER = "#c53030"


def _np_to_photoimage(img: np.ndarray, max_w: int = 340, max_h: int = 230) -> ImageTk.PhotoImage:
    arr = np.asarray(img)
    if arr.ndim == 2:
        pil = Image.fromarray(arr, mode="L")
    else:
        pil = Image.fromarray(arr[:, :, :3], mode="RGB")
    w, h = pil.size
    scale = min(max_w / max(w, 1), max_h / max(h, 1))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    pil = pil.resize((new_w, new_h), Image.Resampling.LANCZOS)
    return ImageTk.PhotoImage(pil)


def _describe_image(img: np.ndarray | None) -> str:
    if img is None:
        return "No image loaded"
    if img.ndim == 2:
        kind = "Binary" if st.is_binary_image(img) else "Grayscale"
        return f"{img.shape[1]}x{img.shape[0]} | {kind} (1 ch) | mean={np.mean(img):.1f}"
    return f"{img.shape[1]}x{img.shape[0]} | RGB ({img.shape[2]} ch) | mean={np.mean(img):.1f}"


class ScrollableFrame(ttk.Frame):
    """Vertical scrollable container for the Section Tasks control sidebar."""

    def __init__(self, parent, width: int = 335, **kwargs):
        super().__init__(parent, **kwargs)
        self.canvas = tk.Canvas(self, width=width, bg=BG_PANEL, highlightthickness=0)
        self.vsb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas)

        self.inner.bind(
            "<Configure>",
            lambda _e: self.canvas.configure(scrollregion=self.canvas.bbox("all")),
        )
        self.win_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=self.vsb.set)

        self.canvas.pack(side="left", fill="both", expand=True)
        self.vsb.pack(side="right", fill="y")

        self.canvas.bind("<Configure>", self._on_canvas_resize)
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)

    def _on_canvas_resize(self, event):
        self.canvas.itemconfigure(self.win_id, width=event.width)

    def _on_mousewheel(self, event):
        widget = self.winfo_containing(event.x_root, event.y_root)
        if widget is None:
            return
        # Scroll only if cursor is inside this scrollable frame
        cur = widget
        while cur is not None:
            if cur == self:
                self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
                return
            cur = cur.master


class ImageProcessingGUI(tk.Tk):
    """Main Unified Application Window."""

    def __init__(self):
        super().__init__()
        self.title("FCAI Image Processing Project — 37 Section Tasks + LPBlur Enhancement Suite")
        self.geometry("1420x880")
        self.minsize(1180, 740)
        self.configure(bg=BG_PANEL)

        self._setup_style()
        self._build_header()

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=10, pady=(4, 10))

        self.tab_toolbox = ttk.Frame(self.notebook)
        self.tab_lpblur = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_toolbox, text="  Section Tasks Toolbox (All 37 Tasks: Gray / RGB / Binary)  ")
        self.notebook.add(self.tab_lpblur, text="  LPBlur License Plate Project (Enhancement, Metrics & OCR)  ")

        # State for Tab 1
        self.tb_orig: np.ndarray | None = None
        self.tb_out: np.ndarray | None = None
        self.tb_fft_cache: np.ndarray | None = None
        self.tb_chain_var = tk.BooleanVar(value=False)
        self._tb_photos: list[ImageTk.PhotoImage] = []

        # State for Tab 2
        self.lp_pairs: list[tuple[str, Path, Path]] = []
        self.lp_idx: int = 0
        self.lp_blur_gray: np.ndarray | None = None
        self.lp_sharp_gray: np.ndarray | None = None
        self.lp_enh_gray: np.ndarray | None = None
        self.lp_params: dict = self._load_tuned_params()
        self._lp_photos: list[ImageTk.PhotoImage] = []

        self._build_toolbox_tab()
        self._build_lpblur_tab()

        self._load_default_toolbox_sample()
        self._load_lpblur_dataset_list()
        self._load_benchmark_table("overall")

    # -------------------------------------------------------------------------
    # Styling & Header
    # -------------------------------------------------------------------------
    def _setup_style(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background=BG_PANEL)
        style.configure("Card.TFrame", background=BG_CARD, relief="solid", borderwidth=1)
        style.configure("TLabel", background=BG_PANEL, foreground=TEXT_MAIN, font=("Segoe UI", 9))
        style.configure("Card.TLabel", background=BG_CARD, foreground=TEXT_MAIN, font=("Segoe UI", 9))
        style.configure("Title.TLabel", background=BG_DARK, foreground="#ffffff", font=("Segoe UI", 13, "bold"))
        style.configure("Sub.TLabel", background=BG_DARK, foreground="#cbd5e0", font=("Segoe UI", 9))
        style.configure("Section.TLabelframe", background=BG_CARD, padding=6)
        style.configure(
            "Section.TLabelframe.Label",
            background=BG_CARD,
            foreground=ACCENT,
            font=("Segoe UI", 9, "bold"),
        )
        style.configure("Accent.TButton", background=ACCENT, foreground="#ffffff", font=("Segoe UI", 9, "bold"), padding=(8, 4))
        style.map("Accent.TButton", background=[("active", ACCENT_HOVER)])
        style.configure("TNotebook.Tab", font=("Segoe UI", 10, "bold"), padding=(12, 6))
        style.configure("Treeview", font=("Segoe UI", 9), rowheight=23)
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"))

    def _build_header(self):
        hdr = tk.Frame(self, bg=BG_DARK, height=54)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        ttk.Label(
            hdr,
            text="Image Processing Unified Project — FCAI Benha University",
            style="Title.TLabel",
        ).pack(side="left", padx=16, pady=(6, 0))
        ttk.Label(
            hdr,
            text="All 37 Practical Functions (Gray/RGB/Binary)  |  LPBlur License Plate Enhancement & Benchmark",
            style="Sub.TLabel",
        ).pack(side="right", padx=16, pady=(8, 0))

    # =========================================================================
    # TAB 1: SECTION TASKS TOOLBOX (ALL 37 FUNCTIONS)
    # =========================================================================
    def _build_toolbox_tab(self):
        # Top toolbar
        bar = ttk.Frame(self.tab_toolbox)
        bar.pack(fill="x", padx=8, pady=6)

        ttk.Button(bar, text="Load Image...", style="Accent.TButton", command=self._tb_load_file).pack(side="left", padx=(0, 6))

        ttk.Label(bar, text="Quick Sample:").pack(side="left", padx=(4, 4))
        self.tb_sample_var = tk.StringVar()
        self.tb_sample_cb = ttk.Combobox(bar, textvariable=self.tb_sample_var, width=22, state="readonly")
        self.tb_sample_cb.pack(side="left", padx=(0, 6))
        self.tb_sample_cb.bind("<<ComboboxSelected>>", lambda _e: self._tb_load_selected_sample())

        ttk.Checkbutton(
            bar,
            text="Chain Mode (Apply on Output)",
            variable=self.tb_chain_var,
        ).pack(side="left", padx=8)

        ttk.Button(bar, text="Reset to Original", command=self._tb_reset).pack(side="left", padx=4)
        ttk.Button(bar, text="Save Output...", command=self._tb_save_output).pack(side="left", padx=4)

        self.tb_status_lbl = ttk.Label(bar, text="Ready", foreground=ACCENT, font=("Segoe UI", 9, "bold"))
        self.tb_status_lbl.pack(side="right", padx=8)

        # Body split: Left scrollable controls | Right display + histograms
        body = ttk.Frame(self.tab_toolbox)
        body.pack(fill="both", expand=True, padx=8, pady=(0, 6))

        self.tb_sidebar = ScrollableFrame(body, width=355)
        self.tb_sidebar.pack(side="left", fill="y", padx=(0, 8))
        self._populate_toolbox_controls(self.tb_sidebar.inner)

        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True)

        # Top images card
        img_frame = ttk.Frame(right)
        img_frame.pack(fill="both", expand=True)

        left_card = ttk.Frame(img_frame, style="Card.TFrame", padding=6)
        left_card.pack(side="left", fill="both", expand=True, padx=(0, 4))
        ttk.Label(left_card, text="Original / Input Image", style="Card.TLabel", font=("Segoe UI", 10, "bold")).pack()
        self.tb_in_info = ttk.Label(left_card, text="", style="Card.TLabel", foreground=TEXT_MUTED)
        self.tb_in_info.pack()
        self.tb_in_img_lbl = tk.Label(left_card, bg="#edf2f7")
        self.tb_in_img_lbl.pack(fill="both", expand=True, pady=4)

        right_card = ttk.Frame(img_frame, style="Card.TFrame", padding=6)
        right_card.pack(side="left", fill="both", expand=True, padx=(4, 0))
        ttk.Label(right_card, text="Processed Output Image", style="Card.TLabel", font=("Segoe UI", 10, "bold")).pack()
        self.tb_out_info = ttk.Label(right_card, text="", style="Card.TLabel", foreground=TEXT_MUTED)
        self.tb_out_info.pack()
        self.tb_out_img_lbl = tk.Label(right_card, bg="#edf2f7")
        self.tb_out_img_lbl.pack(fill="both", expand=True, pady=4)

        # Bottom histograms canvas
        hist_card = ttk.Frame(right, style="Card.TFrame", padding=4)
        hist_card.pack(fill="both", expand=True, pady=(6, 0))
        self.tb_fig = Figure(figsize=(8.6, 2.55), dpi=95)
        self.tb_ax_in = self.tb_fig.add_subplot(121)
        self.tb_ax_out = self.tb_fig.add_subplot(122)
        self.tb_canvas = FigureCanvasTkAgg(self.tb_fig, master=hist_card)
        self.tb_canvas.get_tk_widget().pack(fill="both", expand=True)

    def _populate_toolbox_controls(self, parent: ttk.Frame):
        # 1. Conversion
        sec1 = ttk.Labelframe(parent, text="1. Conversion", style="Section.TLabelframe")
        sec1.pack(fill="x", padx=4, pady=4)
        r = ttk.Frame(sec1)
        r.pack(fill="x", pady=2)
        ttk.Label(r, text="Gray Method:").pack(side="left")
        self.c_gray_method = ttk.Combobox(r, values=["luminance", "weighted_lab", "average", "red", "green", "blue"], width=13, state="readonly")
        self.c_gray_method.set("luminance")
        self.c_gray_method.pack(side="left", padx=4)
        ttk.Button(r, text="RGB -> Gray", command=lambda: self._tb_apply("RGB2Gray", lambda im: st.rgb2gray(im, self.c_gray_method.get()))).pack(side="right")

        r2 = ttk.Frame(sec1)
        r2.pack(fill="x", pady=2)
        ttk.Label(r2, text="T:").pack(side="left")
        self.c_thresh = tk.IntVar(value=128)
        ttk.Spinbox(r2, from_=0, to=255, textvariable=self.c_thresh, width=5).pack(side="left", padx=2)
        self.c_bin_method = ttk.Combobox(r2, values=["manual", "otsu", "adaptive"], width=8, state="readonly")
        self.c_bin_method.set("manual")
        self.c_bin_method.pack(side="left", padx=2)
        ttk.Button(r2, text="Gray->Bin", command=lambda: self._tb_apply("Gray2Binary", lambda im: st.gray2binary(im, self.c_thresh.get(), self.c_bin_method.get()))).pack(side="left", padx=2)
        ttk.Button(r2, text="RGB->Bin", command=lambda: self._tb_apply("RGB2Binary", lambda im: st.rgb2binary(im, self.c_thresh.get(), self.c_gray_method.get(), self.c_bin_method.get()))).pack(side="right")

        # 2. Point Processing
        sec2 = ttk.Labelframe(parent, text="2. Point Processing (Gray / RGB / Binary)", style="Section.TLabelframe")
        sec2.pack(fill="x", padx=4, pady=4)
        p1 = ttk.Frame(sec2)
        p1.pack(fill="x", pady=2)
        ttk.Label(p1, text="Offset:").pack(side="left")
        self.p_bright = tk.DoubleVar(value=45.0)
        ttk.Spinbox(p1, from_=-255, to=255, increment=5, textvariable=self.p_bright, width=6).pack(side="left", padx=2)
        ttk.Button(p1, text="Brightness", command=lambda: self._tb_apply("Brightness", lambda im: st.brightness(im, self.p_bright.get()))).pack(side="left", padx=3)
        ttk.Button(p1, text="Negative", command=lambda: self._tb_apply("Negative", st.negative)).pack(side="right")

        p2 = ttk.Frame(sec2)
        p2.pack(fill="x", pady=2)
        ttk.Label(p2, text="c:").pack(side="left")
        self.p_c = tk.DoubleVar(value=1.0)
        ttk.Spinbox(p2, from_=0.1, to=5.0, increment=0.1, textvariable=self.p_c, width=5).pack(side="left", padx=2)
        ttk.Button(p2, text="LOG", command=lambda: self._tb_apply("Log Transform", lambda im: st.log_transform(im, self.p_c.get()))).pack(side="left", padx=2)
        ttk.Button(p2, text="Inverse Log", command=lambda: self._tb_apply("Inverse LogRoot", lambda im: st.inverse_log_root(im, self.p_c.get()))).pack(side="right")

        p3 = ttk.Frame(sec2)
        p3.pack(fill="x", pady=2)
        ttk.Label(p3, text="Val:").pack(side="left")
        self.p_gamma = tk.DoubleVar(value=0.6)
        ttk.Spinbox(p3, from_=0.1, to=5.0, increment=0.1, textvariable=self.p_gamma, width=5).pack(side="left", padx=2)
        ttk.Button(p3, text="Gamma", command=lambda: self._tb_apply("Gamma Correction", lambda im: st.gamma_correction(im, self.p_gamma.get(), self.p_c.get()))).pack(side="left", padx=2)
        ttk.Button(p3, text="Power", command=lambda: self._tb_apply("Power Transform", lambda im: st.power_transform(im, self.p_gamma.get(), self.p_c.get()))).pack(side="left", padx=2)
        ttk.Button(p3, text="Root", command=lambda: self._tb_apply("Root Transform", lambda im: st.root_transform(im, self.p_gamma.get(), self.p_c.get()))).pack(side="right")

        # 3. Histogram
        sec3 = ttk.Labelframe(parent, text="3. Histogram (Gray / RGB)", style="Section.TLabelframe")
        sec3.pack(fill="x", padx=4, pady=4)
        h1 = ttk.Frame(sec3)
        h1.pack(fill="x", pady=2)
        ttk.Label(h1, text="Min/Max:").pack(side="left")
        self.h_min = tk.IntVar(value=0)
        self.h_max = tk.IntVar(value=255)
        ttk.Spinbox(h1, from_=0, to=254, textvariable=self.h_min, width=4).pack(side="left", padx=1)
        ttk.Spinbox(h1, from_=1, to=255, textvariable=self.h_max, width=4).pack(side="left", padx=1)
        ttk.Button(h1, text="Stretch", command=lambda: self._tb_apply("Contrast Stretching", lambda im: st.contrast_stretching(im, self.h_min.get(), self.h_max.get()))).pack(side="left", padx=2)
        ttk.Button(h1, text="Equalize", command=lambda: self._tb_apply("Histogram Equalization", st.histogram_equalization)).pack(side="right")

        # 4. Linear Filtering
        sec4 = ttk.Labelframe(parent, text="4. Linear Filtering (Gray / RGB)", style="Section.TLabelframe")
        sec4.pack(fill="x", padx=4, pady=4)
        l1 = ttk.Frame(sec4)
        l1.pack(fill="x", pady=2)
        ttk.Label(l1, text="Pad:").pack(side="left")
        self.l_pad = tk.IntVar(value=10)
        ttk.Spinbox(l1, from_=1, to=60, textvariable=self.l_pad, width=4).pack(side="left", padx=2)
        self.l_pad_mode = ttk.Combobox(l1, values=["zero", "replicate", "reflect", "wrap"], width=8, state="readonly")
        self.l_pad_mode.set("zero")
        self.l_pad_mode.pack(side="left", padx=2)
        ttk.Button(l1, text="Apply Padding", command=lambda: self._tb_apply("Padding", lambda im: st.pad_image(im, self.l_pad.get(), self.l_pad.get(), self.l_pad_mode.get()))).pack(side="right")

        l2 = ttk.Frame(sec4)
        l2.pack(fill="x", pady=2)
        ttk.Label(l2, text="ksize:").pack(side="left")
        self.l_ksize = ttk.Combobox(l2, values=[3, 5, 7], width=4, state="readonly")
        self.l_ksize.set(3)
        self.l_ksize.pack(side="left", padx=2)
        ttk.Button(l2, text="Mean Filter", command=lambda: self._tb_apply("Mean Filter", lambda im: st.mean_filter(im, int(self.l_ksize.get())))).pack(side="left", padx=2)
        ttk.Button(l2, text="Weight Filter", command=lambda: self._tb_apply("Weight Filter", lambda im: st.weight_filter(im, int(self.l_ksize.get())))).pack(side="right")

        l3 = ttk.Frame(sec4)
        l3.pack(fill="x", pady=2)
        ttk.Label(l3, text="3x3 Mask:").pack(side="left")
        self.l_mask_str = tk.StringVar(value="0,-1,0;-1,5,-1;0,-1,0")
        ttk.Entry(l3, textvariable=self.l_mask_str, width=18).pack(side="left", padx=2)
        ttk.Button(l3, text="Correlate", command=self._tb_apply_custom_corr).pack(side="right")

        l4 = ttk.Frame(sec4)
        l4.pack(fill="x", pady=2)
        ttk.Button(l4, text="Point Detect (8)", command=lambda: self._tb_apply("Point Detection", lambda im: st.point_detection(im, 8))).pack(side="left", padx=2)
        ttk.Button(l4, text="Point Sharpen (8)", command=lambda: self._tb_apply("Point Sharpening", lambda im: st.point_sharpening(im, 8))).pack(side="right", padx=2)

        l5 = ttk.Frame(sec4)
        l5.pack(fill="x", pady=2)
        self.l_edge_type = ttk.Combobox(l5, values=["sobel", "robert"], width=7, state="readonly")
        self.l_edge_type.set("sobel")
        self.l_edge_type.pack(side="left", padx=1)
        self.l_dir = ttk.Combobox(l5, values=["H", "V", "DL", "DR", "ALL"], width=4, state="readonly")
        self.l_dir.set("H")
        self.l_dir.pack(side="left", padx=2)
        ttk.Button(l5, text="Line Detect", command=lambda: self._tb_apply(f"Line Detect ({self.l_edge_type.get()} {self.l_dir.get()})", lambda im: st.line_detection(im, self.l_dir.get(), self.l_edge_type.get()))).pack(side="left", padx=2)
        ttk.Button(l5, text="Line Sharp", command=lambda: self._tb_apply(f"Line Sharpen ({self.l_dir.get()})", lambda im: st.line_sharpening(im, "H" if self.l_dir.get() == "ALL" else self.l_dir.get()))).pack(side="right")

        # 5. Non-linear Filtering
        sec5 = ttk.Labelframe(parent, text="5. Non-linear Filtering (Gray / RGB)", style="Section.TLabelframe")
        sec5.pack(fill="x", padx=4, pady=4)
        nl1 = ttk.Frame(sec5)
        nl1.pack(fill="x", pady=2)
        ttk.Label(nl1, text="ksize:").pack(side="left")
        self.nl_ksize = ttk.Combobox(nl1, values=[3, 5, 7], width=4, state="readonly")
        self.nl_ksize.set(3)
        self.nl_ksize.pack(side="left", padx=2)
        ttk.Button(nl1, text="Min", width=5, command=lambda: self._tb_apply("Min Filter", lambda im: st.min_filter(im, int(self.nl_ksize.get())))).pack(side="left", padx=1)
        ttk.Button(nl1, text="Max", width=5, command=lambda: self._tb_apply("Max Filter", lambda im: st.max_filter(im, int(self.nl_ksize.get())))).pack(side="left", padx=1)
        ttk.Button(nl1, text="Median", width=7, command=lambda: self._tb_apply("Median Filter", lambda im: st.median_filter(im, int(self.nl_ksize.get())))).pack(side="left", padx=1)
        ttk.Button(nl1, text="MidPt", width=6, command=lambda: self._tb_apply("MidPoint Filter", lambda im: st.midpoint_filter(im, int(self.nl_ksize.get())))).pack(side="right")

        # 6 & 7. Frequency Domain
        sec6 = ttk.Labelframe(parent, text="6 & 7. Frequency Domain Filtering (Gray / RGB)", style="Section.TLabelframe")
        sec6.pack(fill="x", padx=4, pady=4)
        f0 = ttk.Frame(sec6)
        f0.pack(fill="x", pady=2)
        ttk.Button(f0, text="Fourier Transform (FFT)", command=self._tb_apply_fft).pack(side="left", padx=2, expand=True, fill="x")
        ttk.Button(f0, text="Inverse FFT (IFFT)", command=self._tb_apply_ifft).pack(side="right", padx=2, expand=True, fill="x")

        f1 = ttk.Frame(sec6)
        f1.pack(fill="x", pady=2)
        ttk.Label(f1, text="D0:").pack(side="left")
        self.f_d0 = tk.DoubleVar(value=35.0)
        ttk.Spinbox(f1, from_=5, to=250, increment=5, textvariable=self.f_d0, width=5).pack(side="left", padx=2)
        ttk.Label(f1, text="Order n:").pack(side="left")
        self.f_n = tk.IntVar(value=2)
        ttk.Spinbox(f1, from_=1, to=10, textvariable=self.f_n, width=4).pack(side="left", padx=2)

        f2 = ttk.Frame(sec6)
        f2.pack(fill="x", pady=2)
        ttk.Button(f2, text="Ideal LP", command=lambda: self._tb_apply("Ideal LPF", lambda im: st.ideal_low_pass_filter(im, self.f_d0.get()))).pack(side="left", expand=True, fill="x", padx=1)
        ttk.Button(f2, text="Ideal HP", command=lambda: self._tb_apply("Ideal HPF", lambda im: st.ideal_high_pass_filter(im, self.f_d0.get()))).pack(side="left", expand=True, fill="x", padx=1)

        f3 = ttk.Frame(sec6)
        f3.pack(fill="x", pady=2)
        ttk.Button(f3, text="Butter LP", command=lambda: self._tb_apply("Butterworth LPF", lambda im: st.butterworth_low_pass_filter(im, self.f_d0.get(), self.f_n.get()))).pack(side="left", expand=True, fill="x", padx=1)
        ttk.Button(f3, text="Butter HP", command=lambda: self._tb_apply("Butterworth HPF", lambda im: st.butterworth_high_pass_filter(im, self.f_d0.get(), self.f_n.get()))).pack(side="left", expand=True, fill="x", padx=1)

        f4 = ttk.Frame(sec6)
        f4.pack(fill="x", pady=2)
        ttk.Button(f4, text="Gauss LP", command=lambda: self._tb_apply("Gaussian LPF", lambda im: st.gaussian_low_pass_filter(im, self.f_d0.get()))).pack(side="left", expand=True, fill="x", padx=1)
        ttk.Button(f4, text="Gauss HP", command=lambda: self._tb_apply("Gaussian HPF", lambda im: st.gaussian_high_pass_filter(im, self.f_d0.get()))).pack(side="left", expand=True, fill="x", padx=1)

        # 8. Noise (Add & Remove)
        sec8 = ttk.Labelframe(parent, text="8. Noise Models (Gray / RGB — Add & Remove)", style="Section.TLabelframe")
        sec8.pack(fill="x", padx=4, pady=4)
        n1 = ttk.Frame(sec8)
        n1.pack(fill="x", pady=2)
        ttk.Label(n1, text="Type:").pack(side="left")
        self.n_type = ttk.Combobox(
            n1,
            values=["Salt & Pepper", "Uniform", "Gaussian", "Rayleigh", "Exponential", "Gamma"],
            width=16,
            state="readonly",
        )
        self.n_type.set("Salt & Pepper")
        self.n_type.pack(side="left", padx=4)

        n2 = ttk.Frame(sec8)
        n2.pack(fill="x", pady=2)
        ttk.Label(n2, text="P1 (Ps/a/sig):").pack(side="left")
        self.n_p1 = tk.DoubleVar(value=0.05)
        ttk.Entry(n2, textvariable=self.n_p1, width=6).pack(side="left", padx=2)
        ttk.Label(n2, text="P2 (Pp/b/m):").pack(side="left")
        self.n_p2 = tk.DoubleVar(value=0.05)
        ttk.Entry(n2, textvariable=self.n_p2, width=6).pack(side="left", padx=2)

        n3 = ttk.Frame(sec8)
        n3.pack(fill="x", pady=2)
        ttk.Label(n3, text="Perc (Uniform):").pack(side="left")
        self.n_perc = tk.DoubleVar(value=0.5)
        ttk.Entry(n3, textvariable=self.n_perc, width=5).pack(side="left", padx=2)
        ttk.Button(n3, text="Add Noise", command=lambda: self._tb_apply_noise("add")).pack(side="left", padx=3)
        ttk.Button(n3, text="Remove Noise", command=lambda: self._tb_apply_noise("remove")).pack(side="right")

        self.n_type.bind("<<ComboboxSelected>>", self._on_noise_type_changed)

        # 9. Noise Removal Filters
        sec9 = ttk.Labelframe(parent, text="9. Noise Removal Filters (Gray / RGB)", style="Section.TLabelframe")
        sec9.pack(fill="x", padx=4, pady=4)
        r1 = ttk.Frame(sec9)
        r1.pack(fill="x", pady=2)
        ttk.Label(r1, text="ksize:").pack(side="left")
        self.nr_ksize = ttk.Combobox(r1, values=[3, 5, 7], width=4, state="readonly")
        self.nr_ksize.set(3)
        self.nr_ksize.pack(side="left", padx=2)
        ttk.Label(r1, text="Q:").pack(side="left")
        self.nr_q = tk.DoubleVar(value=1.5)
        ttk.Spinbox(r1, from_=-3.0, to=3.0, increment=0.5, textvariable=self.nr_q, width=5).pack(side="left", padx=2)

        r2 = ttk.Frame(sec9)
        r2.pack(fill="x", pady=2)
        ttk.Button(r2, text="Geometric", command=lambda: self._tb_apply("Geometric Mean", lambda im: st.geometric_mean_filter(im, int(self.nr_ksize.get())))).pack(side="left", expand=True, fill="x", padx=1)
        ttk.Button(r2, text="Harmonic", command=lambda: self._tb_apply("Harmonic Mean", lambda im: st.harmonic_mean_filter(im, int(self.nr_ksize.get())))).pack(side="left", expand=True, fill="x", padx=1)
        ttk.Button(r2, text="Contraharm.", command=lambda: self._tb_apply(f"Contraharmonic (Q={self.nr_q.get()})", lambda im: st.contraharmonic_mean_filter(im, int(self.nr_ksize.get()), self.nr_q.get()))).pack(side="left", expand=True, fill="x", padx=1)

        r3 = ttk.Frame(sec9)
        r3.pack(fill="x", pady=2)
        ttk.Button(r3, text="Adaptive (Wiener)", command=lambda: self._tb_apply("Adaptive Local Wiener", lambda im: st.adaptive_filter(im, "local_wiener", ksize=int(self.nr_ksize.get())))).pack(side="left", expand=True, fill="x", padx=1)
        ttk.Button(r3, text="Adaptive Median", command=lambda: self._tb_apply("Adaptive Median Filter", lambda im: st.adaptive_filter(im, "adaptive_median", max_ksize=max(5, int(self.nr_ksize.get()) + 2)))).pack(side="left", expand=True, fill="x", padx=1)

    def _on_noise_type_changed(self, _event=None):
        defaults = {
            "Salt & Pepper": (0.05, 0.05),
            "Uniform": (-35.0, 35.0),
            "Gaussian": (20.0, 0.0),
            "Rayleigh": (0.0, 400.0),
            "Exponential": (0.05, 1.0),
            "Gamma": (0.1, 3.0),
        }
        p1, p2 = defaults.get(self.n_type.get(), (0.05, 0.05))
        self.n_p1.set(p1)
        self.n_p2.set(p2)

    def _tb_source(self) -> np.ndarray | None:
        if self.tb_chain_var.get() and self.tb_out is not None:
            return self.tb_out
        return self.tb_orig

    def _tb_apply(self, label: str, fn):
        src = self._tb_source()
        if src is None:
            messagebox.showwarning("No Image", "Please load an image first.")
            return
        try:
            self.tb_out = fn(src)
            self.tb_status_lbl.config(text=f"Applied: {label}")
            self._tb_refresh_views()
        except Exception as exc:
            messagebox.showerror("Error", f"Failed to apply {label}:\n{exc}")

    def _tb_apply_custom_corr(self):
        try:
            rows = [r.strip() for r in self.l_mask_str.get().split(";") if r.strip()]
            mat = np.array([[float(x) for x in r.split(",")] for r in rows], dtype=np.float64)
            self._tb_apply("Custom Correlation", lambda im: st.correlation(im, mat, pad_mode=self.l_pad_mode.get()))
        except Exception as exc:
            messagebox.showerror("Invalid Mask", f"Use semicolon-separated rows, e.g. 0,-1,0;-1,5,-1;0,-1,0\n{exc}")

    def _tb_apply_fft(self):
        src = self._tb_source()
        if src is None:
            return
        f_shift, vis = st.fourier_transform(src)
        self.tb_fft_cache = f_shift
        self.tb_out = vis
        self.tb_status_lbl.config(text="Applied: 2D Fourier Transform (Magnitude Spectrum)")
        self._tb_refresh_views()

    def _tb_apply_ifft(self):
        if self.tb_fft_cache is None:
            src = self._tb_source()
            if src is None:
                return
            self.tb_fft_cache, _ = st.fourier_transform(src)
        self.tb_out = st.inverse_fourier_transform(self.tb_fft_cache)
        self.tb_status_lbl.config(text="Applied: Inverse Fourier Transform (Reconstructed)")
        self._tb_refresh_views()

    def _tb_apply_noise(self, mode: str):
        nt = self.n_type.get()
        p1 = self.n_p1.get()
        p2 = self.n_p2.get()
        perc = self.n_perc.get()
        if nt == "Salt & Pepper":
            self._tb_apply(f"Salt & Pepper ({mode})", lambda im: st.salt_and_pepper_noise(im, ps=p1, pp=p2, mode=mode))
        elif nt == "Uniform":
            self._tb_apply(f"Uniform Noise ({mode})", lambda im: st.uniform_noise(im, a=p1, b=p2, perc=perc, mode=mode))
        elif nt == "Gaussian":
            self._tb_apply(f"Gaussian Noise ({mode})", lambda im: st.gaussian_noise(im, sig=p1, m=p2, mode=mode))
        elif nt == "Rayleigh":
            self._tb_apply(f"Rayleigh Noise ({mode})", lambda im: st.rayleigh_noise(im, a=p1, b=p2, mode=mode))
        elif nt == "Exponential":
            self._tb_apply(f"Exponential Noise ({mode})", lambda im: st.exponential_noise(im, a=p1, b=p2, mode=mode))
        elif nt == "Gamma":
            self._tb_apply(f"Gamma Noise ({mode})", lambda im: st.gamma_noise(im, a=p1, b=p2, mode=mode))

    def _tb_load_image_path(self, path: Path):
        pil = Image.open(path)
        arr = np.array(pil)
        if arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        self.tb_orig = arr.astype(np.uint8)
        self.tb_out = self.tb_orig.copy()
        self.tb_fft_cache = None
        self.tb_status_lbl.config(text=f"Loaded: {path.name}")
        self._tb_refresh_views()

    def _tb_load_file(self):
        fp = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("All Files", "*.*")],
        )
        if fp:
            self._tb_load_image_path(Path(fp))

    def _load_default_toolbox_sample(self):
        sample_dir = PROJECT_DIR / "dataset" / "sample_images"
        samples = sorted(p for p in sample_dir.glob("*") if p.is_file()) if sample_dir.exists() else []
        self._sample_map = {p.name: p for p in samples}
        self.tb_sample_cb["values"] = list(self._sample_map.keys())
        if samples:
            first = "bears.jpg" if "bears.jpg" in self._sample_map else samples[0].name
            self.tb_sample_var.set(first)
            self._tb_load_image_path(self._sample_map[first])

    def _tb_load_selected_sample(self):
        name = self.tb_sample_var.get()
        if name in self._sample_map:
            self._tb_load_image_path(self._sample_map[name])

    def _tb_reset(self):
        if self.tb_orig is not None:
            self.tb_out = self.tb_orig.copy()
            self.tb_fft_cache = None
            self.tb_status_lbl.config(text="Reset to Original")
            self._tb_refresh_views()

    def _tb_save_output(self):
        if self.tb_out is None:
            return
        fp = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if fp:
            mode = "L" if self.tb_out.ndim == 2 else "RGB"
            Image.fromarray(self.tb_out, mode=mode).save(fp)
            self.tb_status_lbl.config(text=f"Saved: {Path(fp).name}")

    def _plot_hist_on_ax(self, ax, img: np.ndarray, title: str):
        ax.clear()
        hdict = st.compute_histogram(img)
        if "Gray" in hdict:
            ax.plot(hdict["Gray"], color="#1a202c", lw=1.2)
            ax.fill_between(range(256), hdict["Gray"], color="#4299e1", alpha=0.35)
        else:
            for ch, col in (("R", "#e53e3e"), ("G", "#38a169"), ("B", "#3182ce")):
                ax.plot(hdict[ch], color=col, lw=1.1, label=ch)
            ax.legend(fontsize=7, loc="upper right")
        ax.set_title(title, fontsize=9)
        ax.set_xlim(0, 255)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.tick_params(labelsize=7.5)

    def _tb_refresh_views(self):
        self._tb_photos.clear()
        if self.tb_orig is not None:
            p_in = _np_to_photoimage(self.tb_orig, max_w=420, max_h=270)
            self._tb_photos.append(p_in)
            self.tb_in_img_lbl.config(image=p_in)
            self.tb_in_info.config(text=_describe_image(self.tb_orig))
            self._plot_hist_on_ax(self.tb_ax_in, self.tb_orig, "Input Histogram")

        if self.tb_out is not None:
            p_out = _np_to_photoimage(self.tb_out, max_w=420, max_h=270)
            self._tb_photos.append(p_out)
            self.tb_out_img_lbl.config(image=p_out)
            self.tb_out_info.config(text=_describe_image(self.tb_out))
            self._plot_hist_on_ax(self.tb_ax_out, self.tb_out, "Output Histogram")

        self.tb_fig.tight_layout()
        self.tb_canvas.draw_idle()

    # =========================================================================
    # TAB 2: LPBLUR LICENSE PLATE PROJECT (ENHANCEMENT, METRICS & OCR)
    # =========================================================================
    def _load_tuned_params(self) -> dict:
        p = PROJECT_DIR / "results" / "tuning_best_params.json"
        if p.is_file():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {
            "CLAHE": {"clip_limit": 2.0, "tile_grid_size": [8, 8]},
            "Gamma": {"gamma": 0.85, "auto_low_light": False},
            "Unsharp": {"sigma": 1.2, "amount": 1.0},
            "Wiener_Freq": {"psf_type": "motion", "length": 5, "angle": 0.0, "sigma": 1.0, "K": 0.08},
            "Wiener_Spatial": {"win_size": 5},
            "Median": {"ksize": 3},
            "Gaussian": {"ksize": 3, "sigma": 0.8},
            "Combined": {"wiener_length": 5, "wiener_K": 0.08, "unsharp_sigma": 1.0, "unsharp_amount": 0.8, "clahe_clip": 1.5},
        }

    def _build_lpblur_tab(self):
        # Top plate & method control bar
        top = ttk.Frame(self.tab_lpblur)
        top.pack(fill="x", padx=8, pady=6)

        ttk.Button(top, text="< Prev", width=7, command=lambda: self._lp_step(-1)).pack(side="left", padx=2)
        self.lp_plate_var = tk.StringVar()
        self.lp_plate_cb = ttk.Combobox(top, textvariable=self.lp_plate_var, width=32, state="readonly")
        self.lp_plate_cb.pack(side="left", padx=4)
        self.lp_plate_cb.bind("<<ComboboxSelected>>", lambda _e: self._lp_select_from_cb())
        ttk.Button(top, text="Next >", width=7, command=lambda: self._lp_step(1)).pack(side="left", padx=2)

        ttk.Label(top, text="Enhancement:").pack(side="left", padx=(14, 4))
        self.lp_method_var = tk.StringVar(value="CLAHE")
        self.lp_method_cb = ttk.Combobox(
            top,
            textvariable=self.lp_method_var,
            values=[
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
            ],
            width=22,
            state="readonly",
        )
        self.lp_method_cb.pack(side="left", padx=4)
        self.lp_method_cb.bind("<<ComboboxSelected>>", lambda _e: self._lp_apply_current())

        ttk.Label(top, text="Param 1:").pack(side="left", padx=(8, 2))
        self.lp_p1 = tk.DoubleVar(value=2.0)
        ttk.Entry(top, textvariable=self.lp_p1, width=6).pack(side="left", padx=2)
        ttk.Label(top, text="Param 2:").pack(side="left", padx=(4, 2))
        self.lp_p2 = tk.DoubleVar(value=0.08)
        ttk.Entry(top, textvariable=self.lp_p2, width=6).pack(side="left", padx=2)

        ttk.Button(top, text="Apply", style="Accent.TButton", command=self._lp_apply_current).pack(side="left", padx=4)
        ttk.Button(top, text="Compare All Methods", command=self._lp_open_compare_all).pack(side="left", padx=4)
        ttk.Button(top, text="Run OCR Check", command=self._lp_run_ocr).pack(side="left", padx=4)

        # 3-panel visual comparison (Blurred | Enhanced | Sharp GT)
        vis_row = ttk.Frame(self.tab_lpblur)
        vis_row.pack(fill="x", padx=8, pady=4)

        self.lp_lbls = {}
        for key, title in [
            ("blur", "Blurred Input (Grayscale Luminance)"),
            ("enh", "Enhanced Output (Grayscale)"),
            ("sharp", "Sharp Ground-Truth Reference (Grayscale)"),
        ]:
            card = ttk.Frame(vis_row, style="Card.TFrame", padding=6)
            card.pack(side="left", fill="both", expand=True, padx=4)
            ttk.Label(card, text=title, style="Card.TLabel", font=("Segoe UI", 9, "bold")).pack()
            lbl = tk.Label(card, bg="#edf2f7", height=130)
            lbl.pack(fill="x", pady=4)
            self.lp_lbls[key] = lbl

        # Live Quantitative Metrics + OCR Card
        met_card = ttk.Frame(self.tab_lpblur, style="Card.TFrame", padding=8)
        met_card.pack(fill="x", padx=12, pady=4)
        self.lp_metrics_lbl = ttk.Label(
            met_card,
            text="Metrics will appear here...",
            style="Card.TLabel",
            font=("Consolas", 10, "bold"),
        )
        self.lp_metrics_lbl.pack(side="left", padx=6)
        self.lp_ocr_lbl = ttk.Label(
            met_card,
            text="OCR: Click 'Run OCR Check' to test readability",
            style="Card.TLabel",
            foreground=ACCENT,
            font=("Segoe UI", 9, "bold"),
        )
        self.lp_ocr_lbl.pack(side="right", padx=6)

        # Bottom split: Left 3-Histogram plot | Right 500-Image Benchmark Table
        bot = ttk.Frame(self.tab_lpblur)
        bot.pack(fill="both", expand=True, padx=8, pady=(4, 6))

        hist_wrap = ttk.Frame(bot, style="Card.TFrame", padding=4)
        hist_wrap.pack(side="left", fill="both", expand=True, padx=(0, 6))
        self.lp_fig = Figure(figsize=(5.5, 2.8), dpi=90)
        self.lp_ax = self.lp_fig.add_subplot(111)
        self.lp_canvas = FigureCanvasTkAgg(self.lp_fig, master=hist_wrap)
        self.lp_canvas.get_tk_widget().pack(fill="both", expand=True)

        tbl_wrap = ttk.Frame(bot, style="Card.TFrame", padding=6)
        tbl_wrap.pack(side="left", fill="both", expand=True)

        tbl_hdr = ttk.Frame(tbl_wrap)
        tbl_hdr.pack(fill="x", pady=(0, 4))
        ttk.Label(tbl_hdr, text="500-Image LPBlur Benchmark Results", font=("Segoe UI", 10, "bold")).pack(side="left")
        ttk.Button(tbl_hdr, text="Overall Table", command=lambda: self._load_benchmark_table("overall")).pack(side="right", padx=2)
        ttk.Button(tbl_hdr, text="Low vs Normal Light", command=lambda: self._load_benchmark_table("lighting")).pack(side="right", padx=2)
        ttk.Button(tbl_hdr, text="OCR Table", command=lambda: self._load_benchmark_table("ocr")).pack(side="right", padx=2)
        ttk.Button(tbl_hdr, text="Open Visuals Folder", command=self._lp_open_visuals_folder).pack(side="right", padx=2)

        self.lp_tree = ttk.Treeview(tbl_wrap, show="headings", height=9)
        self.lp_tree.pack(fill="both", expand=True)

        # Sync default param boxes on method change
        self.lp_method_cb.bind("<<ComboboxSelected>>", self._lp_on_method_select)

    def _lp_on_method_select(self, _event=None):
        m = self.lp_method_var.get()
        p = self.lp_params
        if m == "CLAHE":
            self.lp_p1.set(p.get("CLAHE", {}).get("clip_limit", 2.0))
            self.lp_p2.set(p.get("CLAHE", {}).get("tile_grid_size", [8, 8])[0])
        elif m == "Gamma Correction":
            self.lp_p1.set(p.get("Gamma", {}).get("gamma", 0.85))
            self.lp_p2.set(1.0 if p.get("Gamma", {}).get("auto_low_light", False) else 0.0)
        elif m == "Unsharp Masking":
            self.lp_p1.set(p.get("Unsharp", {}).get("sigma", 1.2))
            self.lp_p2.set(p.get("Unsharp", {}).get("amount", 1.0))
        elif m == "Wiener Filter (Freq)":
            self.lp_p1.set(p.get("Wiener_Freq", {}).get("length", 5))
            self.lp_p2.set(p.get("Wiener_Freq", {}).get("K", 0.08))
        elif m == "Wiener Filter (Spatial)":
            self.lp_p1.set(p.get("Wiener_Spatial", {}).get("win_size", 5))
            self.lp_p2.set(0.0)
        elif m == "Median Filter":
            self.lp_p1.set(p.get("Median", {}).get("ksize", 3))
            self.lp_p2.set(0.0)
        elif m == "Gaussian Filter":
            self.lp_p1.set(p.get("Gaussian", {}).get("ksize", 3))
            self.lp_p2.set(p.get("Gaussian", {}).get("sigma", 0.8))
        self._lp_apply_current()

    def _load_lpblur_dataset_list(self):
        test_dir = PROJECT_DIR / "dataset" / "LPBlur_subset" / "test"
        blur_dir = test_dir / "blur"
        sharp_dir = test_dir / "sharp"
        if not blur_dir.exists() or not sharp_dir.exists():
            return
        sharp_map = {p.stem: p for p in sharp_dir.iterdir() if p.is_file()}
        self.lp_pairs = []
        for bp in sorted(blur_dir.iterdir()):
            if bp.is_file() and bp.stem in sharp_map:
                self.lp_pairs.append((bp.stem, bp, sharp_map[bp.stem]))
        names = [f"[{i+1:03d}] {p[0]}" for i, p in enumerate(self.lp_pairs)]
        self.lp_plate_cb["values"] = names
        if names:
            self.lp_idx = 0
            self.lp_plate_var.set(names[0])
            self._lp_load_index(0)

    def _lp_step(self, delta: int):
        if not self.lp_pairs:
            return
        self.lp_idx = (self.lp_idx + delta) % len(self.lp_pairs)
        self.lp_plate_var.set(self.lp_plate_cb["values"][self.lp_idx])
        self._lp_load_index(self.lp_idx)

    def _lp_select_from_cb(self):
        idx = self.lp_plate_cb.current()
        if 0 <= idx < len(self.lp_pairs):
            self.lp_idx = idx
            self._lp_load_index(idx)

    def _lp_load_index(self, idx: int):
        _, bp, sp = self.lp_pairs[idx]
        b_bgr = cv2.imread(str(bp), cv2.IMREAD_COLOR)
        s_bgr = cv2.imread(str(sp), cv2.IMREAD_COLOR)
        if b_bgr is None or s_bgr is None:
            return
        self.lp_blur_gray = lpe.to_grayscale_luminance(cv2.cvtColor(b_bgr, cv2.COLOR_BGR2RGB))
        self.lp_sharp_gray = lpe.to_grayscale_luminance(cv2.cvtColor(s_bgr, cv2.COLOR_BGR2RGB))
        self.lp_ocr_lbl.config(text="OCR: Click 'Run OCR Check' to compare readability")
        self._lp_apply_current()

    def _lp_run_method(self, gray: np.ndarray, method: str, p1: float, p2: float) -> np.ndarray:
        if method == "Histogram Equalization":
            return lpe.enhance_hist_eq(gray)
        if method == "CLAHE":
            g = max(2, int(round(p2)))
            return lpe.enhance_clahe(gray, clip_limit=p1, tile_grid_size=(g, g))
        if method == "Gamma Correction":
            return lpe.enhance_gamma(gray, gamma=p1, auto_low_light=(p2 >= 0.5))
        if method == "Unsharp Masking":
            return lpe.enhance_unsharp(gray, sigma=p1, amount=p2)
        if method == "Wiener Filter (Freq)":
            wf = self.lp_params.get("Wiener_Freq", {})
            return lpe.enhance_wiener(gray, mode="frequency", psf_type=wf.get("psf_type", "motion"), length=int(round(p1)), K=p2)
        if method == "Wiener Filter (Spatial)":
            return lpe.enhance_wiener(gray, mode="spatial", win_size=int(round(p1)))
        if method == "Median Filter":
            return lpe.enhance_gaussian_median(gray, method="median", ksize=int(round(p1)))
        if method == "Gaussian Filter":
            return lpe.enhance_gaussian_median(gray, method="gaussian", ksize=int(round(p1)), sigma=p2)
        if method == "Retinex (MSR)":
            return lpe.enhance_retinex(gray)
        if method == "Combined Restoration":
            cmb = self.lp_params.get("Combined", {})
            return lpe.enhance_combined_pipeline(
                gray,
                wiener_length=cmb.get("wiener_length", 5),
                wiener_K=cmb.get("wiener_K", 0.08),
                unsharp_sigma=cmb.get("unsharp_sigma", 1.0),
                unsharp_amount=cmb.get("unsharp_amount", 0.8),
                clahe_clip=cmb.get("clahe_clip", 1.5),
            )
        return gray

    def _lp_apply_current(self):
        if self.lp_blur_gray is None or self.lp_sharp_gray is None:
            return
        m = self.lp_method_var.get()
        self.lp_enh_gray = self._lp_run_method(self.lp_blur_gray, m, self.lp_p1.get(), self.lp_p2.get())

        self._lp_photos.clear()
        for key, img in (("blur", self.lp_blur_gray), ("enh", self.lp_enh_gray), ("sharp", self.lp_sharp_gray)):
            ph = _np_to_photoimage(img, max_w=360, max_h=145)
            self._lp_photos.append(ph)
            self.lp_lbls[key].config(image=ph)

        base_m = mo.evaluate_all_metrics(self.lp_sharp_gray, self.lp_blur_gray)
        enh_m = mo.evaluate_all_metrics(self.lp_sharp_gray, self.lp_enh_gray)
        d_psnr = enh_m["PSNR"] - base_m["PSNR"]
        d_ssim = enh_m["SSIM"] - base_m["SSIM"]
        d_mse = enh_m["MSE"] - base_m["MSE"]

        self.lp_metrics_lbl.config(
            text=(
                f"Baseline -> PSNR: {base_m['PSNR']:.2f} dB | SSIM: {base_m['SSIM']:.4f} | MSE: {base_m['MSE']:.1f}\n"
                f"Enhanced -> PSNR: {enh_m['PSNR']:.2f} dB ({d_psnr:+.2f}) | SSIM: {enh_m['SSIM']:.4f} ({d_ssim:+.4f}) | "
                f"MSE: {enh_m['MSE']:.1f} ({d_mse:+.1f}) | EdgeSim: {enh_m['EdgeSim']:.3f}"
            )
        )

        # Overlay intensity histograms
        self.lp_ax.clear()
        for img, lbl, col in [
            (self.lp_blur_gray, "Blurred", "#e53e3e"),
            (self.lp_enh_gray, f"Enhanced ({m})", "#2f855a"),
            (self.lp_sharp_gray, "Sharp GT", "#2b6cb0"),
        ]:
            h = np.bincount(img.ravel(), minlength=256)
            self.lp_ax.plot(h, label=lbl, color=col, lw=1.3)
        self.lp_ax.set_title("Grayscale Intensity Distributions (Blurred vs Enhanced vs Sharp GT)", fontsize=9)
        self.lp_ax.set_xlim(0, 255)
        self.lp_ax.legend(fontsize=7.5)
        self.lp_ax.grid(True, linestyle="--", alpha=0.35)
        self.lp_fig.tight_layout()
        self.lp_canvas.draw_idle()

    def _lp_run_ocr(self):
        if self.lp_blur_gray is None or self.lp_enh_gray is None or self.lp_sharp_gray is None:
            return
        self.lp_ocr_lbl.config(text="Running Tesseract-OCR...")
        self.update_idletasks()
        b_txt = mo.recognize_plate_ocr(self.lp_blur_gray)
        e_txt = mo.recognize_plate_ocr(self.lp_enh_gray)
        s_txt = mo.recognize_plate_ocr(self.lp_sharp_gray)
        self.lp_ocr_lbl.config(text=f"OCR -> Blurred: '{b_txt}' | Enhanced: '{e_txt}' | Sharp GT: '{s_txt}'")

    def _lp_open_compare_all(self):
        if self.lp_blur_gray is None or self.lp_sharp_gray is None:
            return
        win = tk.Toplevel(self)
        win.title("All LPBlur Enhancement Methods — Visual Comparison")
        win.geometry("1180x680")
        fig = Figure(figsize=(11.5, 6.4), dpi=100)
        methods = [
            ("Sharp Reference (GT)", self.lp_sharp_gray),
            ("Blurred Input", self.lp_blur_gray),
            ("Histogram Eq.", lpe.enhance_hist_eq(self.lp_blur_gray)),
            ("CLAHE", lpe.enhance_clahe(self.lp_blur_gray, self.lp_params["CLAHE"]["clip_limit"], tuple(self.lp_params["CLAHE"]["tile_grid_size"]))),
            ("Gamma", lpe.enhance_gamma(self.lp_blur_gray, self.lp_params["Gamma"]["gamma"], self.lp_params["Gamma"]["auto_low_light"])),
            ("Unsharp Mask", lpe.enhance_unsharp(self.lp_blur_gray, self.lp_params["Unsharp"]["sigma"], self.lp_params["Unsharp"]["amount"])),
            ("Wiener (Freq)", lpe.enhance_wiener(self.lp_blur_gray, "frequency", self.lp_params["Wiener_Freq"]["psf_type"], self.lp_params["Wiener_Freq"]["length"], 0.0, 1.0, self.lp_params["Wiener_Freq"]["K"])),
            ("Wiener (Spatial)", lpe.enhance_wiener(self.lp_blur_gray, "spatial", win_size=self.lp_params["Wiener_Spatial"]["win_size"])),
            ("Median Filter", lpe.enhance_gaussian_median(self.lp_blur_gray, "median", self.lp_params["Median"]["ksize"])),
            ("Gaussian Filter", lpe.enhance_gaussian_median(self.lp_blur_gray, "gaussian", self.lp_params["Gaussian"]["ksize"], self.lp_params["Gaussian"]["sigma"])),
            ("Retinex (MSR)", lpe.enhance_retinex(self.lp_blur_gray)),
            ("Combined", lpe.enhance_combined_pipeline(self.lp_blur_gray)),
        ]
        for idx, (title, im) in enumerate(methods, start=1):
            ax = fig.add_subplot(3, 4, idx)
            ax.imshow(im, cmap="gray", vmin=0, vmax=255)
            if idx == 1:
                ax.set_title(title, fontsize=9, fontweight="bold")
            else:
                m = mo.evaluate_all_metrics(self.lp_sharp_gray, im)
                ax.set_title(f"{title}\nPSNR={m['PSNR']:.2f} | SSIM={m['SSIM']:.3f}", fontsize=8)
            ax.axis("off")
        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        canvas.draw()

    def _load_benchmark_table(self, which: str):
        csv_map = {
            "overall": PROJECT_DIR / "results" / "performance_comparison_table.csv",
            "lighting": PROJECT_DIR / "results" / "low_vs_normal_light_comparison.csv",
            "ocr": PROJECT_DIR / "results" / "ocr_readability_comparison.csv",
        }
        path = csv_map.get(which)
        self.lp_tree.delete(*self.lp_tree.get_children())
        if not path or not path.is_file():
            self.lp_tree["columns"] = ("Info",)
            self.lp_tree.heading("Info", text="Status")
            self.lp_tree.insert("", "end", values=("Run evaluation script to populate metrics table.",))
            return
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            rows = list(reader)
        if not rows:
            return
        headers = rows[0]
        self.lp_tree["columns"] = headers
        for col in headers:
            self.lp_tree.heading(col, text=col)
            w = 155 if col == "Method" else 88
            self.lp_tree.column(col, width=w, anchor="w" if col == "Method" else "center")
        for r in rows[1:]:
            self.lp_tree.insert("", "end", values=r)

    def _lp_open_visuals_folder(self):
        vdir = PROJECT_DIR / "results" / "visual_comparisons"
        if vdir.exists():
            os.startfile(str(vdir))


def launch_gui(smoke_test: bool = False) -> None:
    app = ImageProcessingGUI()
    if smoke_test:
        app.update_idletasks()
        # Trigger one Tab 1 filter and one Tab 2 enhancement
        app._tb_apply("Smoke Test Sobel H", lambda im: st.line_detection(im, "H", "sobel"))
        app._lp_apply_current()
        app.update_idletasks()
        app.after(500, app.destroy)
    app.mainloop()


if __name__ == "__main__":
    launch_gui(smoke_test=("--smoke-test" in sys.argv))
