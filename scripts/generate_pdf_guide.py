"""Generate the Complete TA-Style, BiDi-Safe Arabic/English Defense & Code Guide PDF with Bookmarks.

Features:
1. Full 9-Chapter Section Crash Course (Foundations + Labs 1-9) taught from scratch like an Egyptian TA.
2. Deep Function-by-Function & Variable-by-Variable Tables (what each variable holds, its dtype/shape & WHY,
   what it interacts with, and how it changes) for ALL 8 Python files.
3. Context-Aware AST Line-by-Line Code Walkthrough (ZERO generic filler lines!).
4. Bulletproof Arabic RTL + English/Code LTR BiDi isolation in BOTH HTML/PDF body AND PDF Bookmarks.
5. Multi-level clickable PDF Bookmarks (`Outline`) built via `pypdf` mapped to exact page numbers.
6. Outputs directly to `Documents/Post/Project_and_GUI_Complete_Guide.pdf` and `Project_and_GUI_Complete_Guide.html`.
"""

from __future__ import annotations

import ast
import csv
import html
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from pypdf import PdfReader, PdfWriter

PROJECT_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_DIR / "scripts"
RESULTS_DIR = PROJECT_DIR / "results"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from guide_gui_and_scripts import (
    EXPANDED_DEFENSE_QA,
    GUI_AND_SCRIPTS_FILE_SPECS,
    GUI_STATE_VARS_TABLE,
)
from guide_sections_and_core import CORE_FILE_SPECS, SECTIONS_CRASH_COURSE

ALL_FILE_SPECS: dict[str, dict[str, dict]] = {}
ALL_FILE_SPECS.update(CORE_FILE_SPECS)
ALL_FILE_SPECS.update(GUI_AND_SCRIPTS_FILE_SPECS)

# Quick lookup of GUI self.<attr> explanations from GUI_STATE_VARS_TABLE
_GUI_SELF_ATTR_MAP: dict[str, tuple[str, str]] = {}
for _names, _dtype, _what, _how in GUI_STATE_VARS_TABLE:
    for _tok in _names.split("/"):
        _tok = _tok.strip()
        if _tok:
            _GUI_SELF_ATTR_MAP[_tok] = (_dtype, f"{_what} {_how}")

# =============================================================================
# 1. BULLETPROOF BIDI FORMATTERS (HTML/PDF BODY + PDF BOOKMARK OUTLINE)
# =============================================================================

_LTR_SPAN_RE = re.compile(
    r"("
    r"`[^`]+`"  # explicit backticked code/formula/English spans (always atomic!)
    r"|\b\d+(?:\.\d+)?\s*(?:x\s*\d+(?:\.\d+)?|[A-Za-z%]+(?:/[A-Za-z]+)?)\b"  # 2D, 3x3, 8-bit, 22.63 dB, 100%
    r"|\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*(?:\([^)\n]{0,60}\))?"
    r"(?:\s*(?:[=<>!+\-*/^|&]+|->)\s*[A-Za-z0-9_.\(\)\[\],\s\+\-\*/^]+)?"
    r"(?:\s+[A-Za-z][A-Za-z0-9_./:\-]*)*"
    r"|\[\s*-?\d+(?:\.\d+)?\s*[,.\s]+\s*-?\d+(?:\.\d+)?\s*\]"  # intervals like [0, 255]
    r"|\(\s*[A-Za-z0-9_,\s+\-*/.]+\s*\)"  # tuples like (H, W, 3)
    r"|--[a-zA-Z0-9\-]+"  # CLI flags like --smoke-test
    r")"
)

_BOLD_RE = re.compile(r"\*\*([^*]+)\*\*")
_BMK_LTR_RE = re.compile(r"([A-Za-z0-9_./:+\-*()[\]]+(?:\s+[A-Za-z0-9_./:+\-*()[\]]+)*)")


def _format_bidi_plain(text: str) -> str:
    """Isolate every LTR technical span in `<bdi class='en' dir='ltr'>...</bdi>`."""
    if not text:
        return ""
    out: list[str] = []
    last = 0
    for m in _LTR_SPAN_RE.finditer(text):
        start, end = m.span()
        token = m.group(0)
        if not token.strip():
            continue
        if start > last:
            out.append(html.escape(text[last:start]))
        clean_tok = token[1:-1] if (token.startswith("`") and token.endswith("`")) else token
        out.append(f'<bdi class="en" dir="ltr">{html.escape(clean_tok)}</bdi>')
        last = end
    if last < len(text):
        out.append(html.escape(text[last:]))
    return "".join(out)


def format_bidi_ar(text: str) -> str:
    """Safely format mixed Arabic + English + **bold** + `code` text for RTL Chromium PDF."""
    if not text:
        return ""
    out: list[str] = []
    last = 0
    for m in _BOLD_RE.finditer(text):
        s, e = m.span()
        if s > last:
            out.append(_format_bidi_plain(text[last:s]))
        out.append(f"<strong>{_format_bidi_plain(m.group(1))}</strong>")
        last = e
    if last < len(text):
        out.append(_format_bidi_plain(text[last:]))
    return "".join(out)


def format_bookmark_bidi(title: str) -> str:
    """Return clean plain-text bookmark title with ZERO invisible BiDi control characters."""
    return title.replace("`", "").strip()


# =============================================================================
# 2. BOOKMARK REGISTRY (EMBEDDED INVISIBLE MARKERS -> EXACT PDF PAGES)
# =============================================================================

class BookmarkRegistry:
    """Tracks hierarchical bookmarks and emits background-matched markers for exact page lookup."""

    def __init__(self) -> None:
        self.items: list[dict] = []  # {id, title, parent_id}
        self._counter = 0

    def register(self, title: str, parent_id: str | None = None, bg_hex: str = "#ffffff") -> tuple[str, str]:
        self._counter += 1
        bmk_id = f"BMK_{self._counter:04d}"
        self.items.append({"id": bmk_id, "title": title, "parent_id": parent_id})
        marker_html = f'<span class="bmk" style="color:{bg_hex};">{bmk_id}</span>'
        return bmk_id, marker_html


# =============================================================================
# 3. RESERVED WORDS & LIBRARIES DICTIONARY
# =============================================================================

KEYWORDS_DICT = [
    ("from ... import ...", "استيراد دالة أو موديول معين من ملف أو مكتبة تانية (مثال: `from src import section_tasks`)."),
    ("import ... as ...", "استيراد مكتبة كاملة مع إعطائها اسم مختصر سهل (زي `import numpy as np`)."),
    ("def", "كلمة محجوزة لتعريف دالة (`Function`) جديدة بتاخد مدخلات (`Parameters`) وترجع ناتج."),
    ("return", "بتنهي تنفيذ الدالة وترجّع القيمة الناتجة للمكان اللي نادى الدالة."),
    ("class", "كلمة محجوزة لتعريف كلاس (`Class`) بيجمع بيانات (`Attributes`) ودوال (`Methods`) في كيان واحد زي نافذة الـ `GUI`."),
    ("if / elif / else", "جُمل شرطية لتنفيذ كود معين لو الشرط `True`، وإلا ينفذ الشرط البديل أو الافتراضي."),
    ("for ... in ...", "حلقة تكرار (`Loop`) بتلف على كل عنصر في قائمة أو مدى أرقام (زي اللف على 3 قنوات `RGB` أو 500 صورة)."),
    ("while", "حلقة تكرار بتفضل شغالة طالما الشرط بتاعها `True`."),
    ("break / continue", "كلمة `break` بتوقف الـ `Loop` فوراً وتخرج منها؛ وكلمة `continue` بتتخطى اللفة الحالية وتروح للفة اللي بعدها."),
    ("try / except / finally", "معالجة الأخطاء: جرب الكود في `try`، لو حصل خطأ امسكه في `except` بدل ما البرنامج يقع، و`finally` بتتنفذ في كل الأحوال."),
    ("raise", "بترمي خطأ (`Exception`) مقصود لو المستخدم بعت مدخلات غير صالحة (زي أبعاد صورة غلط)."),
    ("with ... as ...", "مدير موارد (`Context Manager`) بيفتح ملف ويقفله تلقائياً بأمان حتى لو حصل خطأ."),
    ("lambda", "دالة صغيرة سريعة في سطر واحد من غير اسم؛ بنستخدمها لربط زراير الـ `GUI` بدوال المعالجة مع تمرير الـ `Parameters` وقت الضغط فقط."),
    ("assert", "بتتأكد إن شرط معين `True` (مثلاً مفيش تداخل بين صور `tuning` وصور `test`)، ولو `False` بتوقف الكود فوراً."),
    ("and / or / not", "عوامل منطقية للربط بين الشروط (و / أو / نفي)."),
    ("is / is not / None", "قيمة `None` معناها المتغير فاضي بدون قيمة، و`is` بتفحص هل المتغير بيساوي `None` فعلياً."),
    ("True / False", "القيم المنطقية (`Boolean`: صح أو غلط)."),
    ("pass", "كلمة محجوزة معناها تجاهل بدون تنفيذ شيء (بتتحط مكان بلوك فاضي عشان بايثون ميديش `SyntaxError`)."),
    ("-> (Type Hint)", "بتوضح نوع القيمة اللي الدالة هترجعها (مثلاً `-> np.ndarray` يعني بترجع مصفوفة صورة)."),
    ("[:, :, 0] (Slicing)", "تقطيع المصفوفة في `NumPy`: كل الصفوف، كل الأعمدة، والقناة رقم `0` (اللون الأحمر `R`)."),
]

CORE_APIS_DICT = [
    ("np.asarray / .astype(np.float64)", "تحويل الصورة لمصفوفة `NumPy` وتغيير نوعها لـ `float64` عشان الحسابات متعملش `Overflow` في `uint8`."),
    ("np.clip(arr, 0, 255)", "تثبيت القيم داخل النطاق `[0, 255]`: أي رقم سالب يبقى `0`، وأي رقم أكبر من `255` يبقى `255`."),
    ("np.rint(arr)", "تقريب الأرقام العشرية لأقرب رقم صحيح قبل التحويل لـ `uint8`."),
    ("np.pad(arr, pad_width, mode=...)", "إضافة إطار (`Padding`) حول حدود الصورة: أصفار `constant`، تكرار الحافة `edge`، انعكاس `reflect`، أو التفاف `wrap`."),
    ("sliding_window_view(padded, (k, k))", "توليد كل النوافذ المحلية `(k, k)` حول كل بكسل دفعة واحدة بسرعة خارقة بدل 4 حلقات `for` بطيئة."),
    ("np.einsum('ijkl,kl->ij', win, mask)", "ضرب كل نافذة محلية في الماسك وجمع النواتج (`2D Correlation`) في خطوة `Vectorized` سريعة جداً."),
    ("np.bincount(ch.ravel(), minlength=256)", "حساب الهيستوجرام: بتعد كام بكسل واخد كل قيمة شدة لون من `0` لـ `255`."),
    ("np.cumsum(pdf)", "حساب التوزيع التراكمي `CDF` المطلوب في `Histogram Equalization`."),
    ("np.fft.fft2 / fftshift / ifft2 / ifftshift", "التحويل لمجال التردد (`2D FFT`)، نقل التردد الصفري للمركز، ثم التحويل العكسي (`IFFT`) للرجوع لصورة مكانية."),
    ("cv2.createCLAHE(clipLimit, tileGridSize)", "تطبيق خوارزمية `CLAHE` لتحسين التباين المحلي مع قص القمم لمنع تضخيم الضوضاء."),
    ("cv2.GaussianBlur / cv2.Sobel", "تنعيم جاوسي لحساب `Unsharp Mask` و`Retinex` و`SSIM`، وحساب تدرج الحواف `Sobel` للـ `EdgeSim`."),
    ("tk.Tk / ttk.Notebook / ttk.Treeview", "النافذة الرئيسية للـ `GUI`، شريط التبويبات (`Tab 1` و`Tab 2`)، والجدول التفاعلي لنتايج الـ 500 صورة."),
    ("FigureCanvasTkAgg", "دمج رسومات `Matplotlib` (الهيستوجرامات والمقارنات) جوه نافذة `Tkinter`."),
]


# =============================================================================
# 4. CONTEXT-AWARE AST LINE-BY-LINE EXPLAINER (ZERO GENERIC FILLER!)
# =============================================================================

def _collect_docstring_lines(tree: ast.AST) -> set[int]:
    doc_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
                expr = node.body[0]
                for ln in range(expr.lineno, (expr.end_lineno or expr.lineno) + 1):
                    doc_lines.add(ln)
    return doc_lines


def _describe_rhs_expression(rhs: str) -> str:
    """Explain specifically what an assignment's right-hand side computes."""
    parts: list[str] = []
    if "sliding_window_view" in rhs:
        parts.append("استخراج كل النوافذ المحلية `(k, k)` حول كل بكسل دفعة واحدة بـ `sliding_window_view`")
    if "np.einsum" in rhs:
        parts.append("ضرب كل نافذة في الماسك وجمع النواتج (`2D Correlation`) بسرعة `Vectorized`")
    if "np.fft.fft2" in rhs or "np.fft.fftshift" in rhs:
        parts.append("تحويل الصورة لمجال التردد (`2D FFT`) وتوسيط التردد الصفري")
    if "np.fft.ifft2" in rhs or "np.fft.ifftshift" in rhs:
        parts.append("عكس الإزاحة وتطبيق `2D IFFT` وأخذ الجزء الحقيقي للرجوع للصورة المكانية")
    if "np.bincount" in rhs:
        parts.append("عدّ تكرار كل درجة لون من `0` لـ `255` لبناء الهيستوجرام")
    if "np.cumsum" in rhs:
        parts.append("حساب المجموع التراكمي (`CDF`) لاحتمالات الألوان")
    if "np.pad(" in rhs or "pad_image(" in rhs:
        parts.append("إضافة إطار (`Padding`) حول حدود الصورة لحماية البكسلات الطرفية")
    if "np.clip" in rhs or "_clip_uint8" in rhs:
        parts.append("تقريب وقص القيم داخل `[0, 255]` وتحويلها لـ `uint8`")
    if ".astype(np.float64)" in rhs:
        parts.append("تحويل الأرقام إلى `float64` لمنع الـ `Overflow` أثناء العمليات الحسابية")
    if ".astype(np.uint8)" in rhs and "_clip_uint8" not in rhs:
        parts.append("تحويل المصفوفة إلى نوع الصور القياسي `uint8` (`0..255`)")
    if "np.where(" in rhs:
        parts.append("اختيار شرطي سريع لكل بكسل دفعة واحدة بـ `np.where`")
    if "np.mean(" in rhs:
        parts.append("حساب المتوسط الحسابي")
    if "np.var(" in rhs:
        parts.append("حساب التباين (`Variance`)")
    if "np.std(" in rhs:
        parts.append("حساب الانحراف المعياري (`Std-Dev`)")
    if "np.median(" in rhs:
        parts.append("حساب الوسيط (`Median`) لكل نافذة")
    if "np.min(" in rhs:
        parts.append("استخراج أصغر قيمة (`Min`) في كل نافذة")
    if "np.max(" in rhs:
        parts.append("استخراج أكبر قيمة (`Max`) في كل نافذة")
    if "np.exp(" in rhs:
        parts.append("تطبيق الدالة الأسية `exp`")
    if "np.log" in rhs:
        parts.append("تطبيق اللوغاريتم `log`")
    if "np.sqrt(" in rhs:
        parts.append("حساب الجذر التربيعي `sqrt`")
    if "np.power(" in rhs:
        parts.append("رفع القيم للأس عبر `np.power`")
    if "np.array(" in rhs:
        parts.append("بناء مصفوفة `NumPy` رقمية")
    if "np.zeros" in rhs:
        parts.append("حجز مصفوفة أصفار في الذاكرة")
    if "np.ones" in rhs:
        parts.append("حجز مصفوفة وحايد في الذاكرة")
    if "cv2.createCLAHE" in rhs:
        parts.append("إنشاء كائن خوارزمية `CLAHE`")
    if "cv2.GaussianBlur" in rhs:
        parts.append("تطبيق التنعيم الجاوسي (`GaussianBlur`)")
    if "cv2.Sobel" in rhs:
        parts.append("حساب تدرج الحواف بفلتر `Sobel`")
    if "cv2.imread" in rhs or "Image.open" in rhs:
        parts.append("قراءة ملف الصورة من الهارد")
    if "ttk.Frame" in rhs or "tk.Frame" in rhs:
        parts.append("إنشاء إطار حاوية (`Frame`) لترتيب عناصر الواجهة")
    if "ttk.Labelframe" in rhs:
        parts.append("إنشاء صندوق بعنوان (`Labelframe`) لتجميع أدوات القسم")
    if "ttk.Button" in rhs:
        parts.append("إنشاء زرار في الواجهة وربطه بدالة التنفيذ")
    if "ttk.Combobox" in rhs:
        parts.append("إنشاء قائمة منسدلة (`Combobox`) لاختيار القيم")
    if "ttk.Spinbox" in rhs or "ttk.Entry" in rhs:
        parts.append("إنشاء خانة إدخال لتعديل البارامتر")
    if "tk.IntVar" in rhs or "tk.DoubleVar" in rhs or "tk.StringVar" in rhs or "tk.BooleanVar" in rhs:
        parts.append("إنشاء متغير `Tkinter` تفاعلي مربوط بخانة في الواجهة")
    if "ttk.Label" in rhs or "tk.Label" in rhs:
        parts.append("إنشاء عنصر نص أو كارت عرض صورة (`Label`)")
    if "ttk.Treeview" in rhs:
        parts.append("إنشاء جدول البيانات التفاعلي (`Treeview`)")
    if "Figure(" in rhs or "add_subplot" in rhs or "FigureCanvasTkAgg" in rhs:
        parts.append("تجهيز لوحة رسم `Matplotlib` ودمجها داخل `Tkinter`")
    if "subprocess.run" in rhs:
        parts.append("تشغيل برنامج خارجي (`Tesseract-OCR` أو `Chrome`) والتقاط ناتجه")
    if "json.loads" in rhs:
        parts.append("قراءة وتحليل ملف `JSON` إلى قاموس بايثون")
    if "filedialog." in rhs:
        parts.append("فتح نافذة اختيار/حفظ ملف في نظام ويندوز")
    if "rng." in rhs:
        parts.append("توليد أرقام عشوائية للتوزيع الإحصائي للضوضاء")
    return "، و".join(parts)


def explain_line_with_context(
    lineno: int,
    raw: str,
    enclosing_fn: str | None,
    fn_vars: dict[str, tuple[str, str]],
    mod_vars: dict[str, tuple[str, str]],
    doc_lines: set[int],
    rel_path: str,
) -> str:
    """Produce a specific, rich TA-style explanation for every single non-empty Python line."""
    s = raw.strip()
    if not s:
        return ""

    # 1. Multi-line or single-line docstrings
    if lineno in doc_lines:
        clean_doc = s.strip('"""').strip("'''").strip()
        if not clean_doc:
            return format_bidi_ar("بداية/نهاية نص التوثيق (`Docstring`) الذي يشرح وظيفة الملف أو الدالة.")
        return format_bidi_ar(f"توثيق (`Docstring`): يشرح — `{clean_doc[:115]}`.")

    # 2. Comments
    if s.startswith("#"):
        if set(s) <= {"#", "=", "-", " "}:
            return "فاصل تنظيمي لتقسيم أقسام الملف بصرياً."
        return format_bidi_ar(f"تعليق توضيحي (`Comment`): {s.lstrip('# ').strip()}")

    # 3. Imports
    if s.startswith("from __future__ import annotations"):
        return format_bidi_ar("استيراد ميزة `Type Hints` الحديثة في بايثون `3.10` لكتابة أنواع زي `float | None` و`tuple[int, int]`.")
    if s.startswith("from ") and " import " in s:
        parts = s.split(" import ", 1)
        mod = parts[0].replace("from ", "").strip()
        imp = parts[1].strip().rstrip("(")
        return format_bidi_ar(f"كلمة محجوزة `from`/`import`: استيراد `{imp or 'مجموعة دوال'}` من الموديول `{mod}` لاستخدامها في هذا الملف.")
    if s.startswith("import "):
        lib = s.replace("import ", "").strip()
        return format_bidi_ar(f"كلمة محجوزة `import`: استيراد المكتبة `{lib}`.")

    # 4. Class / Function definitions
    if s.startswith("class "):
        cname = s.split("class ", 1)[1].split("(")[0].split(":")[0].strip()
        parent = s.split("(", 1)[1].split(")")[0].strip() if "(" in s else "object"
        return format_bidi_ar(f"كلمة محجوزة `class`: تعريف الكلاس `{cname}` الذي يرث من `{parent}` لتجميع بياناته ودواله.")
    if s.startswith("def "):
        fname = s.split("def ", 1)[1].split("(")[0].strip()
        spec = ALL_FILE_SPECS.get(rel_path, {}).get(fname, {})
        what = spec.get("what_it_does", "دالة مساعدة داخل الكلاس/الملف.")
        return format_bidi_ar(f"كلمة محجوزة `def`: تعريف الدالة `{fname}` — {what}")

    # 5. Control flow & keywords
    if s.startswith("if __name__"):
        return format_bidi_ar("نقطة التشغيل الرئيسية (`if __name__ == '__main__'`): تتأكد إن الملف شغال مباشرة مش مستورد قبل تنفيذ البرنامج.")
    if s.startswith("return "):
        expr = s[7:].strip()
        rhs_note = _describe_rhs_expression(expr)
        extra = f" ({rhs_note})" if rhs_note else ""
        return format_bidi_ar(f"كلمة محجوزة `return`: إنهاء الدالة وإرجاع القيمة `{expr}`{extra}.")
    if s == "return":
        return format_bidi_ar("كلمة محجوزة `return`: إيقاف تنفيذ الدالة فوراً والرجوع بدون قيمة (`None`) لعدم توفر شرط التشغيل.")
    if s.startswith("if "):
        cond = s[3:].rstrip(":").strip()
        return format_bidi_ar(f"كلمة محجوزة `if`: فحص الشرط `{cond}` — لو تحقق (`True`) ينفذ الكود اللي تحته.")
    if s.startswith("elif "):
        cond = s[5:].rstrip(":").strip()
        return format_bidi_ar(f"كلمة محجوزة `elif`: شرط بديل `{cond}` يتفحص فقط لو الشروط السابقة كانت `False`.")
    if s.startswith("else:"):
        return format_bidi_ar("كلمة محجوزة `else`: المسار الافتراضي لو كل الشروط السابقة متحققتش.")
    if s.startswith("for ") and " in " in s:
        body = s[4:].rstrip(":").strip()
        lvar = body.split(" in ", 1)[0].strip()
        src_iter = body.split(" in ", 1)[1].strip()
        vinfo = fn_vars.get(lvar)
        v_extra = f" (حيث `{lvar}` نوعه {vinfo[0]}: {vinfo[1]})" if vinfo else ""
        return format_bidi_ar(f"كلمة محجوزة `for`/`in`: حلقة تكرار بتلف بالمتغير `{lvar}` على `{src_iter}`{v_extra}.")
    if s.startswith("while "):
        return format_bidi_ar(f"كلمة محجوزة `while`: حلقة تكرار بتفضل شغالة طالما الشرط `{s[6:].rstrip(':')}` متحقق.")
    if s == "break":
        return format_bidi_ar("كلمة محجوزة `break`: كسر حلقة التكرار والخروج منها فوراً لأن المهمة اكتملت.")
    if s == "continue":
        return format_bidi_ar("كلمة محجوزة `continue`: تخطي باقي السطور في اللفة الحالية والانتقال للعنصر التالي.")
    if s.startswith("try:"):
        return format_bidi_ar("كلمة محجوزة `try`: بداية بلوك محمي لتجربة كود ممكن يحصل فيه خطأ بدون ما البرنامج يقع.")
    if s.startswith("except"):
        return format_bidi_ar(f"كلمة محجوزة `except`: التقاط أي خطأ (`{s.rstrip(':')}`) ومعالجته بأمان.")
    if s.startswith("finally:"):
        return format_bidi_ar("كلمة محجوزة `finally`: كود بيتنفذ في كل الأحوال (سواء نجح `try` أو فشل) لتنظيف الملفات المؤقتة.")
    if s.startswith("raise "):
        return format_bidi_ar(f"كلمة محجوزة `raise`: إيقاف التنفيذ وإظهار رسالة خطأ واضحة `{s[6:]}` عند إدخال قيمة غير صالحة.")
    if s.startswith("with "):
        return format_bidi_ar(f"كلمة محجوزة `with`: فتح المورد `{s[5:].rstrip(':')}` وإغلاقه تلقائياً بمجرد انتهاء البلوك.")
    if s.startswith("assert "):
        return format_bidi_ar(f"كلمة محجوزة `assert`: فحص إجباري للشرط `{s[7:]}` — لو فشل يوقف التنفيذ فوراً.")
    if s == "pass":
        return format_bidi_ar("كلمة محجوزة `pass`: تجاهل بدون إجراء (عشان نحافظ على بنية بايثون السليمة).")

    # 6. Multi-line `def` parameter lines (e.g. `clip_limit: float = 2.0,`)
    pm = re.match(r"^([a-zA-Z_][a-zA-Z0-9_]*)\s*:\s*([^=,]+?)(?:\s*=\s*(.+?))?,?$", s)
    if pm and not s.startswith("self."):
        pname, ptype, pdef = pm.group(1), pm.group(2).strip(), (pm.group(3) or "").strip()
        vinfo = fn_vars.get(pname)
        if vinfo:
            def_txt = f" بقيمة افتراضية `{pdef}`" if pdef else ""
            return format_bidi_ar(f"معامل الدالة (`Parameter`) `{pname}` من النوع `{ptype}`{def_txt}: {vinfo[1]}")
        def_txt = f" وقيمته الافتراضية `{pdef}`" if pdef else ""
        return format_bidi_ar(f"معامل (`Parameter`) باسم `{pname}` نوعه `{ptype}`{def_txt} يُمرّر عند استدعاء الدالة `{enclosing_fn or ''}`.")

    # 7. Assignments (`lhs = rhs`, `lhs += rhs`, `lhs /= rhs`, `lhs: type = rhs`)
    am = re.match(r"^([A-Za-z_][A-Za-z0-9_.,\s\[\]]*?)\s*(?::\s*[^=]+)?\s*(\+=|-=|\*=|/=|=)\s*(.+)$", s)
    if am and not s.startswith(("(", "[", "{", "\"", "'")) and "==" not in s.split("=")[0]:
        lhs = am.group(1).strip()
        op = am.group(2)
        rhs = am.group(3).strip()
        rhs_desc = _describe_rhs_expression(rhs)

        # Look up detailed variable explanation
        var_lookup = None
        base_lhs = lhs.split("[", 1)[0].strip()
        if base_lhs in fn_vars:
            var_lookup = fn_vars[base_lhs]
        elif base_lhs in mod_vars:
            var_lookup = mod_vars[base_lhs]
        elif base_lhs in _GUI_SELF_ATTR_MAP:
            var_lookup = _GUI_SELF_ATTR_MAP[base_lhs]
        elif "," in lhs:
            first_v = lhs.split(",")[0].strip()
            var_lookup = fn_vars.get(first_v)

        op_word = "تحديث تراكمي لـ" if op in ("+=", "-=", "*=", "/=") else "حساب وتخزين"
        if var_lookup:
            vtype, vdesc = var_lookup
            rhs_part = f" عبر {rhs_desc}" if rhs_desc else f" من التعبير `{rhs[:75]}`"
            return format_bidi_ar(f"{op_word} المتغير `{lhs}` (النوع: {vtype}){rhs_part} — {vdesc}")
        if rhs_desc:
            return format_bidi_ar(f"{op_word} المتغير `{lhs}` عبر {rhs_desc} (`{rhs[:70]}`).")
        return format_bidi_ar(f"{op_word} المتغير `{lhs}` بقيمة التعبير `{rhs[:85]}`.")

    # 8. Specific continuation / structural lines (NO generic filler!)
    if s in (")", "]", "}", "):", "),", "],", "},", "]),", ")):"):
        return format_bidi_ar(f"إغلاق قوس البلوك/المصفوفة/الاستدعاء `{s}`.")
    if s.startswith(") -> "):
        rtype = s.split("-> ", 1)[1].rstrip(":").strip()
        return format_bidi_ar(f"نهاية معاملات الدالة `{enclosing_fn or ''}` مع تحديد نوع القيمة المرجعة (`Return Type Hint`): `{rtype}`.")
    if re.match(r'^"[^"]+"\s*:\s*', s) or re.match(r"^'[^']+'\s*:\s*", s):
        k_part = s.split(":", 1)[0].strip()
        v_part = s.split(":", 1)[1].strip().rstrip(",")
        return format_bidi_ar(f"عنصر في القاموس (`Dict Entry`): المفتاح `{k_part}` يرتبط بالقيمة `{v_part[:75]}`.")
    if re.match(r'^\("[^"]+"\s*,', s) or re.match(r"^\('[^']+'\s*,", s):
        return format_bidi_ar(f"عنصر `Tuple` في القائمة يربط التسمية بالبيانات/الدالة المقابلة: `{s[:85]}`.")
    if re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*=", s):
        kw_name, kw_val = s.split("=", 1)
        kw_map = {
            "text": "النص الظاهر للمستخدم على عنصر الواجهة",
            "style": "نمط التنسيق والألوان المطبّق من `ttk.Style`",
            "command": "دالة التنفيذ المربوطة بالزرار وقت الضغط",
            "textvariable": "ربط الخانة بمتغير `Tkinter` التفاعلي للقراءة والكتابة المباشرة",
            "variable": "ربط مربع الاختيار بمتغير `BooleanVar`",
            "values": "قائمة الخيارات المعروضة داخل القائمة المنسدلة `Combobox`",
            "width": "تحديد عرض العنصر بالواجهة",
            "font": "تحديد نوع وحجم وسمك الخط",
            "foreground": "تحديد لون النص",
            "background": "تحديد لون الخلفية",
            "padding": "المسافة الداخلية حول محتوى العنصر",
            "borderType": "نوع معالجة حواف الصورة (`Padding`) أثناء الفلتر",
            "sigmaX": "قيمة الانحراف المعياري الأفقي `sigma` للفلتر الجاوسي",
            "ksize": "مقاس نافذة الفلتر",
            "dpi": "دقة الرسم بالبكسل لكل بوصة (`DPI`)",
            "fontsize": "حجم خط عنوان أو محاور الرسم",
        }
        hint = kw_map.get(kw_name.strip(), f"تمرير المعامل المسمّى `{kw_name.strip()}`")
        return format_bidi_ar(f"ضبط الخاصية `{kw_name.strip()}`: {hint} بالقيمة `{kw_val.strip().rstrip(',')[:70]}`.")
    if ".pack(" in s:
        return format_bidi_ar(f"تثبيت وترتيب عنصر الواجهة داخل الإطار الأب بـ `.pack(...)` (`{s[:70]}`).")
    if ".bind(" in s or ".bind_all(" in s:
        return format_bidi_ar(f"ربط حدث مستخدم (مثل اختيار قائمة أو عجلة الماوس) بدالة استجابة: `{s[:80]}`.")
    if ".config(" in s or ".configure(" in s:
        return format_bidi_ar(f"تحديث خصائص عنصر الواجهة أو النص/الصورة المعروضة ديناميكياً: `{s[:80]}`.")
    if ".imshow(" in s or ".plot(" in s or ".barh(" in s or ".fill_between(" in s or ".hist(" in s or ".scatter(" in s or ".boxplot(" in s:
        return format_bidi_ar(f"رسم البيانات أو الصورة على محور `Matplotlib`: `{s[:80]}`.")
    if ".set_title(" in s or ".set_xlabel(" in s or ".set_ylabel(" in s or ".set_xlim(" in s or ".grid(" in s or ".legend(" in s or ".axis(" in s:
        return format_bidi_ar(f"تنسيق عناوين ومحاور وشبكة الرسم البياني في `Matplotlib`: `{s[:80]}`.")
    if "ttk.Button(" in s or "ttk.Label(" in s or "ttk.Spinbox(" in s or "ttk.Entry(" in s or "ttk.Checkbutton(" in s:
        return format_bidi_ar(f"إنشاء وتثبيت عنصر تحكم في الواجهة (`{s.split('(', 1)[0]}`) وربطه بالمتغيرات/الدوال المقابلة.")
    if "messagebox." in s:
        return format_bidi_ar(f"عرض رسالة تنبيه/خطأ منبثقة للمستخدم في الـ `GUI`: `{s[:80]}`.")
    if "print(" in s:
        return format_bidi_ar(f"طباعة رسالة متابعة أو نتيجة في الكونسول: `{s[:80]}`.")
    if "plt." in s:
        return format_bidi_ar(f"استدعاء دالة من `matplotlib.pyplot` لحفظ/تنسيق/إغلاق الرسم: `{s[:80]}`.")
    if "style.configure(" in s or "style.map(" in s:
        return format_bidi_ar(f"تعريف ألوان وخطوط نمط واجهة `ttk`: `{s[:80]}`.")
    if ".append(" in s or ".extend(" in s or ".clear(" in s or ".insert(" in s or ".delete(" in s:
        return format_bidi_ar(f"تحديث محتوى القائمة أو جدول العرض عبر `{s[:80]}`.")
    if "shutil." in s or ".mkdir(" in s or ".write_text(" in s or "prs.save(" in s or "writer." in s:
        return format_bidi_ar(f"عملية ملفات (إنشاء مجلد أو نسخ أو كتابة ملف ناتج على الهارد): `{s[:80]}`.")

    # Final rich fallback referencing the exact expression
    rhs_desc = _describe_rhs_expression(s)
    if rhs_desc:
        return format_bidi_ar(f"تنفيذ خطوة ضمن `{enclosing_fn or rel_path}`: {rhs_desc} (`{s[:70]}`).")
    return format_bidi_ar(f"استدعاء/قيمة ضمن `{enclosing_fn or rel_path}`: `{s[:90]}`.")


# =============================================================================
# 5. HTML BUILDERS FOR TABLES, SECTIONS, FUNCTION DEEP-DIVES & LINE WALKTHROUGHS
# =============================================================================

def read_csv_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_ltr_data_table(rows: list[dict]) -> str:
    if not rows:
        return "<p>لا توجد بيانات متاحة حالياً.</p>"
    cols = list(rows[0].keys())
    ths = "".join(f"<th class='ltr-th'>{html.escape(c)}</th>" for c in cols)
    trs = []
    for r in rows:
        tds = "".join(f"<td class='ltr-td'>{html.escape(str(r[c]))}</td>" for c in cols)
        trs.append(f"<tr>{tds}</tr>")
    return f"<table dir='ltr'><thead><tr>{ths}</tr></thead><tbody>{''.join(trs)}</tbody></table>"


def build_sections_crash_course_html(bmk: BookmarkRegistry, parent_id: str) -> str:
    blocks = []
    for ch in SECTIONS_CRASH_COURSE:
        _, mkr = bmk.register(ch["bookmark"], parent_id=parent_id, bg_hex="#f8fafc")
        pts = "".join(f"<li>{format_bidi_ar(p)}</li>" for p in ch["points"])
        blocks.append(
            f"<div class='lesson-card'>"
            f"<h3>{format_bidi_ar(ch['title'])}{mkr}</h3>"
            f"<p class='lesson-sum'>{format_bidi_ar(ch['summary'])}</p>"
            f"<ul>{pts}</ul>"
            f"<div class='ex-box'><strong>💡 مثال رقمي للتوضيح:</strong> {format_bidi_ar(ch['example'])}</div>"
            f"<div class='link-line'><strong>🔗 مكانه في الكود والـ GUI:</strong> {format_bidi_ar(ch['code_link'])}</div>"
            f"</div>"
        )
    return "".join(blocks)


def build_gui_map_table() -> str:
    def get_line_map(p: Path) -> dict[str, int]:
        tree = ast.parse(p.read_text(encoding="utf-8"))
        return {
            n.name: n.lineno
            for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }

    gm = get_line_map(PROJECT_DIR / "src" / "gui_app.py")
    sm = get_line_map(PROJECT_DIR / "src" / "section_tasks.py")
    lm = get_line_map(PROJECT_DIR / "src" / "lpblur_enhancement.py")
    mm = get_line_map(PROJECT_DIR / "src" / "metrics_and_ocr.py")

    rows = [
        ("Tab 1 — شريط الأدوات العلوي", "`Load Image` / `Quick Sample` / `Chain Mode` / `Reset` / `Save Output`",
         "تحميل أي صورة (`RGB`/`Gray`/`Binary`)، أو تجربة عينات جاهزة، أو تفعيل `Chain Mode` لتطبيق فلتر فوق فلتر، أو حفظ النتيجة.",
         f"`gui_app.py` (`L{gm.get('_tb_load_file','?')}`, `L{gm.get('_tb_reset','?')}`, `L{gm.get('_tb_save_output','?')}`)",
         "`PIL.Image.open` / `_tb_refresh_views`"),
        ("Tab 1 — `1. Conversion`", "`RGB -> Gray` / `Gray -> Binary` / `RGB -> Binary` (`manual`, `otsu`, `adaptive`)",
         "تحويل الصورة بين الأنظمة اللونية بـ 6 طرق رمادية و3 طرق ثنائية.",
         f"`gui_app.py` (`_populate_toolbox_controls` `L{gm.get('_populate_toolbox_controls','?')}`)",
         f"`section_tasks.py`: `rgb2gray` (`L{sm.get('rgb2gray','?')}`), `gray2binary` (`L{sm.get('gray2binary','?')}`), `rgb2binary` (`L{sm.get('rgb2binary','?')}`)"),
        ("Tab 1 — `2. Point Processing`", "`Brightness`, `Negative`, `LOG`, `Inverse Log`, `Gamma`, `Power`, `Root`",
         "العمليات النقطية السبع على `Gray` و`RGB` و`Binary`.",
         f"`gui_app.py` (`_tb_apply` `L{gm.get('_tb_apply','?')}`)",
         f"`section_tasks.py`: `brightness` (`L{sm.get('brightness','?')}`) .. `root_transform` (`L{sm.get('root_transform','?')}`)"),
        ("Tab 1 — `3. Histogram`", "`Stretch` (`Min`/`Max`) & `Equalize` + رسم الهيستوجرام المباشر",
         "شدّ التباين خطياً ومعادلة الهيستوجرام بالـ `CDF` مع تحديث الرسم البياني قبل وبعد.",
         f"`gui_app.py` (`_plot_hist_on_ax` `L{gm.get('_plot_hist_on_ax','?')}`)",
         f"`section_tasks.py`: `compute_histogram` (`L{sm.get('compute_histogram','?')}`), `contrast_stretching` (`L{sm.get('contrast_stretching','?')}`), `histogram_equalization` (`L{sm.get('histogram_equalization','?')}`)"),
        ("Tab 1 — `4. Linear Filtering`", "`Padding`, `Correlate (3x3)`, `Mean`, `Weight`, `Point Detect/Sharp`, `Line Detect (Sobel/Robert)`, `Line Sharp`",
         "كل الفلاتر الخطية المكانية بالماسك بما فيها ماسك `3x3` مخصص وكشف الخطوط الأربعة بـ `Sobel` و`Robert`.",
         f"`gui_app.py` (`_tb_apply_custom_corr` `L{gm.get('_tb_apply_custom_corr','?')}`)",
         f"`section_tasks.py`: `pad_image` (`L{sm.get('pad_image','?')}`), `correlation` (`L{sm.get('correlation','?')}`), `line_detection` (`L{sm.get('line_detection','?')}`), `line_sharpening` (`L{sm.get('line_sharpening','?')}`)"),
        ("Tab 1 — `5. Non-linear Filtering`", "`Min`, `Max`, `Median`, `MidPoint` (`ksize` 3 / 5 / 7)",
         "فلاتر الترتيب غير الخطية لإزالة الضوضاء والحفاظ على الحواف على `Gray` و`RGB`.",
         f"`gui_app.py` (`_tb_apply` `L{gm.get('_tb_apply','?')}`)",
         f"`section_tasks.py`: `min_filter` (`L{sm.get('min_filter','?')}`) .. `midpoint_filter` (`L{sm.get('midpoint_filter','?')}`)"),
        ("Tab 1 — `6 & 7. Frequency Domain`", "`FFT`, `IFFT`, `Ideal LP/HP`, `Butter LP/HP (D0, n)`, `Gauss LP/HP`",
         "عرض طيف التردد ثنائي الأبعاد، استرجاع الصورة بـ `IFFT`، وتطبيق الفلاتر الستة في مجال التردد.",
         f"`gui_app.py` (`_tb_apply_fft` `L{gm.get('_tb_apply_fft','?')}`, `_tb_apply_ifft` `L{gm.get('_tb_apply_ifft','?')}`)",
         f"`section_tasks.py`: `fourier_transform` (`L{sm.get('fourier_transform','?')}`) .. `gaussian_high_pass_filter` (`L{sm.get('gaussian_high_pass_filter','?')}`)"),
        ("Tab 1 — `8. Noise (Add & Remove)`", "`Salt & Pepper`, `Uniform`, `Gaussian`, `Rayleigh`, `Exponential`, `Gamma` + زراير `Add` و `Remove`",
         "إضافة أي نوع من الضوضاء الستة ببارامتراتها وإزالتها مباشرة بزر `Remove Noise`.",
         f"`gui_app.py` (`_tb_apply_noise` `L{gm.get('_tb_apply_noise','?')}`)",
         f"`section_tasks.py`: `salt_and_pepper_noise` (`L{sm.get('salt_and_pepper_noise','?')}`) .. `gamma_noise` (`L{sm.get('gamma_noise','?')}`)"),
        ("Tab 1 — `9. Noise Removal Filters`", "`Geometric`, `Harmonic`, `Contraharmonic (Q)`, `Adaptive (Wiener & Median)`",
         "تطبيق فلاتر إزالة الضوضاء المتقدمة على الصور الملونة والرمادية.",
         f"`gui_app.py` (`_tb_apply` `L{gm.get('_tb_apply','?')}`)",
         f"`section_tasks.py`: `geometric_mean_filter` (`L{sm.get('geometric_mean_filter','?')}`) .. `adaptive_filter` (`L{sm.get('adaptive_filter','?')}`)"),
        ("Tab 2 — متصفح لوحات `LPBlur`", "`< Prev` / `Dropdown (500 Test Plates)` / `Next >`",
         "تصفح الـ 500 صورة اختبار حقيقية وتحويل الزوج (`Blurred` + `Sharp GT`) بنفس معادلة `Grayscale Luminance`.",
         f"`gui_app.py` (`_lp_load_index` `L{gm.get('_lp_load_index','?')}`, `_lp_step` `L{gm.get('_lp_step','?')}`)",
         f"`lpblur_enhancement.py`: `to_grayscale_luminance` (`L{lm.get('to_grayscale_luminance','?')}`)"),
        ("Tab 2 — طرق التحسين + `Compare All`", "`Enhancement Dropdown` + `Param1`/`Param2` + `Apply` + `Compare All Methods`",
         "تجربة أي طريقة من الـ 10 طرق أو فتح شاشة مقارنة تعرض كل الطرق جنب بعض على نفس اللوحة.",
         f"`gui_app.py` (`_lp_apply_current` `L{gm.get('_lp_apply_current','?')}`, `_lp_open_compare_all` `L{gm.get('_lp_open_compare_all','?')}`)",
         f"`lpblur_enhancement.py`: `enhance_hist_eq` (`L{lm.get('enhance_hist_eq','?')}`) .. `enhance_combined_pipeline` (`L{lm.get('enhance_combined_pipeline','?')}`)"),
        ("Tab 2 — المقاييس المباشرة والـ `OCR`", "`Live Metrics Card` (`PSNR`/`SSIM`/`MSE`/`EdgeSim`) + `Run OCR Check`",
         "عرض الفرق المباشر بين `Blurred` و`Enhanced` مقابل `Sharp GT`، وتشغيل `Tesseract-OCR` لقراءة الحروف.",
         f"`gui_app.py` (`_lp_apply_current` `L{gm.get('_lp_apply_current','?')}`, `_lp_run_ocr` `L{gm.get('_lp_run_ocr','?')}`)",
         f"`metrics_and_ocr.py`: `evaluate_all_metrics` (`L{mm.get('evaluate_all_metrics','?')}`), `recognize_plate_ocr` (`L{mm.get('recognize_plate_ocr','?')}`)"),
        ("Tab 2 — جدول النتايج المجمعة (500 صورة)", "`Overall Table` / `Low vs Normal Light` / `OCR Table` / `Open Visuals Folder`",
         "عرض الجداول الإجمالية من ملفات `CSV` جوه `Treeview` تفاعلي وفتح فولدر الـ 12 مقارنة بصرية.",
         f"`gui_app.py` (`_load_benchmark_table` `L{gm.get('_load_benchmark_table','?')}`, `_lp_open_visuals_folder` `L{gm.get('_lp_open_visuals_folder','?')}`)",
         "`results/performance_comparison_table.csv`, `low_vs_normal_light_comparison.csv`, `ocr_readability_comparison.csv`"),
    ]

    trs = []
    for part, widgets, desc, handler, backend in rows:
        trs.append(
            f"<tr><td><strong>{format_bidi_ar(part)}</strong></td>"
            f"<td>{format_bidi_ar(widgets)}</td>"
            f"<td>{format_bidi_ar(desc)}</td>"
            f"<td>{format_bidi_ar(handler)}</td>"
            f"<td>{format_bidi_ar(backend)}</td></tr>"
        )
    return (
        "<table><thead><tr>"
        "<th>الجزء في الـ GUI</th><th>العناصر / الزراير</th><th>بيعمل إيه وإزاي؟</th>"
        "<th>الهاندلر في GUI</th><th>الفانكشن المرتبطة ومكانها</th>"
        "</tr></thead><tbody>" + "".join(trs) + "</tbody></table>"
    )


def build_gui_state_table_html() -> str:
    trs = []
    for name, dtype, what, how in GUI_STATE_VARS_TABLE:
        trs.append(
            f"<tr>"
            f"<td class='ltr-td'><strong>{html.escape(name)}</strong></td>"
            f"<td>{format_bidi_ar(dtype)}</td>"
            f"<td>{format_bidi_ar(what)}</td>"
            f"<td>{format_bidi_ar(how)}</td>"
            f"</tr>"
        )
    return (
        "<table><thead><tr>"
        "<th style='width:22%'>المتغير (<bdi class='en' dir='ltr'>Attribute</bdi>)</th>"
        "<th style='width:18%'>النوع والهيكل (<bdi class='en' dir='ltr'>Type</bdi>)</th>"
        "<th style='width:34%'>بيشيل إيه وليه نوعه كده؟</th>"
        "<th style='width:26%'>بيتعامل مع إيه وبيتغير إزاي؟</th>"
        "</tr></thead><tbody>" + "".join(trs) + "</tbody></table>"
    )


def extract_function_connections(tree: ast.AST) -> dict[str, tuple[list[str], list[str]]]:
    info = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            calls, assigned = set(), set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    if isinstance(sub.func, ast.Name):
                        calls.add(sub.func.id)
                    elif isinstance(sub.func, ast.Attribute):
                        calls.add(sub.func.attr)
                elif isinstance(sub, ast.Assign):
                    for t in sub.targets:
                        if isinstance(t, ast.Name):
                            assigned.add(t.id)
                        elif isinstance(t, ast.Tuple):
                            for elt in t.elts:
                                if isinstance(elt, ast.Name):
                                    assigned.add(elt.id)
            info[node.name] = (sorted(calls), sorted(assigned))
    return info


def _build_enclosing_fn_map(tree: ast.AST) -> dict[int, str]:
    line_to_fn: dict[int, str] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            for ln in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                line_to_fn[ln] = node.name
        elif isinstance(node, ast.ClassDef):
            for m in node.body:
                if isinstance(m, ast.FunctionDef):
                    for ln in range(m.lineno, (m.end_lineno or m.lineno) + 1):
                        line_to_fn[ln] = m.name
    return line_to_fn


def build_file_walkthrough_html(
    rel_path: str,
    file_title_ar: str,
    file_bmk_label: str,
    bmk: BookmarkRegistry,
    parent_bmk_id: str,
) -> str:
    full_path = PROJECT_DIR / rel_path
    src_text = full_path.read_text(encoding="utf-8")
    lines = src_text.splitlines()
    tree = ast.parse(src_text)
    conn = extract_function_connections(tree)
    doc_lines = _collect_docstring_lines(tree)
    line_to_fn = _build_enclosing_fn_map(tree)

    file_specs = ALL_FILE_SPECS.get(rel_path, {})
    mod_vars = file_specs.get("__module__", {}).get("vars", {})

    file_bmk_id, file_mkr = bmk.register(f"{rel_path} — {file_bmk_label}", parent_id=parent_bmk_id, bg_hex="#ffffff")
    fn_bmk_id, fn_mkr = bmk.register("شرح الدوال والمتغيرات بالتفصيل", parent_id=file_bmk_id, bg_hex="#ffffff")

    cards_html = []
    # Module-level constants card if present
    if mod_vars:
        vrows = "".join(
            f"<tr><td class='ltr-td'><strong>{html.escape(vn)}</strong></td>"
            f"<td>{format_bidi_ar(vt)}</td><td>{format_bidi_ar(vd)}</td></tr>"
            for vn, (vt, vd) in mod_vars.items()
        )
        cards_html.append(
            f"<div class='fn-card'>"
            f"<div class='fn-head'><strong>ثوابت ومتغيرات مستوى الملف (<bdi class='en' dir='ltr'>Module Constants</bdi>)</strong></div>"
            f"<table class='var-table'><thead><tr><th style='width:22%'>المتغير</th><th style='width:22%'>النوع والهيكل</th><th>بيشيل إيه وليه نوعه كده وبيستخدم فين؟</th></tr></thead>"
            f"<tbody>{vrows}</tbody></table>"
            f"</div>"
        )

    for node in tree.body:
        nodes_to_doc = []
        if isinstance(node, ast.FunctionDef):
            nodes_to_doc.append(node)
        elif isinstance(node, ast.ClassDef):
            for m in node.body:
                if isinstance(m, ast.FunctionDef):
                    nodes_to_doc.append(m)
        for fn in nodes_to_doc:
            args = [a.arg for a in fn.args.args if a.arg != "self"]
            calls, vars_used = conn.get(fn.name, ([], []))
            spec = file_specs.get(fn.name, {})
            lab_ref = spec.get("lab_ref", "")
            what = spec.get("what_it_does", (ast.get_docstring(fn) or "دالة مساعدة داخل الملف.").splitlines()[0])
            steps = spec.get("how_it_works_steps", [])
            called_by = spec.get("called_by", "دوال أخرى داخل المشروع.")
            spec_vars: dict[str, tuple[str, str]] = spec.get("vars", {})

            sig = f"{fn.name}({', '.join(args)})"
            # Add sub-bookmarks for key functions in section_tasks.py & lpblur_enhancement.py
            sub_mkr = ""
            if rel_path in ("src/section_tasks.py", "src/lpblur_enhancement.py", "src/metrics_and_ocr.py") and not fn.name.startswith("_"):
                _, sub_mkr = bmk.register(f"{fn.name}()", parent_id=fn_bmk_id, bg_hex="#f8fafc")

            steps_html = ""
            if steps:
                steps_html = (
                    "<div class='fn-sub'><strong>⚙️ بتشتغل إزاي خطوة بخطوة:</strong><ol>"
                    + "".join(f"<li>{format_bidi_ar(st_txt)}</li>" for st_txt in steps)
                    + "</ol></div>"
                )

            # Build complete Variables & Parameters table covering BOTH spec_vars AND any AST-detected arg/var
            all_var_rows = []
            seen_v = set()
            for vn, (vt, vd) in spec_vars.items():
                seen_v.add(vn)
                all_var_rows.append(
                    f"<tr><td class='ltr-td'><strong>{html.escape(vn)}</strong></td>"
                    f"<td>{format_bidi_ar(vt)}</td><td>{format_bidi_ar(vd)}</td></tr>"
                )
            for vn in args + vars_used:
                if vn in seen_v or vn.startswith("_") and vn not in spec_vars:
                    continue
                seen_v.add(vn)
                # Fallback descriptive entry if not explicitly listed in spec_vars
                role_txt = "معامل مُمرّر للدالة" if vn in args else "متغير محلي وسيط داخل الدالة"
                all_var_rows.append(
                    f"<tr><td class='ltr-td'><strong>{html.escape(vn)}</strong></td>"
                    f"<td>{format_bidi_ar('`Local / Param`')}</td>"
                    f"<td>{format_bidi_ar(f'{role_txt} `{vn}` يُستخدم في حسابات الدالة `{fn.name}` (تفصيل استخدامه موضّح في جدول الكود سطر بسطر بالأسفل).')}</td></tr>"
                )

            var_table_html = ""
            if all_var_rows:
                var_table_html = (
                    "<table class='var-table'><thead><tr>"
                    "<th style='width:20%'>المتغير / المعامل</th>"
                    "<th style='width:22%'>النوع والهيكل (<bdi class='en' dir='ltr'>Type</bdi>)</th>"
                    "<th>بيشيل إيه + ليه نوعه كده + بيتعامل مع إيه وبيتغير إزاي؟</th>"
                    "</tr></thead><tbody>" + "".join(all_var_rows) + "</tbody></table>"
                )

            lab_badge = f" <span class='lab-badge'>{format_bidi_ar(lab_ref)}</span>" if lab_ref else ""
            cards_html.append(
                f"<div class='fn-card'>"
                f"<div class='fn-head'><bdi class='en' dir='ltr'><strong>{html.escape(sig)}</strong></bdi>"
                f" <span class='badge'>Line {fn.lineno}–{fn.end_lineno}</span>{lab_badge}{sub_mkr}</div>"
                f"<div class='fn-what'><strong>🎯 بتعمل إيه بالظبط:</strong> {format_bidi_ar(what)}</div>"
                f"{steps_html}"
                f"{var_table_html}"
                f"<div class='fn-conn'><strong>🔗 مين بيناديها:</strong> {format_bidi_ar(called_by)} | "
                f"<strong>بتنادي هي:</strong> <bdi class='en' dir='ltr'>{html.escape(', '.join(calls[:12]) or '—')}</bdi></div>"
                f"</div>"
            )

    _, code_mkr = bmk.register("شرح الكود سطرًا بسطر", parent_id=file_bmk_id, bg_hex="#ffffff")

    line_rows = []
    for lineno, raw in enumerate(lines, start=1):
        if not raw.strip():
            continue
        efn = line_to_fn.get(lineno)
        fvars = file_specs.get(efn, {}).get("vars", {}) if efn else {}
        expl = explain_line_with_context(lineno, raw, efn, fvars, mod_vars, doc_lines, rel_path)
        line_rows.append(
            f"<tr>"
            f"<td class='lno'>{lineno}</td>"
            f"<td class='code-cell'><code>{html.escape(raw)}</code></td>"
            f"<td class='expl-cell'>{expl}</td>"
            f"</tr>"
        )

    return f"""
    <section class="file-section">
      <h2>📄 شرح ملف <bdi class="en" dir="ltr">{html.escape(rel_path)}</bdi> — {format_bidi_ar(file_title_ar)}{file_mkr}</h2>
      <h3>شرح الدوال والمتغيرات بالتفصيل (بتعمل إيه، إزاي بتشتغل، وكل متغير ونوعه){fn_mkr}</h3>
      <div class="cards-grid">{''.join(cards_html)}</div>
      <h3>الشرح التفصيلي للكود سطرًا بسطر (<bdi class="en" dir="ltr">Line-by-Line</bdi>){code_mkr}</h3>
      <table class="code-table">
        <thead><tr><th style="width:40px">#</th><th style="width:45%">الكود (<bdi class="en" dir="ltr">Python</bdi>)</th><th>الشرح المفصّل والـ <bdi class="en" dir="ltr">Variables</bdi> والـ <bdi class="en" dir="ltr">Reserved Words</bdi></th></tr></thead>
        <tbody>{''.join(line_rows)}</tbody>
      </table>
    </section>
    """


# =============================================================================
# 6. MAIN: BUILD HTML -> CHROME HEADLESS PDF -> PYPDF HIERARCHICAL BOOKMARKS
# =============================================================================

def inject_pdf_bookmarks(raw_pdf_path: Path, final_pdf_path: Path, bmk: BookmarkRegistry) -> tuple[int, Path]:
    """Scan exact page index of every `BMK_xxxx` marker and build a BiDi-safe PDF Outline tree."""
    reader = PdfReader(str(raw_pdf_path))
    marker_to_page: dict[str, int] = {}
    bmk_re = re.compile(r"BMK_\d{4}")

    for page_idx, page in enumerate(reader.pages):
        txt = page.extract_text() or ""
        for m in bmk_re.findall(txt):
            if m not in marker_to_page:
                marker_to_page[m] = page_idx

    writer = PdfWriter()
    writer.append_pages_from_reader(reader)
    writer.add_metadata(
        {
            "/Title": format_bookmark_bidi("الدليل الشامل لمناقشة بروجكت Image Processing والسكاشن والـ GUI والكود سطرًا بسطر"),
            "/Author": "Timo — FCAI Benha University",
            "/Subject": "Digital Image Processing Project & Labs 1-9 Complete Study Guide",
        }
    )

    id_to_outline_ref: dict[str, object] = {}
    last_known_page = 0
    for item in bmk.items:
        pg = marker_to_page.get(item["id"], last_known_page)
        last_known_page = pg
        parent_ref = id_to_outline_ref.get(item["parent_id"]) if item["parent_id"] else None
        safe_title = format_bookmark_bidi(item["title"])
        ref = writer.add_outline_item(title=safe_title, page_number=pg, parent=parent_ref)
        id_to_outline_ref[item["id"]] = ref

    final_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    candidates = [
        final_pdf_path,
        final_pdf_path.with_name("Project_and_GUI_Complete_Guide_Detailed.pdf"),
        final_pdf_path.with_name("Project_and_GUI_Complete_Guide_Final.pdf"),
    ] + [final_pdf_path.with_name(f"Project_and_GUI_Complete_Guide_Final_{i}.pdf") for i in range(2, 10)]

    actual_path = candidates[-1]
    for cand in candidates:
        try:
            with open(cand, "wb") as f:
                writer.write(f)
            actual_path = cand
            break
        except PermissionError:
            continue
    else:
        raise PermissionError(f"All candidate PDF paths were locked: {candidates[:3]}")
    return len(bmk.items), actual_path


def main() -> None:
    overall = read_csv_rows(RESULTS_DIR / "performance_comparison_table.csv")
    lighting = read_csv_rows(RESULTS_DIR / "low_vs_normal_light_comparison.csv")
    ocr = read_csv_rows(RESULTS_DIR / "ocr_readability_comparison.csv")
    stats = json.loads((RESULTS_DIR / "degradation_stats.json").read_text(encoding="utf-8"))

    bmk = BookmarkRegistry()
    _, m_cover = bmk.register("غلاف الدليل وخريطة المذاكرة السريعة", bg_hex="#1a365d")
    _, m_map = bmk.register("١. خريطة ملفات المشروع وطريقة التشغيل", bg_hex="#ffffff")
    id_labs, m_labs = bmk.register("٢. شرح السكاشن من الصفر وتطبيقها في الكود", bg_hex="#ffffff")
    labs_html = build_sections_crash_course_html(bmk, id_labs)

    id_rep, m_rep = bmk.register("٣. شرح التقرير النهائي والنتائج والعرض التقديمي", bg_hex="#ffffff")
    _, m_rep_500 = bmk.register("جدول نتائج الخمسمئة صورة وتحليل التدهور", parent_id=id_rep, bg_hex="#ffffff")
    _, m_rep_ocr = bmk.register("مقارنة الإضاءة الليلية والنهارية وقراءة الحروف", parent_id=id_rep, bg_hex="#ffffff")
    _, m_rep_ppt = bmk.register("شرح شرائح العرض التقديمي شريحة بشريحة", parent_id=id_rep, bg_hex="#ffffff")

    _, m_qa = bmk.register("٤. بنك أسئلة المناقشة المتوقعة وإجاباتها", bg_hex="#ffffff")
    _, m_dict = bmk.register("٥. قاموس بايثون والكلمات المحجوزة ودوال المكتبات", bg_hex="#ffffff")

    id_gui, m_gui = bmk.register("٦. دليل واجهة البرنامج الرسومية بالتفصيل", bg_hex="#ffffff")
    _, m_gui_map = bmk.register("خريطة الأزرار والشاشات والدوال المرتبطة بها", parent_id=id_gui, bg_hex="#ffffff")
    _, m_gui_vars = bmk.register("جدول متغيرات حالة الواجهة وأنواعها وتغيرها", parent_id=id_gui, bg_hex="#ffffff")

    id_code, m_code = bmk.register("٧. شرح ملفات المشروع والكود بالتفصيل", bg_hex="#ffffff")

    kw_rows = "".join(
        f"<tr><td class='ltr-td'><strong>{html.escape(k)}</strong></td><td>{format_bidi_ar(v)}</td></tr>"
        for k, v in KEYWORDS_DICT
    )
    api_rows = "".join(
        f"<tr><td class='ltr-td'><strong>{html.escape(k)}</strong></td><td>{format_bidi_ar(v)}</td></tr>"
        for k, v in CORE_APIS_DICT
    )
    qa_cards = "".join(
        f"<div class='qa-card'><div class='qa-q'>{format_bidi_ar(q)}</div><div class='qa-a'>{format_bidi_ar(a)}</div></div>"
        for q, a in EXPANDED_DEFENSE_QA
    )

    gui_table = build_gui_map_table()
    gui_state_table = build_gui_state_table_html()

    walkthroughs = "".join([
        build_file_walkthrough_html("main.py", "نقطة تشغيل المشروع في `PyCharm`", "نقطة تشغيل المشروع", bmk, id_code),
        build_file_walkthrough_html("src/section_tasks.py", "كل الـ 37 فانكشن من شيت السكاشن (`Gray` / `RGB` / `Binary`)", "دوال السكاشن السبعة والثلاثين", bmk, id_code),
        build_file_walkthrough_html("src/lpblur_enhancement.py", "طرق تحسين لوحات العربيات بالـ `Grayscale` لبروجكت `LPBlur`", "دوال تحسين لوحات السيارات", bmk, id_code),
        build_file_walkthrough_html("src/metrics_and_ocr.py", "حساب المقاييس `PSNR` / `SSIM` / `MSE` / `MAE` / `EdgeSim` والـ `OCR`", "مقاييس الجودة وقراءة الحروف", bmk, id_code),
        build_file_walkthrough_html("src/gui_app.py", "واجهة الـ `Desktop GUI` بالكامل (`Tab 1` + `Tab 2`)", "واجهة البرنامج الرسومية", bmk, id_code),
        build_file_walkthrough_html("scripts/prepare_lpblur_dataset.py", "اسكريبت فك وتقسيم داتا سيت `LPBlur` (`100 tuning` + `500 test`)", "تجهيز وتقسيم البيانات", bmk, id_code),
        build_file_walkthrough_html("scripts/run_lpblur_evaluation.py", "اسكريبت ضبط البارامترات وتقييم الـ 500 صورة والـ `OCR`", "ضبط البارامترات والتقييم", bmk, id_code),
        build_file_walkthrough_html("scripts/generate_deliverables.py", "اسكريبت توليد التقرير النهائي والـ `PowerPoint` والنوتبوك", "إنشاء التقرير والعرض التقديمي", bmk, id_code),
    ])

    slides_guide = [
        ("Slide 1", "صفحة العنوان: اسم المشروع والجامعة والداتا سيت (`LPBlur`, 600 زوج صور)."),
        ("Slide 2", "وصف المشكلة والأهداف والقيود الخمسة (`Grayscale`, `>= 4` طرق, `Sharp GT`, عدم استخدام `test` في الـ `tuning`)."),
        ("Slide 3", "خطوات الـ `Suggested Workflow` الخمسة من إدخال اللوحة لحد الـ `OCR`."),
        ("Slide 4", "رسم تحليل تدهور الداتا سيت (`intensity_degradation_analysis.png`) وانخفاض الحدة بـ `Laplacian Variance`."),
        ("Slide 5", "عرض 6 أزواج صور حقيقية (`Blurred` مقابل `Sharp GT`) بدرجات إضاءة مختلفة."),
        ("Slide 6", "قائمة الـ 7+ طرق الكلاسيكية وقيم البارامترات المضبوطة على الـ 100 صورة `tuning`."),
        ("Slide 7", "جدول النتايج الرقمي الكامل للـ 500 صورة (`PSNR`, `SSIM`, `MSE`, `MAE`, `EdgeSim`)."),
        ("Slide 8", "الرسومات البيانية للمقارنة بين الطرق (`metrics_comparison_chart.png`)."),
        ("Slide 9", "نتايج تقييم قابلية قراءة الحروف بـ `Tesseract-OCR` (`ocr_comparison_chart.png`)."),
        ("Slide 10", "مقارنة بصرية كاملة للوحة ليلية مظلمة (`example_01.png`)."),
        ("Slide 11", "مقارنة بصرية كاملة للوحة نهارية مهزوزة (`example_07.png`)."),
        ("Slide 12", "المناقشة والخلاصة ومزايا الـ `PyCharm Desktop GUI` وجاهزية الـ `Live Demo`."),
    ]
    slides_rows = "".join(
        f"<tr><td class='ltr-td'><strong>{s}</strong></td><td>{format_bidi_ar(d)}</td></tr>"
        for s, d in slides_guide
    )

    html_content = f"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="UTF-8">
<title>الدليل الشامل لمناقشة بروجكت Image Processing والسكاشن والـ GUI والكود سطرًا بسطر</title>
<style>
  @page {{ size: A4; margin: 12mm 10mm; }}
  html, body {{ direction: rtl; text-align: right; font-family: 'Segoe UI', Tahoma, Arial, sans-serif; color: #1a202c; line-height: 1.55; font-size: 9.6pt; margin: 0; padding: 0; }}
  .bmk {{ font-size: 2pt; font-family: monospace; user-select: none; }}
  .cover {{ background: #1a365d; color: #ffffff; padding: 24px 22px; border-radius: 8px; margin-bottom: 14px; }}
  .cover h1 {{ margin: 0 0 8px 0; font-size: 19pt; color: #ffffff; border: none; }}
  .cover p {{ margin: 4px 0; color: #e2e8f0; font-size: 10pt; }}
  h2 {{ color: #1a365d; border-bottom: 2.5px solid #2b6cb0; padding-bottom: 4px; margin-top: 18px; font-size: 13.5pt; page-break-after: avoid; }}
  h3 {{ color: #2b6cb0; margin-top: 12px; font-size: 10.8pt; page-break-after: avoid; }}
  p, li, div {{ direction: rtl; text-align: right; }}
  ul, ol {{ margin: 4px 0 8px 0; padding-right: 18px; padding-left: 0; }}
  li {{ margin-bottom: 4px; }}
  bdi.en {{
    direction: ltr;
    unicode-bidi: isolate;
    display: inline-block;
    max-width: 100%;
    vertical-align: baseline;
    font-family: Consolas, 'Courier New', monospace;
    background: #edf2f7;
    color: #1a365d;
    padding: 0 4px;
    border-radius: 3px;
    font-size: 0.88em;
    margin: 0 1px;
  }}
  .tip-box {{ background: #ebf8ff; border-right: 4px solid #2b6cb0; padding: 10px 14px; border-radius: 4px; margin: 10px 0; }}
  .ex-box {{ background: #f0fff4; border-right: 4px solid #2f855a; padding: 6px 10px; border-radius: 4px; margin: 6px 0; font-size: 9pt; }}
  .lesson-card {{ background: #f8fafc; border: 1px solid #cbd5e0; border-right: 4px solid #1a365d; border-radius: 6px; padding: 9px 12px; margin-bottom: 11px; page-break-inside: avoid; }}
  .lesson-card h3 {{ margin-top: 0; color: #1a365d; font-size: 11pt; }}
  .lesson-sum {{ font-weight: bold; color: #2d3748; margin: 4px 0 6px; }}
  .link-line {{ font-size: 8.6pt; color: #4a5568; margin-top: 4px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 7px 0 12px; font-size: 8.3pt; }}
  th, td {{ border: 1px solid #cbd5e0; padding: 4px 6px; vertical-align: top; text-align: right; direction: rtl; }}
  th {{ background: #2b6cb0; color: #ffffff; font-weight: bold; }}
  th.ltr-th, td.ltr-td {{ direction: ltr; text-align: left; font-family: Consolas, 'Segoe UI', monospace; }}
  tr:nth-child(even) {{ background: #f7fafc; }}
  .qa-card {{ background: #f8fafc; border: 1px solid #cbd5e0; border-right: 4px solid #2f855a; border-radius: 5px; padding: 8px 11px; margin-bottom: 8px; page-break-inside: avoid; }}
  .qa-q {{ font-weight: bold; color: #1a365d; margin-bottom: 3px; font-size: 9.4pt; }}
  .qa-a {{ color: #2d3748; font-size: 8.9pt; }}
  .fn-card {{ background: #f8fafc; border: 1px solid #cbd5e0; border-right: 4px solid #2b6cb0; border-radius: 5px; padding: 8px 10px; margin-bottom: 9px; font-size: 8.6pt; page-break-inside: avoid; }}
  .fn-head {{ margin-bottom: 4px; color: #1a365d; font-size: 9.3pt; }}
  .fn-what {{ margin-bottom: 4px; }}
  .fn-sub {{ margin: 4px 0; }}
  .fn-conn {{ margin-top: 4px; font-size: 8.2pt; color: #4a5568; }}
  .badge {{ background: #2b6cb0; color: #fff; font-size: 7.4pt; padding: 1px 6px; border-radius: 10px; margin-right: 5px; direction: ltr; display: inline-block; }}
  .lab-badge {{ background: #e2e8f0; color: #1a365d; font-size: 7.5pt; padding: 1px 6px; border-radius: 10px; margin-right: 4px; display: inline-block; }}
  .var-table {{ font-size: 7.9pt; margin: 5px 0; }}
  .var-table th {{ background: #3182ce; }}
  .code-table {{ table-layout: fixed; font-size: 7.5pt; }}
  .code-table td.lno {{ text-align: center; color: #718096; font-family: Consolas, monospace; background: #edf2f7; direction: ltr; }}
  .code-table td.code-cell {{ direction: ltr; text-align: left; font-family: Consolas, 'Courier New', monospace; background: #1e293b; color: #f8fafc; word-wrap: break-word; white-space: pre-wrap; padding: 3px 5px; }}
  .code-table td.expl-cell {{ direction: rtl; text-align: right; padding: 4px 6px; }}
  .file-section {{ page-break-before: always; }}
</style>
</head>
<body>
  <div class="cover">
    <h1>📘 الدليل الشامل لمناقشة بروجكت <bdi class="en" dir="ltr">Image Processing</bdi> والسكاشن والـ <bdi class="en" dir="ltr">GUI</bdi>{m_cover}</h1>
    <p>كلية الحاسبات والذكاء الاصطناعي (<bdi class="en" dir="ltr">FCAI</bdi>) — جامعة بنها | خريف 2026–2027</p>
    <p>{format_bidi_ar("مكتوب بأسلوب شرح المعيدة من الصفر: شرح كل السكاشن (`Labs 1-9`) + التقرير والنتايج والأرقام + الـ `PowerPoint` + 26 سؤال مناقشة + قاموس بايثون + خريطة الـ `GUI` ومتغيرات حالته + شرح كل دالة وكل متغير (نوعه وليه وبيتغير إزاي) + شرح كل ملف كود سطرًا بسطر!")}</p>
  </div>

  <div class="tip-box">
    <strong>🗺️ إزاي تذاكر وتستخدم الدليل ده بسرعة قبل وأثناء المناقشة (استخدم الـ Bookmarks على الجنب!):</strong><br>
    {format_bidi_ar("1️⃣ **لو مش مذاكر السكاشن** ← اقرأ **القسم 2 (شرح السكاشن من الصفر)** هتفهم كل لاب في 10 دقايق بالأمثلة الرقمية.")}<br>
    {format_bidi_ar("2️⃣ **لو المعيدة سألت في التقرير أو الأرقام أو الـ `PowerPoint`** ← افتح **القسم 3**.")}<br>
    {format_bidi_ar("3️⃣ **لو سألت سؤال نظري أو فخ** (زي ليه `PSNR` قل مع `HistEq` أو ليه بنحول `float64`) ← افتح **القسم 4 (26 سؤال وجواب)**.")}<br>
    {format_bidi_ar("4️⃣ **لو سألت على أي زرار أو متغير في الـ `GUI`** ← افتح **القسم 6 (خريطة الـ `GUI` وجدول متغيرات الحالة)**.")}<br>
    {format_bidi_ar("5️⃣ **لو فتحت أي ملف في `PyCharm` وشاورت على دالة أو متغير أو رقم سطر** ← افتح اسم الملف من الـ `Bookmarks` في **القسم 7**!")}
  </div>

  <h2>1️⃣ خريطة المشروع بالكامل وطريقة التشغيل في <bdi class="en" dir="ltr">PyCharm</bdi>{m_map}</h2>
  <p>{format_bidi_ar("افتح فولدر `Project` في `PyCharm` واضغط زر التشغيل الأخضر `Run Project GUI` (بيشغل `main.py` على `Python 3.10`)، أو اضغط دبل كليك على `run_gui.bat`.")}</p>
  <table>
    <thead><tr><th>الملف / الفولدر</th><th>وظيفته في المشروع</th><th>مربوط بإيه؟</th></tr></thead>
    <tbody>
      <tr><td class="ltr-td"><strong>.idea/</strong></td><td>{format_bidi_ar("إعدادات `PyCharm` الجاهزة (`Python 3.10 SDK` + زراير `Run Project GUI` و`Run LPBlur Evaluation`).")}</td><td>{format_bidi_ar("مربوطة بـ `main.py` و`scripts/run_lpblur_evaluation.py`.")}</td></tr>
      <tr><td class="ltr-td"><strong>main.py</strong></td><td>{format_bidi_ar("نقطة تشغيل المشروع الأساسية في `PyCharm`.")}</td><td>{format_bidi_ar("ينادي `src.gui_app.launch_gui()`.")}</td></tr>
      <tr><td class="ltr-td"><strong>src/gui_app.py</strong></td><td>{format_bidi_ar("الواجهة الرسومية بـ 2 تبويب (`Tab 1`: الـ 37 فانكشن، `Tab 2`: بروجكت `LPBlur`).")}</td><td>{format_bidi_ar("ينادي `section_tasks.py` و`lpblur_enhancement.py` و`metrics_and_ocr.py` ويقرأ `results/*.csv`.")}</td></tr>
      <tr><td class="ltr-td"><strong>src/section_tasks.py</strong></td><td>{format_bidi_ar("كل الـ 37 فانكشن المطلوبة في `Tasks - Sheet1.pdf` (`Gray`, `RGB`, `Binary`) بـ `Pure NumPy` بدون أي `cv2`.")}</td><td>{format_bidi_ar("مكتبة مستقلة مبنية بـ `NumPy` + `sliding_window_view`.")}</td></tr>
      <tr><td class="ltr-td"><strong>src/lpblur_enhancement.py</strong></td><td>{format_bidi_ar("كل طرق تحسين لوحات العربيات بالـ `Grayscale` (6 طرق أساسية + `Retinex MSR` + `Combined`).")}</td><td>{format_bidi_ar("يستخدم `src/section_tasks.py`, `numpy`, و`cv2`.")}</td></tr>
      <tr><td class="ltr-td"><strong>src/metrics_and_ocr.py</strong></td><td>{format_bidi_ar("حساب `MSE`, `PSNR`, `SSIM`, `MAE`, `EdgeSim` + تشغيل `Tesseract-OCR`.")}</td><td>{format_bidi_ar("يستخدم `numpy`, `cv2`, و`tesseract.exe`.")}</td></tr>
      <tr><td class="ltr-td"><strong>dataset/LPBlur_subset/</strong></td><td>{format_bidi_ar("600 زوج صور حقيقي من `LPBlur`: مجلد `tuning` (100 زوج للضبط) + مجلد `test` (500 زوج للاختبار).")}</td><td>{format_bidi_ar("جهزه `scripts/prepare_lpblur_dataset.py` بدون أي تداخل.")}</td></tr>
      <tr><td class="ltr-td"><strong>results/</strong></td><td>{format_bidi_ar("كل جداول الـ `CSV`، الرسومات البيانية، و12 مقارنة بصرية في `visual_comparisons/`.")}</td><td>{format_bidi_ar("أنتجه `scripts/run_lpblur_evaluation.py` ويعرضه الـ `GUI` والتقرير.")}</td></tr>
      <tr><td class="ltr-td"><strong>Documents/Final_Report.pdf</strong></td><td>{format_bidi_ar("التقرير النهائي الكامل للتسليم (8 أقسام تغطي كل متطلبات `image student project 27.pdf`).")}</td><td>{format_bidi_ar("أنتجه `scripts/generate_deliverables.py` من أرقام `results/`.")}</td></tr>
      <tr><td class="ltr-td"><strong>Documents/LPBlur_Project_Presentation.pptx</strong></td><td>{format_bidi_ar("برزنتيشن `PowerPoint` من 12 سلايد جاهز للعرض.")}</td><td>{format_bidi_ar("أنتجه `scripts/generate_deliverables.py` بالصور والجداول الحقيقية.")}</td></tr>
    </tbody>
  </table>

  <section class="file-section">
    <h2>2️⃣ شرح السكاشن من الصفر وتطبيقها في الكود (<bdi class="en" dir="ltr">Labs 1–9 Crash Course</bdi>){m_labs}</h2>
    <p>{format_bidi_ar("القسم ده معمول مخصوص عشانك كأن المعيدة واقفة تشرحلك كل سكشن من البداية خالص: الفكرة، المعادلة، مثال رقمي صغير، وإزاي الكلام ده متطبّق حرفياً في الكود بتاعنا!")}</p>
    {labs_html}
  </section>

  <section class="file-section">
    <h2>3️⃣ شرح التقرير النهائي والنتايج والأرقام والـ <bdi class="en" dir="ltr">PowerPoint</bdi>{m_rep}</h2>
    <div class="tip-box">
      <strong>📊 ملخص تحليل تدهور داتا سيت <bdi class="en" dir="ltr">LPBlur</bdi> (500 صورة اختبار حقيقية):</strong><br>
      {format_bidi_ar(f"عدد الصور المظلمة (`Low-Light < 85`): {stats.get('low_light_count', 0)} صورة | الصور الطبيعية (`Normal-Light`): {stats.get('normal_light_count', 0)} صورة | متوسط سطوع المهزوزة `{stats.get('blur_mean_intensity', 0):.1f}` مقابل الحادة `{stats.get('sharp_mean_intensity', 0):.1f}` | انخفاض حدة الحواف (`Laplacian Variance Drop`): `{stats.get('sharpness_drop_pct', 0):.1f}%`.")}
    </div>

    <h3>أ) جدول النتايج الإجمالي على الـ 500 صورة اختبار (<bdi class="en" dir="ltr">performance_comparison_table.csv</bdi>){m_rep_500}</h3>
    {build_ltr_data_table(overall)}
    <p>{format_bidi_ar("قراءة سريعة للأرقام: فلتر `Wiener Filter (Spatial)` حقق أعلى `PSNR` (`22.63 dB`) وأعلى `SSIM` (`0.7035`) وأقل `MAE` (`16.68`)، يليه `Median Filter` و`Gaussian Filter` و`Gamma Correction` (التي حققت أقل `MSE = 572.71`). أما `CLAHE` فحققت أعلى حفظ للحواف (`EdgeSim = 0.7537`). بينما `Histogram Equalization` و`Retinex (MSR)` رفعتا التباين البصري بقوة لكنهما غيرتا متوسط الإضاءة العام عن الصورة الأصلية فانخفضت قيمة `PSNR`.")}</p>

    <h3>ب) جدول المقارنة بين الإضاءة المظلمة والعادية وجدول <bdi class="en" dir="ltr">Tesseract-OCR</bdi>{m_rep_ocr}</h3>
    {build_ltr_data_table(lighting)}
    {build_ltr_data_table(ocr)}

    <h3>ج) خريطة الـ 12 سلايد في برزنتيشن <bdi class="en" dir="ltr">LPBlur_Project_Presentation.pptx</bdi>{m_rep_ppt}</h3>
    <table>
      <thead><tr><th style="width:14%">السلايد</th><th>محتواها وإيه اللي تقوله عليها قدام المعيدة/الدكتور</th></tr></thead>
      <tbody>{slides_rows}</tbody>
    </table>
  </section>

  <section class="file-section">
    <h2>4️⃣ بنك أسئلة المناقشة المتوقعة وإجاباتها النموذجية (26 سؤال وجواب){m_qa}</h2>
    {qa_cards}
  </section>

  <section class="file-section">
    <h2>5️⃣ قاموس الكلمات المحجوزة في بايثون (<bdi class="en" dir="ltr">Reserved Words</bdi>) وأهم دوال المكتبات{m_dict}</h2>
    <h3>أ) الكلمات المحجوزة والرموز الخاصة في الكود</h3>
    <table>
      <thead><tr><th style="width:26%">الكلمة المحجوزة / الرمز</th><th>بتعمل إيه في الكود؟</th></tr></thead>
      <tbody>{kw_rows}</tbody>
    </table>
    <h3>ب) أهم دوال <bdi class="en" dir="ltr">NumPy</bdi> و <bdi class="en" dir="ltr">OpenCV</bdi> و <bdi class="en" dir="ltr">Tkinter</bdi> المستخدمة</h3>
    <table>
      <thead><tr><th style="width:32%">الدالة / الكلاس</th><th>وظيفتها في البروجكت</th></tr></thead>
      <tbody>{api_rows}</tbody>
    </table>
  </section>

  <section class="file-section">
    <h2>6️⃣ دليل الـ <bdi class="en" dir="ltr">GUI</bdi> بالتفصيل (كل زرار، متغيرات الحالة، والفانكشنز المرتبطة){m_gui}</h2>
    <h3>أ) خريطة كل جزء وزرار في <bdi class="en" dir="ltr">Tab 1</bdi> و <bdi class="en" dir="ltr">Tab 2</bdi>{m_gui_map}</h3>
    {gui_table}
    <h3>ب) جدول متغيرات الحالة في كلاس <bdi class="en" dir="ltr">ImageProcessingGUI</bdi> (بيشيل إيه، نوعه وليه، وبيتغير إزاي){m_gui_vars}</h3>
    {gui_state_table}
  </section>

  <section class="file-section">
    <h2>7️⃣ شرح كل ملفات الكود الـ 8 بالتفصيل (الدوال، المتغيرات، والكود سطرًا بسطر){m_code}</h2>
    <p>{format_bidi_ar("في الصفحات التالية شرح مفصّل لكل ملف من ملفات المشروع الثمانية: أولاً كارت تعليمي لكل دالة (بتعمل إيه + خطواتها + جدول كل متغير فيها بنوعه وسبب اختيار النوع وتغيّره)، وبعدها جدول الكود الكامل بنفس أرقام السطور في `PyCharm`.")}</p>
  </section>

  {walkthroughs}
</body>
</html>
"""
    html_path = PROJECT_DIR / "Project_and_GUI_Complete_Guide.html"
    pdf_path = PROJECT_DIR / "Documents" / "Post" / "Project_and_GUI_Complete_Guide.pdf"
    html_path.write_text(html_content, encoding="utf-8")
    print(f"Wrote BiDi-safe HTML guide: {html_path} ({html_path.stat().st_size} bytes)")

    chrome = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    browser = chrome if chrome.is_file() else edge
    if not browser.is_file():
        raise RuntimeError("Neither Chrome nor Edge found for headless PDF export.")

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        raw_pdf_path = Path(tmp.name)

    try:
        cmd = [
            str(browser),
            "--headless",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={raw_pdf_path.resolve()}",
            html_path.resolve().as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if res.returncode != 0 or not raw_pdf_path.is_file():
            raise RuntimeError(f"PDF export failed (rc={res.returncode}): {res.stderr}")

        bmk_count, saved_pdf_path = inject_pdf_bookmarks(raw_pdf_path, pdf_path, bmk)
        print(f"Generated BiDi-safe Bookmarked PDF guide: {saved_pdf_path} ({saved_pdf_path.stat().st_size} bytes, {bmk_count} bookmarks)")
    finally:
        if raw_pdf_path.exists():
            try:
                raw_pdf_path.unlink()
            except OSError:
                pass


if __name__ == "__main__":
    main()
