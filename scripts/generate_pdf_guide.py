"""Generate the Complete, BiDi-Safe Arabic/English Project, Report, Results & GUI Defense Guide PDF.

Key features:
- Bulletproof Arabic RTL + English/Code LTR isolation via `<bdi class="en" dir="ltr">` (`display: inline-block; unicode-bidi: isolate;`)
  so mixed Arabic-English sentences NEVER scramble word order or parentheses!
- Covers the ENTIRE project for oral defense:
  1. Complete Project & PyCharm Architecture Map
  2. Full Walkthrough of Final Report, 500-Image Benchmark Results (PSNR/SSIM/MSE/MAE/EdgeSim/OCR),
     Charts, Low-Light vs Normal-Light Analysis, and all 12 Slides of the PowerPoint Presentation
  3. 20+ Oral Defense Q&A Cards (الأسئلة المتوقعة من المعيدة والدكتور وإجاباتها النموذجية)
  4. Complete Python Reserved Words & NumPy/OpenCV/Tkinter Dictionary
  5. Complete GUI Map (Tab 1 & Tab 2: every button, widget, handler, backend function, file & line)
  6. Function-by-Function & Line-by-Line Code Walkthrough for ALL 8 Python files in the project!
"""

from __future__ import annotations

import ast
import csv
import html
import json
import re
import subprocess
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"

# Regex matching any inline LTR technical span (English words/phrases, formulas, paths, flags, shapes)
_LTR_SPAN_RE = re.compile(
    r"("
    r"`[^`]+`"  # backticked code spans
    r"|[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*(?:\([^)\n]*\))?"  # identifiers / dotted calls
    r"(?:\s*(?:[=<>!+\-*/^|&]+|->)\s*[A-Za-z0-9_.\(\)\[\],\s\+\-\*/^]+)?"  # optional inline equations
    r"(?:\s+[A-Za-z][A-Za-z0-9_./:\-]*)*"  # multi-word English phrases
    r"|\[\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*\]"  # numeric intervals like [0, 255]
    r"|\(\s*[A-Za-z0-9_,\s]+\s*\)"  # tuples like (H, W, 3)
    r"|--[a-zA-Z0-9\-]+"  # CLI flags like --smoke-test
    r"|\d+(?:\.\d+)?\s*(?:dB|MB|KB|%|px)"  # numbers with English units
    r")"
)


def format_bidi_ar(text: str) -> str:
    """Safely format mixed Arabic + English text so Chromium PDF NEVER scrambles BiDi order.

    Every LTR technical token/phrase is isolated in `<bdi class="en" dir="ltr">...</bdi>`.
    """
    if not text:
        return ""
    out: list[str] = []
    last = 0
    for m in _LTR_SPAN_RE.finditer(text):
        start, end = m.span()
        token = m.group(0)
        # Skip pure whitespace or trivial punctuation-only matches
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


# -----------------------------------------------------------------------------
# 1. Reserved Words & Core Libraries Dictionary
# -----------------------------------------------------------------------------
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
    ("lambda", "دالة صغيرة سريعة في سطر واحد من غير اسم؛ بنستخدمها لربط زراير الـ `GUI` بدوال المعالجة مع تمرير الـ `Parameters`."),
    ("assert", "بتتأكد إن شرط معين `True` (مثلاً مفيش تداخل بين صور `tuning` وصور `test`)، ولو `False` بتوقف الكود فوراً."),
    ("and / or / not", "عوامل منطقية للربط بين الشروط (و / أو / نفي)."),
    ("is / is not / None", "قيمة `None` معناها المتغير فاضي بدون قيمة، و`is` بتفحص هل المتغير بيساوي `None` فعلياً."),
    ("True / False", "القيم المنطقية (`Boolean`: صح أو غلط)."),
    ("pass", "كلمة محجوزة معناها تجاهل بدون تنفيذ شيء (بتتحط مكان بلوك فاضي عشان بايثون ميديش `SyntaxError`)."),
    ("-> (Type Hint)", "بتوضح نوع القيمة اللي الدالة هترجعها (مثلاً `-> np.ndarray` يعني بترجع مصفوفة صورة)."),
    ("[:, :, 0] (Slicing)", "تقطيع المصفوفة في `NumPy`: كل الصفوف، كل الأعمدة، والقناة رقم 0 (اللون الأحمر `R`)."),
]

CORE_APIS_DICT = [
    ("np.asarray / .astype(np.float64)", "تحويل الصورة لمصفوفة `NumPy` وتغيير نوعها لـ `float64` عشان الحسابات متعملش `Overflow` في `uint8`."),
    ("np.clip(arr, 0, 255)", "تثبيت القيم داخل النطاق `[0, 255]`: أي رقم سالب يبقى 0، وأي رقم أكبر من 255 يبقى 255."),
    ("np.rint(arr)", "تقريب الأرقام العشرية لأقرب رقم صحيح قبل التحويل لـ `uint8`."),
    ("np.pad(arr, pad_width, mode=...)", "إضافة إطار (`Padding`) حول حدود الصورة: أصفار `constant`، تكرار الحافة `edge`، انعكاس `reflect`، أو التفاف `wrap`."),
    ("sliding_window_view(padded, (k, k))", "توليد كل النوافذ المحلية `(k, k)` حول كل بكسل دفعة واحدة بسرعة خارقة بدل 4 حلقات `for` بطيئة."),
    ("np.einsum('ijkl,kl->ij', win, mask)", "ضرب كل نافذة محلية في الماسك وجمع النواتج (`2D Correlation`) في خطوة `Vectorized` سريعة جداً."),
    ("np.bincount(ch.ravel(), minlength=256)", "حساب الهيستوجرام: بتعد كام بكسل واخد كل قيمة شدة لون من 0 لـ 255."),
    ("np.cumsum(pdf)", "حساب التوزيع التراكمي `CDF` المطلوب في `Histogram Equalization`."),
    ("np.fft.fft2 / fftshift / ifft2 / ifftshift", "التحويل لمجال التردد (`2D FFT`)، نقل التردد الصفري للمركز، ثم التحويل العكسي (`IFFT`) للرجوع لصورة مكانية."),
    ("cv2.createCLAHE(clipLimit, tileGridSize)", "تطبيق خوارزمية `CLAHE` لتحسين التباين المحلي مع قص القمم لمنع تضخيم الضوضاء."),
    ("cv2.GaussianBlur / cv2.Sobel", "تنعيم جاوسي لحساب `Unsharp Mask` و`Retinex` و`SSIM`، وحساب تدرج الحواف `Sobel` للـ `EdgeSim`."),
    ("tk.Tk / ttk.Notebook / ttk.Treeview", "النافذة الرئيسية للـ `GUI`، شريط التبويبات (`Tab 1` و`Tab 2`)، والجدول التفاعلي لنتايج الـ 500 صورة."),
    ("FigureCanvasTkAgg", "دمج رسومات `Matplotlib` (الهيستوجرامات والمقارنات) جوه نافذة `Tkinter`."),
]

# -----------------------------------------------------------------------------
# 2. Oral Defense Q&A Bank (أسئلة المناقشة المتوقعة وإجاباتها)
# -----------------------------------------------------------------------------
DEFENSE_QA = [
    ("س1: ليه حولنا كل صور `LPBlur` لـ `Grayscale` بنفس المعادلة بالظبط؟",
     "عشان ده قيد إجباري في ملف البروجكت (`Grayscale processing is mandatory`)، وكمان الـ `Suggested Workflow` بيشترط تحويل الصورة المهزوزة والصورة المرجعية الحادة (`Sharp GT`) بنفس معادلة السطوع `Y = 0.299R + 0.587G + 0.114B` (`ITU-R BT.601`) عشان مقارنة الـ `PSNR` و`SSIM` و`MSE` تكون عادلة ودقيقة بدون أي فرق في حساب الإضاءة."),
    ("س2: ليه قسمنا الداتا سيت لـ 100 صورة `tuning` و 500 صورة `test`؟",
     "البروجكت اشترط قيدين مهمين: الأول استخدام 500 صورة على الأقل (`at least 500 image`)، والتاني ممنوع استخدام صور الاختبار في ضبط البارامترات (`Do not use test images for parameter tuning`). فاخترنا 600 زوج صور حقيقي من أصل 10,408 في `LPBlur`: 100 زوج لضبط البارامترات فقط، و500 زوج منفصلين تماماً (`zero overlap`) للتقييم النهائي."),
    ("س3: إزاي بترد لو المعيدة سألت: ليه `Histogram Equalization` و`Retinex` شكلهم أوضح في التباين بس الـ `PSNR` بتاعهم قليل (`11.83 dB` و`9.31 dB`)؟",
     "سؤال ذهبي! الـ `PSNR` و`MSE` بيقيسوا الفرق الرقمي المباشر بين كل بكسل في الصورة المحسنة والبكسل المقابل في الصورة الأصلية الحادة (`Sharp GT`). لما `Histogram Equalization` أو `Retinex` بيشدّوا التباين على الصورة كلها، بيغيروا متوسط الإضاءة العام (`Global Intensity Shift`) عن الإضاءة الأصلية للصورة المرجعية، فـ `MSE` بيكبر و`PSNR` بيقل. على العكس، `Spatial Wiener` (`22.63 dB`, `SSIM=0.7035`) و`Median` و`Gaussian` و`Gamma` بيحافظوا على الإضاءة الأصلية ويقللوا الضوضاء فبيجيبوا أعلى `PSNR` و`SSIM`، و`CLAHE` جابت أعلى حفظ للحواف (`EdgeSim=0.7537`). وده بيحقق نص الـ `Expected Outcome`: الهدف مش إن الصورة تبان حادة وخلاص، لكن استعادة تفاصيل الحروف مع تقليل الضوضاء والحفاظ على البنية!"),
    ("س4: إيه الفرق بين `Image Enhancement` و `Image Restoration`؟",
     "الـ `Enhancement` عملية ذاتية (`Subjective`) هدفها تحسين الشكل البصري للصورة للعين (زي `CLAHE` و`Gamma` و`Histogram Equalization`). أما الـ `Restoration` فعملية موضوعية (`Objective`) بتفترض نموذج رياضي للتدهور (`g = h * f + n`) وتحاول ترجّع الصورة الأصلية بدقة (زي `Wiener Filter`)."),
    ("س5: ليه بنستخدم `Wiener Filter` بدل `Inverse Filter` في فك الـ `Motion Blur`؟",
     "الـ `Inverse Filter` بيقسم على `H(u,v)` مباشرة، فلو `H(u,v)` قريبة من الصفر عند ترددات معينة بيضخّم الضوضاء بشكل كارثي. أما `Wiener Filter` فبيضيف الثابت `K` في المقام (`H* / (|H|^2 + K)`) اللي بيمثل نسبة قدرة الضوضاء للإشارة (`NSR`)، فبيمنع القسمة على صفر ويحقق أقل خطأ تربيعي متوسط (`MMSE`)."),
    ("س6: إيه الفرق بين `Histogram Equalization` و `CLAHE`؟",
     "الـ `Histogram Equalization` بتشتغل عالمياً (`Global`) على الصورة كلها مرة واحدة، فممكن تضخّم الضوضاء في الخلفيات المظلمة. أما `CLAHE` بتقسم الصورة لمربعات صغيرة (`Tiles` زي `8x8`) وتعمل معادلة محلية لكل مربع مع قص القمم العالية في الهيستوجرام عند `clipLimit` لمنع تضخيم الضوضاء."),
    ("س7: إيه تأثير قيمة `gamma` في `Gamma Correction`؟",
     "المعادلة هي `s = c * r^gamma` (بعد توحيد القيم في `[0, 1]`). لو `gamma < 1` الصورة بتفتح والمناطق المظلمة تفاصيلها بتظهر (ممتاز للوحات الليلية). ولو `gamma > 1` الصورة بتغمق والتفاصيل الفاتحة جداً بتتضبط."),
    ("س8: إزاي بتشتغل `Unsharp Masking`؟",
     "بنعمل نسخة منغّمة من الصورة بفلتر جاوسي (`f_blur`)، ونطرحها من الأصلية عشان نجيب قناع الحواف (`mask = f - f_blur`)، وبعدين نجمع القناع مضروب في معامل القوة `amount` على الأصلية: `g = f + amount * (f - f_blur)`."),
    ("س9: إزاي بتحسبوا `PSNR` و `SSIM` و `MSE` و `EdgeSim`؟",
     "`MSE` هو متوسط مربع الفرق بين الصورتين (الأقل أفضل). `PSNR = 10 * log10(255^2 / MSE)` بالـ `dB` (الأعلى أفضل). `SSIM` بيقيس التشابه البنيوي في السطوع والتباين والهيكل بنافذة جاوسية `11x11` من 0 لـ 1 (الأعلى أفضل). و`EdgeSim` بيقيس تشابه حواف `Sobel` بين الصورة المحسنة والأصلية."),
    ("س10: إزاي قستوا قابلية قراءة الحروف (`OCR`)؟",
     "استخدمنا محرك `Tesseract-OCR v5.5` في `src/metrics_and_ocr.py` مع تكبير الصورة ضعفين (`2x Bicubic`) ووضع السطر الواحد (`--psm 7`) وقائمة حروف وأرقام فقط (`A-Z0-9`)، وقارنا النص المقروء من الصورة المهزوزة وكل صورة محسنة ضد النص المقروء من الصورة المرجعية الحادة بحساب `Levenshtein Character Similarity`."),
    ("س11: إيه الفرق بين `Correlation` و `Convolution` في الـ `Linear Filtering`؟",
     "في `Correlation` بنمرر الماسك على الصورة زي ما هو ونحسب مجموع حواصل الضرب. في `Convolution` بنلف الماسك 180 درجة الأول وبعدين نعمل نفس العملية. لو الماسك متماثل (`Symmetric` زي `Mean` أو `Laplacian`) النتيجتين متطابقتين، ولو غير متماثل (زي `Sobel`) الاتجاه بيفرق."),
    ("س12: ليه استخدمنا `sliding_window_view` و `np.einsum` بدل 4 حلقات `for` متداخلة؟",
     "في بايثون 4 حلقات `for` على صورة `RGB` بتاخد ثواني طويلة وتجمّد الـ `GUI`. أما `sliding_window_view` بتعمل نفس الرياضيات من الصفر بالظبط (بدون دوال جاهزة مخفية) لكن بطريقة `Vectorized` في الذاكرة فبتخلص في أقل من `0.05` ثانية!"),
    ("س13: ليه مجموع معاملات ماسك الـ `Point/Line Detection` بيساوي 0، ومجموع الـ `Sharpening` بيساوي 1؟",
     "في كشف الحواف (`Detection`) المجموع 0 عشان المناطق المتجانسة (اللي مفيهاش حواف) تطلع سودا (0) والحواف بس اللي تنوّر، وبنعمل `Abs + Clip` عشان القيم السالبة متضيعش. أما في الـ `Sharpening` المجموع 1 عشان نحافظ على سطوع الصورة الأصلية مع إبراز الحواف فوقها."),
    ("س14: إيه الفرق بين `Sobel` و `Robert` في `Line Detection`؟",
     "طبقنا الماسكات الأربعة الحرفية من `Lab 5 Slide 12` للاتجاهات `H` و`V` و`DL` و`DR`. `Sobel` بيدي وزن أكبر (`2`) للبكسلات القريبة من المركز فبيعمل تنعيم خفيف ويقاوم الضوضاء أحسن، بينما `Robert` أبسط (`1` و`-1`) وأسرع لكن حساس أكتر للضوضاء."),
    ("س15: إيه الفرق بين `Ideal` و `Butterworth` و `Gaussian` في الـ `Frequency Domain`؟",
     "فلتر `Ideal` بيقطع الترددات فجأة عند `D0` فبيسبب تموجات مزعجة اسمها `Ringing`. فلتر `Butterworth` بيعمل انتقال تدريجي ناعم حسب الرتبة `n` فيقلل الـ `Ringing`. وفلتر `Gaussian` انتقاله أنعم حاجة وتحويله العكسي جاوسي برضه فمفهوش أي `Ringing` نهائياً."),
    ("س16: إمتى بنختار `Q` موجب أو سالب في `Contraharmonic Mean Filter`؟",
     "لو `Q > 0` الفلتر بيزيل ضوضاء الفلفل السودا (`Pepper noise`)؛ ولو `Q < 0` بيزيل ضوضاء الملح البيضا (`Salt noise`)؛ ولو `Q = 0` بيتحول لفلتر متوسط حسابي عادي، ولو `Q = -1` بيتحول لـ `Harmonic Mean`."),
    ("س17: إزاي شغال `Adaptive Median Filter` (مرحلة `Stage A` و `Stage B`)؟",
     "مكتوب بنفس خوارزمية `Lab 8 Slide 41`: في `Stage A` بيتأكد هل الوسيط `z_med` نفسه مش ضوضاء (`z_min < z_med < z_max`)، لو ضوضاء بيكبّر حجم النافذة لحد `max_ksize`. لو سليم بيدخل `Stage B` ويشوف هل البكسل الأصلي `z_xy` سليم؛ لو سليم بيحافظ عليه زي ما هو (فيحفظ التفاصيل)، ولو ضوضاء بيبدله بـ `z_med`."),
    ("س18: إزاي الكود بيتعامل مع صور `Grayscale` و `RGB` مع بعض في نفس الفانكشن؟",
     "كتبنا دالة مساعدة اسمها `apply_channelwise(img, fn_2d)` في `src/section_tasks.py`: بتفحص `img.ndim`؛ لو 2 (`Gray`) بتنفذ `fn_2d` مباشرة، ولو 3 (`RGB`) بتنفذ `fn_2d` على كل قناة (`R`, `G`, `B`) لوحدها وترجّعهم مدمجين بـ `np.stack`."),
]

FUNCTION_SUMMARIES = {
    "_ensure_uint8": "بتتأكد إن مصفوفة الصورة نوعها `uint8` في النطاق `[0, 255]`.",
    "_clip_uint8": "بتقرب القيم العشرية وتقصها في `[0, 255]` وتحولها لـ `uint8`.",
    "_odd_ksize": "بتضمن إن حجم النافذة (`ksize`) دايماً فردي (`3`, `5`, `7`...) عشان يكون في مركز واضح.",
    "apply_channelwise": "بتطبق أي دالة ثنائية الأبعاد على صور `Gray` مباشرة أو على كل قناة من الـ 3 قنوات في `RGB`.",
    "is_binary_image": "بتفحص هل الصورة ثنائية (`Binary`) تحتوي فقط على قيم من `{0, 1, 255}`.",
    "rgb2gray": "تحويل `RGB` إلى `Grayscale` بـ 5 طرق (`luminance`, `weighted_lab`, `average`, `red`, `green`, `blue`).",
    "_otsu_threshold": "حساب أفضل `Threshold` أوتوماتيكياً بطريقة `Otsu` بتعظيم `Between-Class Variance`.",
    "gray2binary": "تحويل `Grayscale` إلى `Binary` (`0` و`255`) بـ `manual` أو `otsu` أو `adaptive`.",
    "rgb2binary": "تحويل `RGB` إلى `Binary` عبر مناداة `rgb2gray` ثم `gray2binary`.",
    "brightness": "تعديل سطوع الصورة (`Gray` أو `RGB`) بجمع `offset` مع `clip` في `[0, 255]`.",
    "negative": "عكس الألوان (`Negative`) لصور `Binary` و`Gray` و`RGB`.",
    "log_transform": "التحويل اللوغاريتمي `s = c * log2(1 + r)` لتفتيح المناطق المظلمة.",
    "inverse_log_root": "التحويل اللوغاريتمي العكسي `s = c * (2^r - 1)` لإبراز المناطق الفاتحة.",
    "gamma_correction": "تصحيح الجاما `s = c * r^gamma` على الصور الرمادية والملونة.",
    "power_transform": "تحويل القوة (`nth-Power`) عبر `gamma_correction`.",
    "root_transform": "تحويل الجذر (`nth-Root`) عبر `gamma_correction` بأس `1/root`.",
    "compute_histogram": "حساب الهيستوجرام (`Gray` قناة واحدة أو `RGB` ثلاث قنوات) بـ `np.bincount`.",
    "contrast_stretching": "شدّ التباين خطياً من `[old_min, old_max]` إلى `[new_min, new_max]` لكل قناة.",
    "histogram_equalization": "معادلة الهيستوجرام من الصفر باستخدام `PDF` ثم `CDF` ثم `LUT`.",
    "pad_image": "عمل `Padding` للصور `Gray` و`RGB` بـ 4 أنظمة (`zero`, `replicate`, `reflect`, `wrap`).",
    "correlation": "تطبيق الـ `2D Spatial Correlation` باستخدام `sliding_window_view` و`np.einsum`.",
    "mean_filter": "فلتر المتوسط (`Box Filter`) لتنعيم الصورة.",
    "weight_filter": "فلتر المتوسط الموزون (ماسك `Lab 5` أو ماسك جاوسي `2D`).",
    "point_detection": "كشف النقاط والحواف بماسك `Laplacian` (مجموعه 0 مع `abs_clip`).",
    "point_sharpening": "زيادة حدة الصورة بماسك `Laplacian Sharpening` (مجموعه 1).",
    "line_detection": "كشف الخطوط في الاتجاهات `H`, `V`, `DL`, `DR`, `ALL` بماسك `Sobel` أو `Robert` من `Lab 5`.",
    "line_sharpening": "تحديد الخطوط في الاتجاهات `H`, `V`, `DL`, `DR` بماسك `Lab 4/5`.",
    "_rank_filter": "محرك فلاتر الترتيب غير الخطية (`min`, `max`, `median`, `midpoint`).",
    "min_filter": "فلتر القيمة الصغرى (يزيل ضوضاء الملح `Salt`).",
    "max_filter": "فلتر القيمة العظمى (يزيل ضوضاء الفلفل `Pepper`).",
    "median_filter": "فلتر الوسيط ثنائي الأبعاد الحقيقي لإزالة `Salt & Pepper`.",
    "midpoint_filter": "فلتر المنتصف `(min + max) / 2` للضوضاء المنتظمة والجاوسية.",
    "fourier_transform": "حساب `2D FFT` وتوسيط الطيف وتجهيز صورة الماجنتيود اللوغاريتمية.",
    "inverse_fourier_transform": "حساب `2D IFFT` للرجوع من مجال التردد للصورة المكانية.",
    "_freq_distance_grid": "حساب مصفوفة المسافة `D(u,v)` من مركز الطيف.",
    "_apply_frequency_filter": "ضرب طيف الصورة في دالة الفلتر `H(u,v)` ثم عمل `IFFT`.",
    "ideal_low_pass_filter": "فلتر `Ideal Low-Pass` في مجال التردد.",
    "ideal_high_pass_filter": "فلتر `Ideal High-Pass` في مجال التردد.",
    "butterworth_low_pass_filter": "فلتر `Butterworth Low-Pass` برتبة `n`.",
    "butterworth_high_pass_filter": "فلتر `Butterworth High-Pass` برتبة `n`.",
    "gaussian_low_pass_filter": "فلتر `Gaussian Low-Pass` بدون `Ringing`.",
    "gaussian_high_pass_filter": "فلتر `Gaussian High-Pass` لإبراز الحواف بنعومة.",
    "geometric_mean_filter": "فلتر المتوسط الهندسي بـ `exp(mean(log(x)))`.",
    "harmonic_mean_filter": "فلتر المتوسط التوافقي `mn / sum(1/g)`.",
    "contraharmonic_mean_filter": "فلتر المتوسط التوافقي العكسي برتبة `Q`.",
    "adaptive_local_noise_filter": "فلتر `Spatial Adaptive Wiener` حسب المتوسط والتباين المحلي.",
    "adaptive_median_filter": "فلتر `Adaptive Median` بمرحلتي `Stage A` و`Stage B` من `Lab 8`.",
    "adaptive_filter": "واجهة موحدة تدعم `local_wiener` و`adaptive_median`.",
    "salt_and_pepper_noise": "إضافة ضوضاء `Salt & Pepper` (`Ps`, `Pp`) أو إزالتها بـ `Adaptive Median`.",
    "uniform_noise": "إضافة ضوضاء منتظمة `U(a, b)` لنسبة `perc` أو إزالتها بـ `Midpoint Filter`.",
    "gaussian_noise": "إضافة ضوضاء جاوسية `N(m, sig^2)` أو إزالتها بـ `Adaptive Local Wiener`.",
    "rayleigh_noise": "إضافة ضوضاء `Rayleigh` أو إزالتها بـ `Adaptive Local Wiener`.",
    "exponential_noise": "إضافة ضوضاء أسّية `Exponential` أو إزالتها بـ `Harmonic Mean`.",
    "gamma_noise": "إضافة ضوضاء `Erlang/Gamma` أو إزالتها بـ `Geometric Mean`.",
    "to_grayscale_luminance": "التحويل الإجباري الموحّد لصور `LPBlur` إلى `Grayscale` بمعادلة السطوع.",
    "enhance_hist_eq": "تطبيق `Histogram Equalization` على لوحة `LPBlur` الرمادية.",
    "enhance_clahe": "تطبيق `CLAHE` على لوحة `LPBlur` الرمادية.",
    "enhance_gamma": "تطبيق `Gamma Correction` مع خيار `auto_low_light`.",
    "enhance_unsharp": "تطبيق `Unsharp Masking` لإبراز حروف اللوحة.",
    "build_motion_psf": "بناء مصفوفة `Motion Blur PSF` بطول `length` وزاوية `angle_deg`.",
    "build_gaussian_psf": "بناء مصفوفة `Gaussian PSF` ثنائية الأبعاد.",
    "enhance_wiener": "تطبيق `Wiener Filter` (الترددي أو المكاني المتكيف).",
    "enhance_gaussian_median": "تطبيق `Median` أو `Gaussian` لتقليل الضوضاء.",
    "enhance_retinex": "تطبيق `Multi-Scale Grayscale Retinex (MSR)` من الـ `Suggested Workflow`.",
    "enhance_combined_pipeline": "مسار استعادة مدمج: `Wiener` خفيف + `Unsharp` + `CLAHE` معتدل.",
    "_prepare_pair": "تجهيز الصورتين كـ `Grayscale float64` بنفس المقاس قبل حساب المقاييس.",
    "compute_mse": "حساب متوسط مربع الخطأ `MSE`.",
    "compute_mae": "حساب متوسط الخطأ المطلق `MAE`.",
    "compute_psnr": "حساب `PSNR` بالـ `dB`.",
    "compute_ssim": "حساب مؤشر التشابه البنيوي `SSIM` بنافذة `11x11`.",
    "compute_edge_similarity": "حساب تشابه حواف `Sobel` (`EdgeSim`).",
    "evaluate_all_metrics": "إرجاع قاموس يجمع `PSNR`, `SSIM`, `MSE`, `MAE`, `EdgeSim`.",
    "is_tesseract_available": "التأكد من وجود ملف `tesseract.exe` على الجهاز.",
    "recognize_plate_ocr": "تشغيل `Tesseract-OCR` على اللوحة بعد تكبيرها `2x` لاستخراج الحروف والأرقام.",
    "char_similarity": "حساب نسبة التشابه بين نصين باستخدام مسافة `Levenshtein`.",
    "launch_gui": "تشغيل النافذة الرئيسية `ImageProcessingGUI` (مع دعم `--smoke-test`).",
}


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
         "تحميل أي صورة (`RGB`/`Gray`/`Binary`)، أو تجربة صور جاهزة، أو تفعيل `Chain Mode` لتطبيق فلتر فوق فلتر، أو حفظ النتيجة.",
         f"`gui_app.py` (`L{gm.get('_tb_load_file','?')}`, `L{gm.get('_tb_reset','?')}`, `L{gm.get('_tb_save_output','?')}`)",
         "`PIL.Image.open` / `_tb_refresh_views`"),
        ("Tab 1 — `1. Conversion`", "`RGB -> Gray` / `Gray -> Binary` / `RGB -> Binary` (`manual`, `otsu`, `adaptive`)",
         "تحويل الصورة بين الأنظمة اللونية مع اختيار طريقة التحويل والـ `Threshold`.",
         f"`gui_app.py` (`_populate_toolbox_controls` `L{gm.get('_populate_toolbox_controls','?')}`)",
         f"`section_tasks.py`: `rgb2gray` (`L{sm.get('rgb2gray','?')}`), `gray2binary` (`L{sm.get('gray2binary','?')}`), `rgb2binary` (`L{sm.get('rgb2binary','?')}`)"),
        ("Tab 1 — `2. Point Processing`", "`Brightness`, `Negative`, `LOG`, `Inverse Log`, `Gamma`, `Power`, `Root`",
         "عمليات على كل بكسل لوحده لصور `Gray` و`RGB` و`Binary`.",
         f"`gui_app.py` (`_tb_apply` `L{gm.get('_tb_apply','?')}`)",
         f"`section_tasks.py`: `brightness` (`L{sm.get('brightness','?')}`), `negative` (`L{sm.get('negative','?')}`), `log_transform` (`L{sm.get('log_transform','?')}`), `gamma_correction` (`L{sm.get('gamma_correction','?')}`)"),
        ("Tab 1 — `3. Histogram`", "`Stretch` (`Min`/`Max`) & `Equalize` + رسم الهيستوجرام المباشر",
         "شدّ التباين خطياً ومعادلة الهيستوجرام بالـ `CDF` مع تحديث الرسم البياني قبل وبعد.",
         f"`gui_app.py` (`_plot_hist_on_ax` `L{gm.get('_plot_hist_on_ax','?')}`)",
         f"`section_tasks.py`: `compute_histogram` (`L{sm.get('compute_histogram','?')}`), `contrast_stretching` (`L{sm.get('contrast_stretching','?')}`), `histogram_equalization` (`L{sm.get('histogram_equalization','?')}`)"),
        ("Tab 1 — `4. Linear Filtering`", "`Padding`, `Correlate (3x3)`, `Mean`, `Weight`, `Point Detect/Sharp`, `Line Detect (Sobel/Robert H/V/DL/DR)`, `Line Sharp`",
         "كل الفلاتر الخطية المكانية بالماسك بما فيها ماسك `3x3` مخصص وكشف الخطوط الأربعة بـ `Sobel` و`Robert`.",
         f"`gui_app.py` (`_tb_apply_custom_corr` `L{gm.get('_tb_apply_custom_corr','?')}`)",
         f"`section_tasks.py`: `pad_image` (`L{sm.get('pad_image','?')}`), `correlation` (`L{sm.get('correlation','?')}`), `line_detection` (`L{sm.get('line_detection','?')}`), `line_sharpening` (`L{sm.get('line_sharpening','?')}`)"),
        ("Tab 1 — `5. Non-linear Filtering`", "`Min`, `Max`, `Median`, `MidPoint` (`ksize` 3 / 5 / 7)",
         "فلاتر الترتيب غير الخطية لإزالة الضوضاء والحفاظ على الحواف على `Gray` و`RGB`.",
         f"`gui_app.py` (`_tb_apply` `L{gm.get('_tb_apply','?')}`)",
         f"`section_tasks.py`: `min_filter` (`L{sm.get('min_filter','?')}`), `max_filter` (`L{sm.get('max_filter','?')}`), `median_filter` (`L{sm.get('median_filter','?')}`), `midpoint_filter` (`L{sm.get('midpoint_filter','?')}`)"),
        ("Tab 1 — `6 & 7. Frequency Domain`", "`FFT`, `IFFT`, `Ideal LP/HP`, `Butter LP/HP (D0, n)`, `Gauss LP/HP`",
         "عرض طيف التردد ثنائي الأبعاد، استرجاع الصورة بـ `IFFT`، وتطبيق الفلاتر الستة في مجال التردد.",
         f"`gui_app.py` (`_tb_apply_fft` `L{gm.get('_tb_apply_fft','?')}`, `_tb_apply_ifft` `L{gm.get('_tb_apply_ifft','?')}`)",
         f"`section_tasks.py`: `fourier_transform` (`L{sm.get('fourier_transform','?')}`), `ideal_low_pass_filter` (`L{sm.get('ideal_low_pass_filter','?')}`), `butterworth_low_pass_filter` (`L{sm.get('butterworth_low_pass_filter','?')}`), `gaussian_low_pass_filter` (`L{sm.get('gaussian_low_pass_filter','?')}`)"),
        ("Tab 1 — `8. Noise (Add & Remove)`", "`Salt & Pepper`, `Uniform`, `Gaussian`, `Rayleigh`, `Exponential`, `Gamma` + زراير `Add` و `Remove`",
         "إضافة أي نوع من الضوضاء الستة ببارامتراتها وإزالتها مباشرة بزر `Remove Noise`.",
         f"`gui_app.py` (`_tb_apply_noise` `L{gm.get('_tb_apply_noise','?')}`)",
         f"`section_tasks.py`: `salt_and_pepper_noise` (`L{sm.get('salt_and_pepper_noise','?')}`) .. `gamma_noise` (`L{sm.get('gamma_noise','?')}`)"),
        ("Tab 1 — `9. Noise Removal Filters`", "`Geometric`, `Harmonic`, `Contraharmonic (Q)`, `Adaptive (Wiener & Median)`",
         "تطبيق فلاتر إزالة الضوضاء المتقدمة على الصور الملونة والرمادية.",
         f"`gui_app.py` (`_tb_apply` `L{gm.get('_tb_apply','?')}`)",
         f"`section_tasks.py`: `geometric_mean_filter` (`L{sm.get('geometric_mean_filter','?')}`), `contraharmonic_mean_filter` (`L{sm.get('contraharmonic_mean_filter','?')}`), `adaptive_filter` (`L{sm.get('adaptive_filter','?')}`)"),
        ("Tab 2 — متصفح لوحات `LPBlur`", "`< Prev` / `Dropdown (500 Test Plates)` / `Next >`",
         "تصفح الـ 500 صورة اختبار حقيقية وتحويل الزوج (`Blurred` + `Sharp GT`) بنفس معادلة `Grayscale Luminance`.",
         f"`gui_app.py` (`_lp_load_index` `L{gm.get('_lp_load_index','?')}`, `_lp_step` `L{gm.get('_lp_step','?')}`)",
         f"`lpblur_enhancement.py`: `to_grayscale_luminance` (`L{lm.get('to_grayscale_luminance','?')}`)"),
        ("Tab 2 — طرق التحسين + `Compare All`", "`Enhancement Dropdown` + `Param1`/`Param2` + `Apply` + `Compare All Methods`",
         "تجربة أي طريقة من الـ 10 طرق أو فتح شاشة مقارنة تعرض كل الطرق جنب بعض على نفس اللوحة.",
         f"`gui_app.py` (`_lp_apply_current` `L{gm.get('_lp_apply_current','?')}`, `_lp_open_compare_all` `L{gm.get('_lp_open_compare_all','?')}`)",
         f"`lpblur_enhancement.py`: `enhance_hist_eq` (`L{lm.get('enhance_hist_eq','?')}`) .. `enhance_combined_pipeline` (`L{lm.get('enhance_combined_pipeline','?')}`)"),
        ("Tab 2 — المقاييس المباشرة والـ `OCR`", "`Live Metrics Card` (`PSNR`/`SSIM`/`MSE`/`EdgeSim`) + `Run OCR Check`",
         "عرض الفرق المباشر بين `Blurred` و `Enhanced` مقابل `Sharp GT`، وتشغيل `Tesseract-OCR` لقراءة الحروف.",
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
        "<th>الجزء في الـ GUI</th><th>العناصر / الزراير</th><th>بيعمل إيه وازاي؟</th>"
        "<th>الهاندلر في GUI</th><th>الفانكشن المرتبطة ومكانها</th>"
        "</tr></thead><tbody>" + "".join(trs) + "</tbody></table>"
    )


def explain_line_arabic(line: str) -> str:
    """Return BiDi-safe Egyptian-Arabic explanation of a single line, its variables & reserved words."""
    s = line.strip()
    if not s:
        return ""
    if s.startswith("#"):
        if set(s) <= {"#", "=", "-", " "}:
            return "فاصل تنظيمي لتقسيم أقسام الملف."
        return format_bidi_ar(f"تعليق توضيحي (`Comment`): {s.lstrip('# ').strip()}")
    if s.startswith('"""') or s.startswith("'''"):
        return format_bidi_ar("توثيق (`Docstring`) يشرح وظيفة الملف أو الدالة.")
    if s.startswith("from __future__ import annotations"):
        return format_bidi_ar("استيراد ميزة `Type Hints` الحديثة في بايثون 3.10 لكتابة أنواع زي `float | None`.")
    if s.startswith("from ") and " import " in s:
        parts = s.split(" import ")
        mod = parts[0].replace("from ", "").strip()
        imp = parts[1].strip()
        return format_bidi_ar(f"كلمة محجوزة `from`/`import`: استيراد `{imp}` من الموديول `{mod}`.")
    if s.startswith("import "):
        return format_bidi_ar(f"كلمة محجوزة `import`: استيراد المكتبة `{s.replace('import ', '').strip()}`.")
    if s.startswith("class "):
        cname = s.split("class ")[1].split("(")[0].split(":")[0].strip()
        return format_bidi_ar(f"كلمة محجوزة `class`: تعريف كلاس جديد اسمه `{cname}`.")
    if s.startswith("def "):
        fname = s.split("def ")[1].split("(")[0].strip()
        summary = FUNCTION_SUMMARIES.get(fname, "دالة لتنفيذ خطوة محددة في المعالجة أو الواجهة.")
        return format_bidi_ar(f"كلمة محجوزة `def`: تعريف الدالة `{fname}` — {summary}")
    if s.startswith("return "):
        expr = s[7:].strip()
        return format_bidi_ar(f"كلمة محجوزة `return`: إنهاء الدالة وإرجاع القيمة `{expr}`.")
    if s == "return":
        return format_bidi_ar("كلمة محجوزة `return`: إنهاء الدالة والرجوع بقيمة `None`.")
    if s.startswith("if __name__"):
        return format_bidi_ar("شرط التشغيل الرئيسي: يتأكد إن الملف شغال مباشرة مش مستورد قبل تشغيل البرنامج.")
    if s.startswith("if "):
        return format_bidi_ar(f"كلمة محجوزة `if`: فحص الشرط `{s[3:].rstrip(':')}` لتنفيذ الكود التابع له لو تحقق.")
    if s.startswith("elif "):
        return format_bidi_ar(f"كلمة محجوزة `elif`: شرط بديل `{s[5:].rstrip(':')}` يتفحص لو الشرط السابق متحققش.")
    if s.startswith("else:"):
        return format_bidi_ar("كلمة محجوزة `else`: المسار الافتراضي لو كل الشروط السابقة متحققتش.")
    if s.startswith("for ") and " in " in s:
        return format_bidi_ar(f"كلمة محجوزة `for`/`in`: حلقة تكرار بتلف على `{s[4:].rstrip(':')}`.")
    if s.startswith("while "):
        return format_bidi_ar(f"كلمة محجوزة `while`: حلقة تكرار شغالة طالما الشرط `{s[6:].rstrip(':')}` متحقق.")
    if s == "break":
        return format_bidi_ar("كلمة محجوزة `break`: الخروج الفوري من حلقة التكرار.")
    if s == "continue":
        return format_bidi_ar("كلمة محجوزة `continue`: تخطي باقي اللفة الحالية والانتقال للعنصر التالي.")
    if s.startswith("try:"):
        return format_bidi_ar("كلمة محجوزة `try`: بداية بلوك مراقبة الأخطاء لحماية البرنامج.")
    if s.startswith("except"):
        return format_bidi_ar(f"كلمة محجوزة `except`: التقاط الخطأ `{s}` ومعالجته بأمان.")
    if s.startswith("finally:"):
        return format_bidi_ar("كلمة محجوزة `finally`: كود بيتنفذ دايماً في النهاية لتنظيف الموارد.")
    if s.startswith("raise "):
        return format_bidi_ar(f"كلمة محجوزة `raise`: إظهار خطأ مقصود `{s[6:]}` عند وجود مدخل غير صالح.")
    if s.startswith("with "):
        return format_bidi_ar(f"كلمة محجوزة `with`: فتح المورد `{s[5:].rstrip(':')}` وإغلاقه تلقائياً.")
    if s.startswith("assert "):
        return format_bidi_ar(f"كلمة محجوزة `assert`: التحقق الإجباري من الشرط `{s[7:]}`.")
    if s == "pass":
        return format_bidi_ar("كلمة محجوزة `pass`: تجاوز بدون تنفيذ إجراء.")

    notes = []
    if " = " in s and not s.startswith(("(", "[", "{")):
        lhs = s.split(" = ", 1)[0].strip()
        notes.append(f"تخزين/تحديث المتغير `{lhs}`")
    if "sliding_window_view" in s:
        notes.append("إنشاء نوافذ محلية `(k, k)` حول كل بكسل بسرعة `Vectorized`")
    if "np.einsum" in s:
        notes.append("ضرب كل نافذة في الماسك وجمع النواتج (`2D Correlation`)")
    if "np.fft.fft2" in s or "np.fft.fftshift" in s:
        notes.append("تحويل الصورة لمجال التردد (`2D FFT`) وتوسيط التردد الصفري")
    if "np.fft.ifft2" in s or "np.fft.ifftshift" in s:
        notes.append("التحويل العكسي (`IFFT`) للرجوع للمجال المكاني")
    if "np.bincount" in s:
        notes.append("حساب تكرار كل درجة لون (`0-255`) لبناء الهيستوجرام")
    if "np.cumsum" in s:
        notes.append("حساب التوزيع التراكمي `CDF`")
    if "np.clip" in s or "_clip_uint8" in s:
        notes.append("قص القيم في `[0, 255]` وتحويلها لـ `uint8`")
    if "np.pad" in s or "pad_image" in s:
        notes.append("عمل `Padding` لحدود الصورة")
    if "cv2.createCLAHE" in s:
        notes.append("إنشاء كائن `CLAHE` لتحسين التباين المحلي")
    if "cv2.GaussianBlur" in s:
        notes.append("تطبيق تنعيم جاوسي (`GaussianBlur`)")
    if "cv2.Sobel" in s:
        notes.append("حساب تدرج الحواف `Sobel`")
    if "cv2.imread" in s or "Image.open" in s:
        notes.append("قراءة ملف الصورة من الهارد")
    if "ttk.Button" in s:
        notes.append("إنشاء زرار في الـ `GUI` وربطه بدالة التنفيذ `command`")
    if "ttk.Combobox" in s:
        notes.append("إنشاء قائمة منسدلة (`Dropdown`) في الـ `GUI`")
    if "ttk.Spinbox" in s or "ttk.Entry" in s:
        notes.append("إنشاء خانة إدخال لتعديل البارامترات")
    if "ttk.Labelframe" in s:
        notes.append("إنشاء صندوق بعنوان لتنظيم مجموعة فلاتر")
    if "ttk.Treeview" in s:
        notes.append("إنشاء/تحديث الجدول التفاعلي لنتايج الـ 500 صورة")
    if "lambda " in s:
        notes.append("استخدام `lambda` لتمرير الدالة والبارامترات للزرار وقت الضغط فقط")
    if ".pack(" in s:
        notes.append("تثبيت وترتيب عنصر الواجهة داخل الإطار")
    if ".imshow(" in s or ".plot(" in s:
        notes.append("رسم الصورة أو المنحنى على لوحة `Matplotlib`")
    if "subprocess.run" in s:
        notes.append("تشغيل أداة خارجية (`Tesseract-OCR` أو `Chrome`) من بايثون")

    if notes:
        return format_bidi_ar("؛ ".join(notes) + ".")
    return format_bidi_ar("تكملة معاملات أو استدعاء دالة ضمن البلوك البرمجي الحالي.")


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


def build_file_walkthrough_html(rel_path: str, file_title_ar: str) -> str:
    full_path = PROJECT_DIR / rel_path
    src_text = full_path.read_text(encoding="utf-8")
    lines = src_text.splitlines()
    tree = ast.parse(src_text)
    conn = extract_function_connections(tree)

    cards_html = []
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
            raw_desc = FUNCTION_SUMMARIES.get(fn.name, (ast.get_docstring(fn) or "دالة مساعدة داخل الكلاس/الملف.").splitlines()[0])
            sig = f"{fn.name}({', '.join(args)})"
            cards_html.append(
                f"<div class='fn-card'>"
                f"<div class='fn-head'><bdi class='en' dir='ltr'><strong>{html.escape(sig)}</strong></bdi>"
                f" <span class='badge'>Line {fn.lineno}–{fn.end_lineno}</span></div>"
                f"<div><strong>الوظيفة:</strong> {format_bidi_ar(raw_desc)}</div>"
                f"<div><strong>أهم الـ Variables:</strong> <bdi class='en' dir='ltr'>{html.escape(', '.join(vars_used[:12]) or '—')}</bdi></div>"
                f"<div><strong>بتنادي / مرتبطة بـ:</strong> <bdi class='en' dir='ltr'>{html.escape(', '.join(calls[:10]) or '—')}</bdi></div>"
                f"</div>"
            )

    line_rows = []
    for lineno, raw in enumerate(lines, start=1):
        if not raw.strip():
            continue
        expl = explain_line_arabic(raw)
        line_rows.append(
            f"<tr>"
            f"<td class='lno'>{lineno}</td>"
            f"<td class='code-cell'><code>{html.escape(raw)}</code></td>"
            f"<td class='expl-cell'>{expl}</td>"
            f"</tr>"
        )

    return f"""
    <section class="file-section">
      <h2>📄 شرح ملف <bdi class="en" dir="ltr">{html.escape(rel_path)}</bdi> — {format_bidi_ar(file_title_ar)}</h2>
      <h3>ملخص الفانكشنز وعلاقاتها والـ Variables:</h3>
      <div class="cards-grid">{''.join(cards_html)}</div>
      <h3>الشرح التفصيلي للكود سطر بسطر (Line-by-Line):</h3>
      <table class="code-table">
        <thead><tr><th style="width:42px">#</th><th style="width:46%">الكود (Python)</th><th>الشرح والـ Variables والـ Reserved Words</th></tr></thead>
        <tbody>{''.join(line_rows)}</tbody>
      </table>
    </section>
    """


def main() -> None:
    overall = read_csv_rows(RESULTS_DIR / "performance_comparison_table.csv")
    lighting = read_csv_rows(RESULTS_DIR / "low_vs_normal_light_comparison.csv")
    ocr = read_csv_rows(RESULTS_DIR / "ocr_readability_comparison.csv")
    stats = json.loads((RESULTS_DIR / "degradation_stats.json").read_text(encoding="utf-8"))
    params = json.loads((RESULTS_DIR / "tuning_best_params.json").read_text(encoding="utf-8"))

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
        for q, a in DEFENSE_QA
    )

    gui_table = build_gui_map_table()

    walkthroughs = "".join([
        build_file_walkthrough_html("main.py", "نقطة تشغيل المشروع في `PyCharm`"),
        build_file_walkthrough_html("src/section_tasks.py", "كل الـ 37 فانكشن من شيت السكاشن (`Gray` / `RGB` / `Binary`)"),
        build_file_walkthrough_html("src/lpblur_enhancement.py", "طرق تحسين لوحات العربيات بالـ `Grayscale` لبروجكت `LPBlur`"),
        build_file_walkthrough_html("src/metrics_and_ocr.py", "حساب المقاييس `PSNR` / `SSIM` / `MSE` / `MAE` / `EdgeSim` والـ `OCR`"),
        build_file_walkthrough_html("src/gui_app.py", "واجهة الـ `Desktop GUI` بالكامل (`Tab 1` + `Tab 2`)"),
        build_file_walkthrough_html("scripts/prepare_lpblur_dataset.py", "اسكريبت فك وتقسيم داتا سيت `LPBlur` (`100 tuning` + `500 test`)"),
        build_file_walkthrough_html("scripts/run_lpblur_evaluation.py", "اسكريبت ضبط البارامترات وتقييم الـ 500 صورة والـ `OCR`"),
        build_file_walkthrough_html("scripts/generate_deliverables.py", "اسكريبت توليد التقرير النهائي والـ `PowerPoint` والنوتبوك"),
    ])

    slides_guide = [
        ("Slide 1", "صفحة العنوان: اسم المشروع والجامعة والداتا سيت (`LPBlur`, 600 زوج صور)."),
        ("Slide 2", "وصف المشكلة والأهداف والقيود الخمسة (`Grayscale`, >= 4 طرق, `Sharp GT`, عدم استخدام `test` في الـ `tuning`)."),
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
<title>الدليل الشامل لمناقشة بروجكت Image Processing والـ GUI والتقرير والكود سطر بسطر</title>
<style>
  @page {{ size: A4; margin: 13mm 11mm; }}
  html, body {{ direction: rtl; text-align: right; font-family: 'Segoe UI', Tahoma, Arial, sans-serif; color: #1a202c; line-height: 1.55; font-size: 10pt; margin: 0; padding: 0; }}
  .cover {{ background: #1a365d; color: #ffffff; padding: 26px 22px; border-radius: 8px; margin-bottom: 16px; }}
  .cover h1 {{ margin: 0 0 8px 0; font-size: 20pt; color: #ffffff; border: none; }}
  .cover p {{ margin: 4px 0; color: #e2e8f0; font-size: 10.5pt; }}
  h2 {{ color: #1a365d; border-bottom: 2.5px solid #2b6cb0; padding-bottom: 4px; margin-top: 20px; font-size: 14pt; page-break-after: avoid; }}
  h3 {{ color: #2b6cb0; margin-top: 13px; font-size: 11pt; page-break-after: avoid; }}
  p, li, div {{ direction: rtl; text-align: right; }}
  bdi.en {{
    direction: ltr;
    unicode-bidi: isolate;
    display: inline-block;
    font-family: Consolas, 'Courier New', monospace;
    background: #edf2f7;
    color: #1a365d;
    padding: 0 4px;
    border-radius: 3px;
    font-size: 0.9em;
    margin: 0 1px;
  }}
  .tip-box {{ background: #ebf8ff; border-right: 4px solid #2b6cb0; padding: 10px 14px; border-radius: 4px; margin: 10px 0; }}
  table {{ width: 100%; border-collapse: collapse; margin: 8px 0 14px; font-size: 8.6pt; }}
  th, td {{ border: 1px solid #cbd5e0; padding: 5px 6px; vertical-align: top; text-align: right; direction: rtl; }}
  th {{ background: #2b6cb0; color: #ffffff; font-weight: bold; }}
  th.ltr-th, td.ltr-td {{ direction: ltr; text-align: left; font-family: Consolas, 'Segoe UI', monospace; }}
  tr:nth-child(even) {{ background: #f7fafc; }}
  .qa-card {{ background: #f8fafc; border: 1px solid #cbd5e0; border-right: 4px solid #2f855a; border-radius: 5px; padding: 8px 11px; margin-bottom: 8px; page-break-inside: avoid; }}
  .qa-q {{ font-weight: bold; color: #1a365d; margin-bottom: 3px; font-size: 9.5pt; }}
  .qa-a {{ color: #2d3748; font-size: 9pt; }}
  .fn-card {{ background: #f8fafc; border: 1px solid #cbd5e0; border-right: 4px solid #2b6cb0; border-radius: 5px; padding: 7px 10px; margin-bottom: 7px; font-size: 8.8pt; page-break-inside: avoid; }}
  .fn-head {{ margin-bottom: 3px; color: #1a365d; }}
  .badge {{ background: #2b6cb0; color: #fff; font-size: 7.5pt; padding: 1px 6px; border-radius: 10px; margin-right: 6px; direction: ltr; display: inline-block; }}
  .code-table {{ table-layout: fixed; font-size: 7.7pt; }}
  .code-table td.lno {{ text-align: center; color: #718096; font-family: Consolas, monospace; background: #edf2f7; direction: ltr; }}
  .code-table td.code-cell {{ direction: ltr; text-align: left; font-family: Consolas, 'Courier New', monospace; background: #1e293b; color: #f8fafc; word-wrap: break-word; white-space: pre-wrap; padding: 3px 5px; }}
  .code-table td.expl-cell {{ direction: rtl; text-align: right; padding: 4px 6px; }}
  .file-section {{ page-break-before: always; }}
</style>
</head>
<body>
  <div class="cover">
    <h1>📘 الدليل الشامل لمناقشة بروجكت Image Processing والـ GUI والتقرير</h1>
    <p>كلية الحاسبات والذكاء الاصطناعي (FCAI) — جامعة بنها | خريف 2026–2027</p>
    <p>مغطي كل حتة في المشروع: خريطة الملفات + التقرير النهائي والنتايج والأرقام + الـ PowerPoint + 18 سؤال مناقشة + قاموس بايثون + خريطة الـ GUI حتة حتة + شرح كل ملف كود سطر بسطر!</p>
  </div>

  <div class="tip-box">
    <strong>🗺️ إزاي تستخدم الدليل ده بسرعة قبل وأثناء المناقشة:</strong><br>
    1️⃣ لو المعيدة سألت عن <strong>التقرير أو الأرقام أو الـ PowerPoint</strong> → افتح <strong>القسم 2</strong>.<br>
    2️⃣ لو سألت <strong>سؤال نظري أو فخ في المناقشة</strong> (زي ليه `PSNR` قل مع `HistEq`) → افتح <strong>القسم 3 (بنك الأسئلة)</strong>.<br>
    3️⃣ لو سألت <strong>"الزرار ده في الـ GUI مربوط بانهي فانكشن ومكانها فين؟"</strong> → افتح <strong>القسم 5 (خريطة الـ GUI)</strong>.<br>
    4️⃣ لو فتحت أي ملف في `PyCharm` وشاورت على <strong>سطر معين أو Variable أو Reserved Word</strong> → افتح <strong>القسم 4 و 6</strong> واقرأ نفس رقم السطر!
  </div>

  <h2>1️⃣ خريطة المشروع بالكامل وطريقة التشغيل في PyCharm</h2>
  <p>{format_bidi_ar("افتح فولدر `Project` في `PyCharm` واضغط زر التشغيل الأخضر `Run Project GUI` (بيشغل `main.py` على `Python 3.10`)، أو اضغط دبل كليك على `run_gui.bat`.")}</p>
  <table>
    <thead><tr><th>الملف / الفولدر</th><th>وظيفته في المشروع</th><th>مربوط بإيه؟</th></tr></thead>
    <tbody>
      <tr><td class="ltr-td"><strong>.idea/</strong></td><td>{format_bidi_ar("إعدادات `PyCharm` الجاهزة (`Python 3.10 SDK` + زراير `Run Project GUI` و`Run LPBlur Evaluation`).")}</td><td>{format_bidi_ar("مربوطة بـ `main.py` و`scripts/run_lpblur_evaluation.py`.")}</td></tr>
      <tr><td class="ltr-td"><strong>main.py</strong></td><td>{format_bidi_ar("نقطة تشغيل المشروع الأساسية في `PyCharm`.")}</td><td>{format_bidi_ar("ينادي `src.gui_app.launch_gui()`.")}</td></tr>
      <tr><td class="ltr-td"><strong>src/gui_app.py</strong></td><td>{format_bidi_ar("الواجهة الرسومية بـ 2 تبويب (`Tab 1`: الـ 37 فانكشن، `Tab 2`: بروجكت `LPBlur`).")}</td><td>{format_bidi_ar("ينادي `section_tasks.py` و`lpblur_enhancement.py` و`metrics_and_ocr.py` ويقرأ `results/*.csv`.")}</td></tr>
      <tr><td class="ltr-td"><strong>src/section_tasks.py</strong></td><td>{format_bidi_ar("كل الـ 37 فانكشن المطلوبة في `Tasks - Sheet1.pdf` (`Gray`, `RGB`, `Binary`).")}</td><td>{format_bidi_ar("مكتبة مستقلة مبنية بـ `NumPy` + `sliding_window_view`.")}</td></tr>
      <tr><td class="ltr-td"><strong>src/lpblur_enhancement.py</strong></td><td>{format_bidi_ar("كل طرق تحسين لوحات العربيات بالـ `Grayscale` (6 طرق أساسية + `Retinex MSR` + `Combined`).")}</td><td>{format_bidi_ar("يستخدم `cv2`, `numpy`, و`src/section_tasks.py`.")}</td></tr>
      <tr><td class="ltr-td"><strong>src/metrics_and_ocr.py</strong></td><td>{format_bidi_ar("حساب `MSE`, `PSNR`, `SSIM`, `MAE`, `EdgeSim` + تشغيل `Tesseract-OCR`.")}</td><td>{format_bidi_ar("يستخدم `cv2`, `numpy`, و`tesseract.exe`.")}</td></tr>
      <tr><td class="ltr-td"><strong>dataset/LPBlur_subset/</strong></td><td>{format_bidi_ar("600 زوج صور حقيقي من `LPBlur`: مجلد `tuning` (100 زوج للضبط) + مجلد `test` (500 زوج للاختبار).")}</td><td>{format_bidi_ar("جهزه `scripts/prepare_lpblur_dataset.py` بدون أي تداخل.")}</td></tr>
      <tr><td class="ltr-td"><strong>results/</strong></td><td>{format_bidi_ar("كل جداول الـ `CSV`، الرسومات البيانية، و12 مقارنة بصرية في `visual_comparisons/`.")}</td><td>{format_bidi_ar("أنتجه `scripts/run_lpblur_evaluation.py` ويعرضه الـ `GUI` والتقرير.")}</td></tr>
      <tr><td class="ltr-td"><strong>Final_Report.pdf/.html/.md</strong></td><td>{format_bidi_ar("التقرير النهائي الكامل للتسليم (8 أقسام تغطي كل متطلبات `image student project 27.pdf`).")}</td><td>{format_bidi_ar("أنتجه `scripts/generate_deliverables.py` من أرقام `results/`.")}</td></tr>
      <tr><td class="ltr-td"><strong>LPBlur_Project_Presentation.pptx</strong></td><td>{format_bidi_ar("برزنتيشن `PowerPoint` من 12 سلايد جاهز للعرض.")}</td><td>{format_bidi_ar("أنتجه `scripts/generate_deliverables.py` بالصور والجداول الحقيقية.")}</td></tr>
    </tbody>
  </table>

  <h2>2️⃣ شرح التقرير النهائي والنتايج والأرقام والـ PowerPoint (للمناقشة)</h2>
  <div class="tip-box">
    <strong>📊 ملخص تحليل تدهور داتا سيت LPBlur (500 صورة اختبار حقيقية):</strong><br>
    {format_bidi_ar(f"عدد الصور المظلمة (`Low-Light < 85`): {stats.get('low_light_count', 0)} صورة | الصور الطبيعية (`Normal-Light`): {stats.get('normal_light_count', 0)} صورة | متوسط سطوع المهزوزة `{stats.get('blur_mean_intensity', 0):.1f}` مقابل الحادة `{stats.get('sharp_mean_intensity', 0):.1f}` | انخفاض حدة الحواف (`Laplacian Variance Drop`): `{stats.get('sharpness_drop_pct', 0):.1f}%`.")}
  </div>

  <h3>أ) جدول النتايج الإجمالي على الـ 500 صورة اختبار (`performance_comparison_table.csv`)</h3>
  {build_ltr_data_table(overall)}
  <p>{format_bidi_ar("قراءة سريعة للأرقام: فلتر `Wiener Filter (Spatial)` حقق أعلى `PSNR` (`22.63 dB`) وأعلى `SSIM` (`0.7035`) وأقل `MAE` (`16.68`)، يليه `Median Filter` و`Gaussian Filter` و`Gamma Correction` (التي حققت أقل `MSE` = `572.71`). أما `CLAHE` فحققت أعلى حفظ للحواف (`EdgeSim = 0.7537`). بينما `Histogram Equalization` و`Retinex (MSR)` رفعتا التباين البصري بقوة لكنهما غيرتا متوسط الإضاءة العام عن الصورة الأصلية فانخفضت قيمة `PSNR`.")}</p>

  <h3>ب) جدول المقارنة بين الإضاءة المظلمة والعادية (`low_vs_normal_light_comparison.csv`)</h3>
  {build_ltr_data_table(lighting)}

  <h3>ج) جدول تقييم قراءة الحروف بـ Tesseract-OCR (`ocr_readability_comparison.csv`)</h3>
  {build_ltr_data_table(ocr)}

  <h3>د) خريطة الـ 12 سلايد في برزنتيشن `LPBlur_Project_Presentation.pptx`</h3>
  <table>
    <thead><tr><th style="width:15%">السلايد</th><th>محتواها وإيه اللي تقوله عليها قدام المعيدة/الدكتور</th></tr></thead>
    <tbody>{slides_rows}</tbody>
  </table>

  <section class="file-section">
    <h2>3️⃣ بنك أسئلة المناقشة المتوقعة وإجاباتها النموذجية (18 سؤال وجواب)</h2>
    {qa_cards}
  </section>

  <section class="file-section">
    <h2>4️⃣ قاموس الكلمات المحجوزة في بايثون (`Reserved Words`) وأهم دوال المكتبات</h2>
    <h3>أ) الكلمات المحجوزة والرموز الخاصة في الكود</h3>
    <table>
      <thead><tr><th style="width:26%">الكلمة المحجوزة / الرمز</th><th>بتعمل إيه في الكود؟</th></tr></thead>
      <tbody>{kw_rows}</tbody>
    </table>
    <h3>ب) أهم دوال `NumPy` و `OpenCV` و `Tkinter` المستخدمة</h3>
    <table>
      <thead><tr><th style="width:32%">الدالة / الكلاس</th><th>وظيفتها في البروجكت</th></tr></thead>
      <tbody>{api_rows}</tbody>
    </table>
  </section>

  <section class="file-section">
    <h2>5️⃣ دليل الـ GUI حتة حتة (كل زرار، إزاي شغال، والفانكشن المرتبطة بيه ومكانها)</h2>
    {gui_table}
  </section>

  {walkthroughs}
</body>
</html>
"""
    html_path = PROJECT_DIR / "Project_and_GUI_Complete_Guide.html"
    pdf_path = PROJECT_DIR / "Project_and_GUI_Complete_Guide.pdf"
    html_path.write_text(html_content, encoding="utf-8")
    print(f"Wrote BiDi-safe HTML guide: {html_path} ({html_path.stat().st_size} bytes)")

    chrome = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    browser = chrome if chrome.is_file() else edge
    if not browser.is_file():
        raise RuntimeError("Neither Chrome nor Edge found for headless PDF export.")

    cmd = [
        str(browser),
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path.resolve()}",
        html_path.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if res.returncode != 0 or not pdf_path.is_file():
        raise RuntimeError(f"PDF export failed (rc={res.returncode}): {res.stderr}")
    print(f"Generated BiDi-safe PDF guide: {pdf_path} ({pdf_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
