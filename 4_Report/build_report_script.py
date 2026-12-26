"""Build the updated AWPS-Vision course report (.docx)."""
import re
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Cm, RGBColor, Inches

FIG = "/tmp/ip/figs/"
OUT = "/tmp/ip/AWPS-Vision_Course_Report_updated.docx"

# ----------------------------------------------------------------- references
REFS = [
    ("yolo", 'J. Redmon, S. Divvala, R. Girshick and A. Farhadi, "You Only Look Once: Unified, Real-Time Object Detection," in Proc. CVPR, 2016.'),
    ("ultra", 'Ultralytics, "Ultralytics YOLO (YOLOv8, YOLO11, YOLO26) documentation," https://docs.ultralytics.com.'),
    ("coco", 'T.-Y. Lin et al., "Microsoft COCO: Common Objects in Context," in Proc. ECCV, 2014.'),
    ("lvis", 'A. Gupta, P. Dollár and R. Girshick, "LVIS: A Dataset for Large Vocabulary Instance Segmentation," in Proc. CVPR, 2019.'),
    ("oi", 'A. Kuznetsova et al., "The Open Images Dataset V4," International Journal of Computer Vision, 2020.'),
    ("o365", 'S. Shao et al., "Objects365: A Large-Scale, High-Quality Dataset for Object Detection," in Proc. ICCV, 2019.'),
    ("vidvip", 'T. Baba, "VIDVIP: Dataset for Object Detection for Visually Impaired People," Tokyo Metropolitan University, https://github.com/TetsuakiBaba/VIDVIP.'),
    ("rdd", 'D. Arya et al., "RDD2022: A Multi-National Image Dataset for Automatic Road Damage Detection," arXiv:2209.08538, 2022.'),
    ("cdset", '"CDSet: Crosswalk DataSet for Zebra Crossing Detection," Zenodo, record 8289874, https://zenodo.org/records/8289874.'),
    ("cocotext", 'A. Veit et al., "COCO-Text: Dataset and Benchmark for Text Detection and Recognition in Natural Images," arXiv:1601.07140, 2016.'),
    ("hiertext", 'S. Long et al., "Towards End-to-End Unified Scene Text Detection and Layout Analysis," in Proc. CVPR, 2022 (HierText).'),
    ("phash", 'C. Zauner, "Implementation and Benchmarking of Perceptual Image Hash Functions," Master\'s thesis, Upper Austria University of Applied Sciences, 2010.'),
    ("pertuz", 'S. Pertuz, D. Puig and M. A. Garcia, "Analysis of Focus Measure Operators for Shape-from-Focus," Pattern Recognition, vol. 46, no. 5, 2013.'),
    ("clahe", 'K. Zuiderveld, "Contrast Limited Adaptive Histogram Equalization," in Graphics Gems IV, Academic Press, 1994.'),
    ("db", 'M. Liao, Z. Wan, C. Yao, K. Chen and X. Bai, "Real-Time Scene Text Detection with Differentiable Binarization," in Proc. AAAI, 2020.'),
    ("ctc", 'A. Graves et al., "Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks," in Proc. ICML, 2006.'),
    ("crnn", 'B. Shi, X. Bai and C. Yao, "An End-to-End Trainable Neural Network for Image-Based Sequence Recognition (CRNN)," IEEE TPAMI, 2017.'),
    ("svtr", 'Y. Du et al., "SVTR: Scene Text Recognition with a Single Visual Model," in Proc. IJCAI, 2022.'),
    ("ppocr", 'PaddlePaddle Authors, "PaddleOCR 3.0 Technical Report (PP-OCRv5)," 2025, https://github.com/PaddlePaddle/PaddleOCR.'),
    ("evarest", 'H. Hassan, A. El-Mahdy and M. E. Hussein, "Arabic Scene Text Recognition in the Deep Learning Era: Analysis on a Novel Dataset," IEEE Access, 2021 (EvArEST).'),
    ("calib", 'C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger, "On Calibration of Modern Neural Networks," in Proc. ICML, 2017.'),
    ("textocr", 'A. Singh et al., "TextOCR: Towards Large-Scale End-to-End Reasoning for Arbitrary-Shaped Scene Text," in Proc. CVPR, 2021.'),
    ("cord", 'S. Park et al., "CORD: A Consolidated Receipt Dataset for Post-OCR Parsing," NeurIPS Workshop on Document Intelligence, 2019.'),
    ("bert", 'J. Devlin, M.-W. Chang, K. Lee and K. Toutanova, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding," in Proc. NAACL, 2019.'),
    ("trocr", 'M. Li et al., "TrOCR: Transformer-based Optical Character Recognition with Pre-trained Models," in Proc. AAAI, 2023.'),
    ("vit", 'A. Dosovitskiy et al., "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale," in Proc. ICLR, 2021.'),
    ("arabert", 'W. Antoun, F. Baly and H. Hajj, "AraBERT: Transformer-based Model for Arabic Language Understanding," in Proc. OSACT Workshop, LREC, 2020.'),
    ("postocr", 'T. T. H. Nguyen, A. Jatowt, M. Coustaty and A. Doucet, "Survey of Post-OCR Processing Approaches," ACM Computing Surveys, 2021.'),
    ("trt", 'NVIDIA, "TensorRT: High-Performance Deep Learning Inference SDK," https://developer.nvidia.com/tensorrt.'),
    ("piper", 'Rhasspy, "Piper: A Fast, Local Neural Text-to-Speech System," https://github.com/rhasspy/piper.'),
    ("emeet", 'EMEET, "SmartCam C960 4K — product specifications," https://emeet.com/products/webcam-c960-4k.'),
]
RNUM = {k: i + 1 for i, (k, _) in enumerate(REFS)}


def cite(text):
    return re.sub(r"\{(\w+)\}", lambda m: f"[{RNUM[m.group(1)]}]", text)


# ----------------------------------------------------------------- document helpers
doc = Document()
st = doc.styles["Normal"]
st.font.name = "Calibri"; st.font.size = Pt(11)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
st.paragraph_format.space_after = Pt(6); st.paragraph_format.line_spacing = 1.1
for lvl, size in ((1, 15), (2, 12.5), (3, 11.5)):
    h = doc.styles[f"Heading {lvl}"]
    h.font.name = "Calibri"; h.font.size = Pt(size); h.font.bold = True
    h.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    h.element.rPr.rFonts.set(qn("w:asciiTheme"), "") if False else None
    h.paragraph_format.space_before = Pt(12 if lvl == 1 else 8); h.paragraph_format.space_after = Pt(4)
    h.paragraph_format.keep_with_next = True

sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.2); sec.top_margin = sec.bottom_margin = Cm(2.0)
TEXT_W = 21.0 - 4.4


def P(text="", bold=False, italic=False, align=None, size=None, style=None, after=None):
    p = doc.add_paragraph(style=style)
    add_runs(p, cite(text), bold, italic, size)
    if align == "c": p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if align == "j": p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if after is not None: p.paragraph_format.space_after = Pt(after)
    return p


def add_runs(p, text, bold=False, italic=False, size=None):
    # **bold** and `code` inline markup
    for part in re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text):
        if not part: continue
        if part.startswith("**"):
            r = p.add_run(part[2:-2]); r.bold = True
        elif part.startswith("`"):
            r = p.add_run(part[1:-1]); r.font.name = "Consolas"; r.font.size = Pt(9.5)
        else:
            r = p.add_run(part); r.bold = bold
        r.italic = italic or r.italic
        if size and not part.startswith("`"): r.font.size = Pt(size)
    return p


def H(text, lvl):
    return doc.add_heading(text, lvl)


def bullets(items, style="List Bullet"):
    for it in items:
        p = doc.add_paragraph(style=style)
        add_runs(p, cite(it)); p.paragraph_format.space_after = Pt(3)


def numbered(items):
    for i, it in enumerate(items, 1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.9); p.paragraph_format.first_line_indent = Cm(-0.6)
        p.paragraph_format.space_after = Pt(3)
        add_runs(p, f"{i}.  " + cite(it))


def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hexcolor)
    tcPr.append(sh)


def table(header, rows, widths=None, size=9.5):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]; c.text = ""
        add_runs(c.paragraphs[0], h, bold=True, size=size); shade(c, "D9E2F3")
    for r in rows:
        cells = t.add_row().cells
        for i, v in enumerate(r):
            cells[i].text = ""
            add_runs(cells[i].paragraphs[0], cite(str(v)), size=size)
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                p.paragraph_format.space_after = Pt(1); p.paragraph_format.line_spacing = 1.0
    if widths:
        t.autofit = False
        grid = t._tbl.tblGrid
        for i, gc in enumerate(grid.findall(qn("w:gridCol"))):
            gc.set(qn("w:w"), str(int(widths[i] * 567)))
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    # repeat header row
    trPr = t.rows[0]._tr.get_or_add_trPr(); th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true"); trPr.append(th)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def code(text, caption=None):
    if caption:
        c = P(caption, bold=True, size=9.5, after=2); c.paragraph_format.keep_with_next = True
    t = doc.add_table(rows=1, cols=1); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = t.rows[0].cells[0]; shade(cell, "F4F6F8"); cell.width = Cm(TEXT_W)
    cell.text = ""
    lines = text.strip("\n").split("\n")
    p = cell.paragraphs[0]
    for i, ln in enumerate(lines):
        r = p.add_run(ln); r.font.name = "Consolas"; r.font.size = Pt(7.5)
        r._element.rPr.rFonts.set(qn("w:hAnsi"), "Consolas")
        if i < len(lines) - 1: r.add_break()
    p.paragraph_format.space_after = Pt(0); p.paragraph_format.line_spacing = 1.0
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


FIGN = [0]


def figure(path, caption, width_cm=TEXT_W):
    FIGN[0] += 1
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(path, width=Cm(width_cm)); p.paragraph_format.keep_with_next = True
    c = P(f"**Figure {FIGN[0]}** — " + caption, size=9.5, align="j", after=10)
    return FIGN[0]


def pre(text, caption):
    """ASCII diagram block."""
    code(text)
    FIGN[0] += 1
    P(f"**Figure {FIGN[0]}** — {caption}", size=9.5, align="c", after=10)


def field(paragraph, instr):
    r = paragraph.add_run()
    b = OxmlElement("w:fldChar"); b.set(qn("w:fldCharType"), "begin")
    i = OxmlElement("w:instrText"); i.set(qn("xml:space"), "preserve"); i.text = instr
    s = OxmlElement("w:fldChar"); s.set(qn("w:fldCharType"), "separate")
    t = OxmlElement("w:t"); t.text = "1"
    e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), "end")
    r._r.append(b); r._r.append(i); r._r.append(s); r._r.append(t); r._r.append(e)


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


# ----------------------------------------------------------------- header / footer
sec.different_first_page_header_footer = True
hp = sec.header.paragraphs[0]; hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
r = hp.add_run("AWPS-Vision — Image Processing Course Project Report"); r.font.size = Pt(8.5); r.font.color.rgb = RGBColor(0x59, 0x59, 0x59)
fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
fp.add_run("Page ").font.size = Pt(9); field(fp, "PAGE"); fp.add_run(" of ").font.size = Pt(9); field(fp, "NUMPAGES")

# ----------------------------------------------------------------- title page
for line, sz, b in [("Arab Academy for Science, Technology and Maritime Transport", 13, True),
                    ("College of Engineering and Technology", 12, False),
                    ("Department of Computer Engineering", 12, False)]:
    P(line, bold=b, size=sz, align="c", after=2)
for _ in range(3): P("")
P("Image Processing — Course Project", size=14, align="c", after=2)
P("Project Report: Proposal, Data Preparation and Initial Implementation", size=13, align="c", after=18)
P("AWPS-Vision", bold=True, size=26, align="c", after=6)
P("Real-Time Scene Perception and Bilingual (Arabic–English)", size=14, align="c", after=0)
P("Text Reading for Visually Impaired Users", size=14, align="c", after=0)
P("Using a 4K Camera and a GPU-Equipped Laptop", size=14, align="c", after=24)
P("Prepared by", bold=True, size=12, align="c", after=4)
team = [("1", "Omar Mohamed Sayed Marei", "221006748"), ("2", "Omar Saleh", "221006277"), ("3", "Omar Khaled", "221006032"),
        ("4", "Seif Tarek", "221006919"), ("5", "Mohamed Tamer", "221004807")]
t = table(["No.", "Student Name", "Student ID"], team, widths=[1.5, 8, 4], size=11)
P("")
P("Submitted to", bold=True, size=12, align="c", after=4)
P("Dr. Waled Fakhr — Course Instructor", size=12, align="c", after=0)
P("Eng. Sameh Kalach — Teaching Assistant", size=12, align="c", after=24)
P("December 2026", size=12, align="c")
page_break()

# ----------------------------------------------------------------- TOC
P("Table of Contents", bold=True, size=15)
tp = doc.add_paragraph(); field(tp, 'TOC \\o "1-2" \\h \\z \\u')
page_break()

# ----------------------------------------------------------------- abstract
H("Abstract", 1)
P("People who are blind or have low vision face two daily information gaps: they cannot see what is around them "
  "(people, vehicles, obstacles and objects) and they cannot read the text around them (signs, product labels, "
  "medicine boxes, receipts and documents). In Egypt the second gap is harder because public text mixes Arabic and "
  "English, a combination that most assistive tools handle poorly.", align="j")
P("We propose AWPS-Vision, an offline assistive vision system that runs on a GPU-equipped laptop connected to an "
  "EMEET SmartCam C960 4K camera. It has two subsystems: an object detector that finds safety-relevant and everyday "
  "objects, and a bilingual OCR reader that reads Arabic, English and mixed text aloud. The high resolution of the 4K "
  "sensor is exploited directly: the scene is analysed on a down-scaled stream for speed, while text is cropped from "
  "the full 3840×2160 frame so that it keeps enough pixels to be recognised.", align="j")
P("This report presents the planned system together with the work completed on the detector: the data preprocessing "
  "pipeline (format conversion and class harmonisation, image-quality validation, perceptual-hash de-duplication and "
  "grouped splitting, teacher pseudo-labelling, class rebalancing, letterboxing and augmentation), visualisations of "
  "the resulting dataset, and an initial implementation — a 47-class YOLO26n detector trained with transfer learning "
  "on about 102k public images, which reaches mAP50 = 0.458 and mAP50-95 = 0.324 on an 11,373-image validation set. "
  "For OCR, two approaches will be built and compared: (A) DB text detection with fine-tuned Arabic and English CTC "
  "recognisers (PP-OCRv5), and (B) a BERT-based approach. The guiding principle is “say less, but never say "
  "something false”.", align="j")
P("**Keywords:** image processing, assistive technology, 4K imaging, data preprocessing, perceptual hashing, object "
  "detection, YOLO, transfer learning, scene text recognition, Arabic OCR, CTC, GPU inference.")

# ----------------------------------------------------------------- 1
H("1. Introduction", 1)
H("1.1 Background", 2)
P("According to the World Health Organization, at least 2.2 billion people worldwide live with a near or distance "
  "vision impairment. The white cane and guide dogs detect obstacles but give no information about the identity of "
  "objects or the content of written text. Smartphone applications partly fill this gap, but they require the user to "
  "aim a phone, often need an internet connection, and offer limited Arabic support.", align="j")
P("Compact neural networks (one-stage detectors and mobile scene-text recognisers) running on a consumer laptop GPU "
  "make it realistic to build a complete, offline, real-time perception pipeline. High-resolution consumer cameras "
  "add a second opportunity: a 4K sensor captures four times as many pixels as 1080p, which directly increases the "
  "distance at which text and small objects can be recognised — an image-processing advantage this project is "
  "designed around.", align="j")
H("1.2 Problem Statement", 2)
P("Design, train, evaluate and demonstrate an offline vision system running on a laptop GPU that, from a single 4K "
  "camera, will (i) detect safety-relevant and everyday objects, (ii) detect and read Arabic, English and mixed text, "
  "and (iii) communicate the result through concise speech, while guaranteeing that unreliable outputs are suppressed "
  "rather than spoken.", align="j")
P("**Scope and status.** The system runs on an HP OMEN 16 laptop (RTX 5050 GPU) with an EMEET SmartCam C960 4K camera "
  "and has two subsystems: the Object Detector and OCR. The detector has been implemented: its dataset has been built "
  "and preprocessed and the model has been trained and evaluated on the validation set (Sections 6–8). The OCR "
  "subsystem is in development (Section 9). Wearable or embedded hardware, health sensors, mobile apps and cloud "
  "services are out of scope.", align="j")

# ----------------------------------------------------------------- 2
H("2. Objectives and Scope", 1)
H("2.1 Main Objective", 2)
P("To build a trustworthy, real-time assistive vision system that tells the user what is around them and reads the "
  "text in front of them, under the rule that any output that cannot be made reliable is not spoken at all.", align="j")
H("2.2 Specific Objectives", 2)
numbered([
    "Train a 47-class YOLO26n object detector covering safety-critical classes (person, vehicles including the "
    "Egyptian tuk-tuk, dog, stairs, pole, barrier, hole, crosswalk, door, traffic light), navigation and everyday "
    "classes, plus two trigger classes: `banknote` and `text`. **(Done — Sections 6–8.)**",
    "Build a reproducible image-preprocessing pipeline for the detector data: conversion and class harmonisation, "
    "quality checks, de-duplication, leakage-free splitting, pseudo-labelling and augmentation. **(Done — Section 6.)**",
    "Choose per-class confidence thresholds on the validation set so that each class is reported only at a measured "
    "precision/recall operating point. **(Done — Section 8.4.)**",
    "Build a bilingual OCR pipeline that crops text from the full 4K frame and compare two recognition approaches — "
    "(A) fine-tuned PP-OCRv5 CTC recognisers and (B) a BERT-based approach — keeping the better one per language; "
    "restore reading order (LTR and RTL) and refuse to read when confidence is low. **(In development.)**",
    "Convert detections and recognised text into short spoken sentences through an offline neural text-to-speech "
    "engine.",
    "Run the complete system in real time on the laptop GPU with measurable frame-rate, latency and memory targets.",
    "Evaluate every model on locked test sets with acceptance criteria fixed before testing, and document every "
    "design decision.",
])
H("2.3 Deliverables", 2)
table(["#", "Deliverable", "Form", "Status"], [
    ("D1", "Trained models (object detector; OCR recognisers)", "PyTorch / Paddle checkpoints + ONNX / TensorRT exports", "Detector trained (v3); OCR in progress"),
    ("D2", "Unified real-time application (detector + OCR + speech)", "Python application for Windows with GPU acceleration", "Detector demo script written"),
    ("D3", "Dataset build scripts, split manifests and de-duplication logs", "Scripts + CSV/JSON manifests with SHA-256 hashes", "Done for the detector"),
    ("D4", "Evaluation report per model (validation results + locked test read once)", "Report", "Detector validation done; locked tests not yet read"),
    ("D5", "Runtime benchmark (FPS, latency, GPU memory, temperature) and 30-minute stability test", "Report", "Planned"),
    ("D6", "Final course report and live demonstration with the EMEET C960 4K camera", "Report + demo", "Planned"),
], widths=[1.0, 6.0, 5.5, 4.1])

# ----------------------------------------------------------------- 3
H("3. Related Work", 1)
table(["Area", "Key prior work", "What this project takes from it"], [
    ("Object detection", "YOLO {yolo}; Ultralytics YOLOv8 / YOLO11 / YOLO26 {ultra}; COCO {coco}, LVIS {lvis}, Open Images {oi}, Objects365 {o365}", "YOLO26n nano detector with transfer learning; multi-source data"),
    ("Assistive vision data", "VIDVIP pedestrian-view dataset for visually impaired users {vidvip}", "Reduces the gap between eye-level photos and a chest camera"),
    ("Image de-duplication and quality", "Perceptual hashing (DCT pHash) {phash}; Laplacian-variance focus measure {pertuz}", "Near-duplicate grouping before splitting; blur and low-light tags"),
    ("Text detection", "DBNet differentiable binarisation {db}, PP-OCRv5 {ppocr}", "DB detector for text regions"),
    ("Text recognition (CTC)", "CTC {ctc}, CRNN {crnn}, SVTR {svtr}, PP-OCRv5 recognisers {ppocr}", "OCR Approach A"),
    ("Text recognition (Transformer / BERT)", "BERT {bert}, TrOCR {trocr}, ViT {vit}, AraBERT {arabert}, OCR post-correction {postocr}", "OCR Approach B"),
    ("Arabic scene text", "EvArEST Egyptian scene-text dataset {evarest}", "Real Egyptian Arabic training and test data"),
], widths=[3.6, 7.0, 6.0])
P("**Gap addressed:** a single offline system combining object detection and bilingual Arabic–English reading; "
  "explicit use of 4K resolution through multi-resolution processing; a trust-first speech policy; and data adapted "
  "to the Egyptian context (tuk-tuks, Egyptian banknotes, Egyptian Arabic signage).", align="j")

# ----------------------------------------------------------------- 4
H("4. Proposed System Overview", 1)
H("4.1 Hardware Platform", 2)
table(["Component", "Specification", "Role"], [
    ("Computer", "HP OMEN 16 laptop with NVIDIA GeForce RTX 5050 Laptop GPU (8 GB VRAM), Windows 11", "Training of small models and all real-time inference"),
    ("Camera", "EMEET SmartCam C960 4K: Sony sensor, up to 3840×2160 @ 30 fps, 73° diagonal field of view, PDAF autofocus, automatic exposure and backlight compensation, MJPEG / YUY2 over USB (UVC), 1/4\" tripod thread {emeet}", "Single image source for detection and OCR"),
    ("Audio output", "Laptop speakers or wired / Bluetooth earphones", "Spoken feedback"),
    ("User input", "Keyboard keys (and optionally a small USB keypad)", "Confirm reading, request a scene description"),
    ("Cloud training", "Google Colab (NVIDIA L4 GPU)", "Training of the detector and OCR recognisers"),
], widths=[2.8, 9.0, 4.8])
P("**Usage set-up.** The camera is mounted at chest height (1/4\" tripod thread on a chest harness or tripod) and "
  "connected by USB 3.0 to the laptop. It is opened in MJPEG at 3840×2160 @ 30 fps (2560×1440 stream + on-demand 4K "
  "stills as fallback).", align="j")
H("4.2 Software Stack", 2)
table(["Layer", "Tools"], [
    ("Language / OS", "Python 3, Windows 11 (CUDA-enabled)"),
    ("Capture & image processing", "OpenCV (DirectShow / Media Foundation back-ends, MJPEG decoding), NumPy, Pillow, imagehash; GPU resizing with PyTorch / OpenCV CUDA"),
    ("Deep learning", "PyTorch (CUDA), Ultralytics 8.4 (YOLO26n), ONNX Runtime GPU, TensorRT (FP16) for deployment {trt}"),
    ("OCR", "Approach A: PaddlePaddle + PaddleOCR (PP-OCRv5). Approach B: Hugging Face Transformers (TrOCR, BERT, AraBERT). arabic-reshaper, python-bidi"),
    ("Speech", "Piper neural TTS (English and Arabic voices), offline {piper}"),
    ("Tracking", "Git, decision log, experiment logs, SHA-256 dataset manifests"),
], widths=[4.0, 12.6])
H("4.3 Architecture", 2)
P("The system is organised as cooperating workers. A capture thread owns the camera and keeps only the newest 4K "
  "frame. A detection worker processes a down-scaled copy on the GPU continuously. The OCR specialist runs on demand "
  "and reads crops from the full-resolution frame. A single speech manager is the only component allowed to talk, so "
  "announcements never overlap.", align="j")
pre("""EMEET C960 4K --USB 3.0--> CAPTURE THREAD: MJPEG decode, 3840x2160 @ 30 fps, keep newest frame
                                   |                                 |
          anti-aliased downscale (INTER_AREA) to 1920x1080     full-res 4K frame (kept)
                                   v                                 v
+-------------------------------------------+   +-----------------------------------------+
| OBJECT DETECTOR (GPU, continuous)         |   | OCR SPECIALIST (GPU, on demand)         |
| letterbox 640x640 -> YOLO26n, 47 classes  |   | crop text region from the 4K frame      |
| per-class confidence thresholds           |   |  -> quality gate -> DB text detection   |
| boxes mapped back to 4K coordinates       |   |  -> A: CTC | B: BERT-based recogniser   |
| `text` box -> offers OCR                  |   |  -> trust gate -> reading order         |
+-------------------------------------------+   +-----------------------------------------+
                   | detections (class, box, confidence)               | text lines
                   v                                                   v
+------------------------------------------------------------------------------------------+
| SPEECH MANAGER: priorities, cooldowns, single audio queue -> Piper TTS -> earphones       |
+------------------------------------------------------------------------------------------+""",
    "Multi-resolution architecture on the laptop")

# ----------------------------------------------------------------- 5
H("5. Object Detection Algorithm", 1)
H("5.1 Algorithm", 2)
P("The detector uses the YOLO26n architecture {ultra}: a convolutional backbone extracting multi-scale features, a "
  "neck fusing them, and an anchor-free head predicting class scores and box coordinates at each location. Training "
  "minimises a weighted sum of classification and box-regression losses:", align="j")
P("L = λ_cls · L_cls + λ_box · L_box(IoU-based) + λ_dfl · L_dfl", align="c", italic=True)
P("Transfer learning from COCO-pretrained weights is the main approach; training from scratch was run as an ablation "
  "to measure the benefit of pre-training (Section 8.5). Per-class confidence thresholds are selected on the "
  "validation set: for safety-critical classes the highest threshold that keeps recall ≥ 0.80 (or the best F2 score "
  "when 0.80 is not reachable), for the other classes the threshold with the best F1. For deployment the model can be "
  "exported to ONNX and TensorRT (FP16) for real-time GPU inference.", align="j")
H("5.2 Class Taxonomy", 2)
P("Every class must lead to a useful announcement; classes a blind user does not need distinguished are merged "
  "(pothole + open manhole → `hole`; cone + barricade → `barrier`; backpack + handbag + suitcase → `bag`); and the "
  "class count stays small enough for a nano model. The full list with class IDs is in Appendix A.", align="j")
table(["Tier", "Classes", "Count"], [
    ("S — Safety-critical", "person, car, bus (incl. microbus), truck, motorcycle, bicycle, tuk_tuk, dog, stairs, pole, barrier, hole, door, crosswalk, traffic_light", "15"),
    ("A — Navigation / environment", "traffic_sign, bench, chair, table, sofa, bed, trash_bin, fire_hydrant, cat", "9"),
    ("B — Daily living", "toilet, sink, refrigerator, microwave, tv, laptop, keyboard, mouse, clock, bottle, cup, cell_phone, bag, book, bowl, plate, remote, potted_plant, umbrella, lamp, vase", "21"),
    ("Triggers (presence only)", "banknote, text (offers OCR)", "2"),
    ("Total", "", "47"),
], widths=[3.8, 11.4, 1.4])
H("5.3 Handling Incomplete Labels", 2)
bullets([
    "**Class-masked evaluation and loss:** each source dataset is scored only on the classes it labels exhaustively "
    "(COCO does not label doors, for example), so missing labels are not counted as false positives.",
    "**Teacher pseudo-labelling:** classes a source does not label are filled on training images only by larger "
    "teacher detectors (Section 6.5); pseudo-labels never enter validation or test sets.",
    "**Staged training with replay:** when new data was added in later training stages, images from earlier stages "
    "were repeated to prevent forgetting of earlier classes (Section 6.6).",
    "**Error-analysis-driven fixes:** confusion matrices decided whether a weak class needed more data, relabelling "
    "(e.g., truck vs. car) or a definition change, rather than simply more epochs.",
])

# ----------------------------------------------------------------- 6 preprocessing
H("6. Data Preprocessing", 1)
P("Ten public sources with different label formats, class names, image sizes and labelling policies had to be turned "
  "into one clean, leakage-free YOLO dataset. The pipeline is a chain of scripts, each driven by a configuration file "
  "so that every number below is a recorded setting rather than a manual edit; every step writes a report, and "
  "nothing is silently deleted (rejected images and boxes are flagged and backed up).", align="j")
pre("""registry.yaml (licence verified sources only)
   |
fetch  ------> raw images + annotations           (resumable, SHA-256 of every file)
convert -----> YOLO lines with SOURCE class ids   (COCO JSON, Open Images CSV, Objects365, LVIS,
   |                                               RDD2022 XML, Roboflow YOLO, semantic masks)
harmonize ---> 47 AWPS class ids, exhaustive-class list per image, sub-sampling
validate ----> corrupt / tiny images, tiny boxes, SHA-256 + pHash, blur + low-light tags
split -------> grouped train / val / test (near-duplicate clusters never cross splits),
   |           test manifests hashed and locked
pseudo_label > teacher boxes for missing classes (train only)
build -------> images/ + labels/ per split + data.yaml
analyze -----> statistics and charts (Section 7)""", "Detector data preprocessing pipeline")

H("6.1 Format Conversion and Class Harmonisation", 2)
bullets([
    "**Format conversion:** COCO / LVIS JSON, Open Images CSV, Objects365 JSON, RDD2022 Pascal-VOC XML and Roboflow "
    "YOLO exports are converted to normalised YOLO boxes (class, x_c, y_c, w, h ∈ [0, 1]).",
    "**Mask-to-box conversion (classical image processing):** a sidewalk dataset that only has semantic masks is "
    "converted to boxes by a morphological opening (3 px kernel) followed by connected-component labelling; components "
    "smaller than 100 px or 0.02% of the image are discarded. It is used only as an extra test set.",
    "**Class mapping:** each source has a mapping file from its class names to the 47 AWPS classes (e.g., Objects365 "
    "“Street Lights” → `pole`, Open Images “Waste container” → `trash_bin`). Unmapped labels are dropped and counted; "
    "labels are never edited by hand.",
    "**Duplicate boxes:** boxes of the same AWPS class with IoU ≥ 0.9 are merged (Open Images labels the same person "
    "as both “Person” and “Man”).",
    "**Crowd and depiction handling:** COCO images whose `iscrowd` regions cover more than 30% of the image are dropped; "
    "Open Images boxes marked as depictions (drawings, toys) are dropped; “group-of” boxes are dropped except for stairs, "
    "where the group box is the whole staircase.",
    "**Sub-sampling:** only 20% of COCO training images whose only AWPS class is `person` are kept, and images with no "
    "AWPS box are capped at 10% of training (kept as hard negatives).",
    "**Exhaustive-class list:** each image records the classes its source labels completely; this drives both "
    "pseudo-labelling and class-masked evaluation.",
])
H("6.2 Image and Label Validation", 2)
table(["Check", "Rule (setting)", "Action"], [
    ("Corrupt / unreadable file", "PIL verify + decode", "Quarantined"),
    ("Image too small", "shorter side < 96 px", "Quarantined"),
    ("Degenerate box", "box side < 2 px, or aspect ratio > 50", "Box removed and counted"),
    ("Exact duplicate", "same SHA-256 across all sources", "Quarantined"),
    ("Near duplicate", "64-bit pHash Hamming distance ≤ 8", "Same group id (Section 6.3)"),
    ("Blur", "variance of the Laplacian < 15", "Tagged `blur` (kept)"),
    ("Low light", "mean grey level < 40", "Tagged `lowlight` (kept)"),
    ("Storage size", "long side capped at 1280 px (JPEG quality 90)", "Resized copy; labels stay valid because they are normalised"),
], widths=[3.6, 6.8, 6.2])
P("The blur measure is the variance of the Laplacian ∇²I = ∂²I/∂x² + ∂²I/∂y² of the grey image {pertuz}: a sharp image "
  "has strong second-derivative responses at edges and therefore a high variance, while a blurred image has a low "
  "one. Blur and low-light images are tagged rather than removed so that the model still sees realistic degraded "
  "frames, and so that accuracy can be reported per tag.", align="j")
H("6.3 Duplicate Removal and Grouped Splitting", 2)
P("Public datasets overlap (Roboflow re-uploads, COCO images inside LVIS, near-identical video frames). If near "
  "copies of the same photo land in both training and test sets, test accuracy is inflated. Every image therefore "
  "gets a 64-bit perceptual hash (pHash {phash}): the image is converted to grey, resized to 32×32, transformed by a "
  "2-D DCT, and the 8×8 lowest-frequency coefficients are thresholded at their median to give 64 bits. Two images "
  "are near duplicates when their hashes differ in at most 8 bits (Hamming distance d ≤ 8). The threshold was "
  "calibrated on transformed copies: it catches resized, re-compressed and brightness-changed copies, while distinct "
  "photos were seen down to d = 12. Crops are not reliably caught (Figure 5b, d = 14), which is why source-provided "
  "groups are also used.", align="j")
P("Near-duplicate pairs are joined with a union–find structure into clusters, and each cluster (and each "
  "source-provided group, e.g., 50-frame blocks of the same crosswalk video) is assigned to one split as a whole "
  "(80/10/10). Because the detector starts from COCO-pretrained weights, COCO train2017 images may only go to "
  "training; validation and test COCO images come from val2017 only. The test manifests are hashed and locked: the "
  "evaluation code refuses to read them unless run in final mode.", align="j")
P("When 9,306 images were added for the final training stage (v3), every new image was hashed against all existing "
  "splits: 50 were dropped as near copies of validation images, 23 of test images, 22 of the banknote test set and "
  "174 of existing training images, and a final check found 0 overlaps with any locked test set.", align="j")
H("6.4 Pseudo-Labelling and Label Correction", 2)
bullets([
    "**Teacher detectors:** large models label the classes that a source does not annotate, on training images only: "
    "a COCO-trained YOLO26x, an Objects365-trained YOLO26x and an open-vocabulary YOLOE-26x (text prompts such as "
    "“zebra crosswalk”, “auto rickshaw”, “pothole”). A teacher never relabels a source it was trained on.",
    "**Thresholds and suppression:** teacher boxes need confidence ≥ 0.5 (0.6 for `hole` and `table`, set after a "
    "visual audit found road surface labelled as holes); a pseudo box is not added if it overlaps a real box of the "
    "same class (IoU ≥ 0.6) or covers a real box of another class (IoU ≥ 0.8). Every pseudo box is flagged in the "
    "manifest.",
    "**Audit-driven corrections in v3:** the lamp and plate teacher thresholds were raised (lamp 0.1 → 0.5, plate "
    "0.25 → 0.3), removing 16,489 lamp and 1,376 plate pseudo boxes; 17,264 car/truck boxes were re-checked, giving "
    "143 truck → car and 91 car → truck relabels.",
])
H("6.5 Class Rebalancing", 2)
P("Some classes had far fewer boxes than others (Figure 3). For the final stage, 9,306 images were added from COCO, "
  "Open Images and a Roboflow dog set to raise dog, sofa, bed, cat and toilet to about 5,000 real boxes each and to "
  "add 2,503 real door boxes. To avoid forgetting the original 34-class training data, its 49,645 images were listed "
  "twice in the training list (151,697 list entries, 65.5% from the original data).", align="j")
H("6.6 Training-Time Preprocessing and Augmentation", 2)
table(["Operation", "Setting", "Purpose"], [
    ("Letterbox resize", "long side → 640 px, aspect kept, grey (114) padding to 640×640", "Fixed network input without distortion"),
    ("Mosaic", "4 images per sample (p = 1.0), switched off for the last 5 epochs", "More objects and scales per image"),
    ("HSV jitter", "hue ±0.015, saturation ±0.7, value ±0.4 (gains)", "Robustness to lighting and white balance"),
    ("Translation / scale", "±10% translation, scale gain 0.5", "Robustness to position and object size"),
    ("Horizontal flip", "p = 0.5 (no vertical flip, no rotation)", "Left/right invariance; scenes stay upright"),
    ("Mixed precision", "AMP (FP16)", "Faster training on the L4 GPU"),
], widths=[3.4, 7.6, 5.6])
H("6.7 Inference-Time Preprocessing on the 4K Stream", 2)
P("At run time each 3840×2160 MJPEG frame is down-scaled with area interpolation (`cv2.INTER_AREA`, which averages "
  "pixels and so avoids aliasing) to 1920×1080, letterboxed to 640×640 and passed to the detector. Detected boxes are "
  "scaled back to 4K coordinates so that a `text` region can be cropped from the original full-resolution frame for "
  "OCR. An optional CLAHE contrast enhancement {clahe} is applied only to OCR crops.", align="j")

# ----------------------------------------------------------------- 7 visualisations
H("7. Data Visualisations", 1)
P("The figures below are produced from the dataset build reports and the evaluation outputs of the trained detector.",
  align="j")
H("7.1 Class Distribution", 2)
figure(FIG + "fig_class_distribution.png",
       "Training boxes per class in the final (v3) training set, real labels plus pseudo-labels, each image counted "
       "once, on a log scale. In total 738,844 boxes; counts range from 1,943 (microwave) to 150,830 (text), a factor "
       "of about 78. Colours and hatching show the class tiers of Section 5.2.", width_cm=15.0)
P("The distribution is strongly long-tailed: `text`, `person`, `pole` and `car` dominate because they appear many "
  "times per street image, while kitchen and household objects have 2k–5k boxes. This imbalance motivated the "
  "rebalancing of Section 6.5 and explains part of the per-class differences in Section 8.4.", align="j")
H("7.2 Data Sources", 2)
figure(FIG + "fig_sources.png",
       "Unique training images per source (102,052 in total, validation and test images excluded). COCO (34.1k) and "
       "the pedestrian-view VIDVIP set (24.3k) provide over half of the images; small Roboflow and Zenodo sets add the "
       "Egypt-specific classes (tuk-tuk, Egyptian currency) and crosswalks.")
table(["Split", "Images", "Role"], [
    ("Train", "102,052 unique (151,697 list entries)", "Model fitting"),
    ("Validation", "11,373 (69,470 boxes)", "Threshold selection, model choice"),
    ("Test (in-distribution)", "5,849", "Locked — read once at the end"),
    ("Test T2 (sidewalk / Egypt / assistive)", "1,755", "Locked — domain-shift test"),
    ("Test VIDVIP", "3,044", "Locked — pedestrian-view test"),
    ("Test text / banknote", "1,076 / 535 + 485", "Locked — trigger classes"),
], widths=[5.5, 5.5, 5.6])
H("7.3 Preprocessing Examples", 2)
figure(FIG + "fig_preprocessing.png",
       "Preprocessing steps on one COCO photo. (a) Original. (b) A copy cropped by 5% with a border: pHash distance "
       "14, above the threshold of 8, so it is not grouped as a near duplicate. (c) A blurred copy: pHash distance 0 "
       "(would be grouped) and Laplacian variance 3, below 15, so it is tagged as blurred. (d) A darkened copy, mean grey "
       "32 < 40, tagged as low-light. (e) Letterbox to 640×640 with grey padding. (f) HSV jitter and horizontal flip "
       "within the training limits. Panels (c) and (d) are synthetic copies made for illustration.", width_cm=14.5)
H("7.4 Label Quality Audit", 2)
figure(FIG + "fig_pseudo_audit.jpg",
       "Audit grid of training images used to check pseudo-labels before training: green boxes are original dataset "
       "labels, orange boxes are teacher pseudo-labels. Audits like this one led to stricter thresholds for `hole` and "
       "`table` (e.g., the whole bowl of soup labelled as a table, bottom right).", width_cm=14.0)

# ----------------------------------------------------------------- 8 implementation
H("8. Initial Implementation", 1)
H("8.1 Code Structure", 2)
table(["Folder", "Content"], [
    ("pipeline/", "fetch, convert, harmonise, validate, split, pseudo-label, build, analyse (Section 6)"),
    ("config/", "47-class list, per-source class mappings, pipeline settings (thresholds of Section 6)"),
    ("training/", "Colab training entry point and one YAML file per experiment"),
    ("evaluation/", "class-masked metrics, per-class thresholds, locked-test guard"),
    ("datasets/", "source registry with licences, split manifests, test lock (SHA-256)"),
    ("reports/", "generated reports and charts for every step"),
], widths=[3.2, 13.4])
H("8.2 Key Code", 2)
code('''def image_facts(p, vcfg):
    with Image.open(p) as im:
        im.verify()                                   # corrupt file -> exception -> quarantine
    with Image.open(p) as im:
        im = im.convert("RGB")
        W, H = im.size
        ph = str(imagehash.phash(im, hash_size=8))    # 64-bit DCT perceptual hash
        gray = np.asarray(im.convert("L"))
    return {"phash": ph, "sha256": sha256_file(p), "width": W, "height": H,
            "blur": cv2.Laplacian(gray, cv2.CV_64F).var() < 15,     # focus measure
            "lowlight": gray.mean() < 40}''', "Listing 1 — Image quality facts and perceptual hash (pipeline/validate.py)")
code('''def hamming_pairs(a, b, thr, chunk=2048):
    """Yield (i, j, d) with Hamming distance <= thr between 64-bit hashes."""
    same = b is None
    b = a if same else b
    for s in range(0, len(a), chunk):
        x = a[s:s + chunk, None] ^ b[None, :]          # XOR of all pairs in the chunk
        d = np.bitwise_count(x)                        # number of differing bits
        for i, j in zip(*np.nonzero(d <= thr)):
            i = int(i) + s
            if same and j <= i:
                continue
            yield i, int(j), int(d[i - s, j])

uf = UnionFind(len(rows))                              # near-duplicate clusters
for i, j, d in hamming_pairs(hashes, None, thr=8):
    uf.union(i, j)
group_id = [uf.find(i) for i in range(len(rows))]       # a whole group goes to one split''',
     "Listing 2 — Near-duplicate search and grouping (pipeline/validate.py)")
code('''from ultralytics import YOLO

model = YOLO("v2_cont/weights/best.pt")    # previous stage (47 classes)
model.train(data="data_v3.yaml", epochs=20, imgsz=640, batch=64, seed=0,
            optimizer="MuSGD", lr0=0.002, lrf=0.05, momentum=0.9,
            warmup_epochs=0.5, amp=True, close_mosaic=5, mosaic=1.0, mixup=0.0,
            hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=0.0, translate=0.1,
            scale=0.5, fliplr=0.5, flipud=0.0)''',
     "Listing 3 — Final training stage, v3 (settings from training/configs/experiments/v3.yaml)")
code('''def detect(model, frame_4k, thresholds):
    h, w = frame_4k.shape[:2]
    scene = cv2.resize(frame_4k, (1920, 1080), interpolation=cv2.INTER_AREA)  # anti-aliased
    sx, sy = w / 1920, h / 1080
    res = model.predict(scene, imgsz=640, conf=0.05, iou=0.7, half=True, verbose=False)[0]
    out = []
    for (x1, y1, x2, y2), c, k in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(),
                                      res.boxes.cls.tolist()):
        name = model.names[int(k)]
        if c >= thresholds.get(name, 1.0):                                  # per-class threshold
            out.append((name, c, (int(x1*sx), int(y1*sy), int(x2*sx), int(y2*sy))))
    return out                                    # boxes in full 4K pixels (for OCR crops)''',
     "Listing 4 — Laptop inference on the 4K stream (awps_vision_detector_demo.py)")
H("8.3 Training Stages", 2)
P("The detector was trained in stages on Google Colab (NVIDIA L4), each stage starting from the previous weights:",
  align="j")
table(["Stage", "Classes", "Training data", "Epochs", "Notes"], [
    ("Pilot runs (A1, A2)", "34", "15,000-image subset", "30–40", "Transfer vs. scratch, input size (Section 8.5)"),
    ("Baseline A (v1)", "34", "50,646 images", "100", "COCO-pretrained YOLO26n, MuSGD, 640 px"),
    ("v2 series", "47", "≈ 92.7k images", "—", "Head expanded from 34 to 47 classes (trained rows kept); text, banknote and 11 household classes added"),
    ("v3 (final)", "47", "102,052 images (151,697 list entries)", "20", "Rebalanced data (Section 6.5), lr0 0.002, ≈ 9.7 Colab compute units"),
], widths=[3.0, 1.6, 3.8, 1.5, 6.7])
H("8.4 Results of the Trained Detector (Validation Set)", 2)
table(["Metric (v3, 11,373 validation images, 640 px)", "Value"], [
    ("mAP50 (all 47 classes)", "0.458"),
    ("mAP50-95 (all 47 classes)", "0.324"),
    ("Classes with AP50 ≥ 0.65", "16 of 46 with validation data"),
    ("Classes meeting the full per-class target (AP50 ≥ 0.65, recall ≥ 0.60 at precision ≥ 0.85, false-alarm rate ≤ 1%)", "7 of 47"),
    ("Classes validated for display in the demo (per-class threshold chosen)", "30 of 47"),
], widths=[12.6, 4.0])
figure(FIG + "fig_ap50_per_class.png",
       "Validation AP50 per class (class-masked: each class is scored only on images whose source labels it "
       "exhaustively). 16 classes reach AP50 0.65; the 7 starred classes also meet the recall-at-85%-precision and "
       "false-alarm conditions of the full target. `tuk_tuk` is not shown because no validation source labels it "
       "exhaustively.", width_cm=15.0)
P("**Interpretation.** Large, visually distinctive objects (fire hydrant, cat, car, toilet, person, tv) are detected "
  "well. Small household objects (book, remote, bag, vase, cell phone, bottle) are weak: they occupy few pixels at "
  "640 px input and are often partly hidden in the hand — which is exactly where 4K cropping (Section 6.7) is "
  "expected to help. The `text` trigger reaches recall 0.515 at precision 0.559, below its 0.70 / 0.70 gate, so in "
  "the current version OCR is started by a key press rather than automatically by the detector. Compared with the "
  "34-class Baseline A, v3 lost 0.0067 mAP50-95 on average on the original classes (bus, motorcycle and sofa lost "
  "the most), the price of adding 13 classes; the team accepted v3 because of the new classes.", align="j")
P("Per-class thresholds (examples): person 0.12, car 0.28, dog 0.17, stairs 0.105, crosswalk 0.135, cat 0.55, "
  "toilet 0.575, pole 0.695 (raised to keep pole false alarms low). These thresholds are used by the demo script.",
  align="j")
H("8.5 Ablation Studies", 2)
figure(FIG + "fig_ablations.png",
       "Pilot ablations on a 15,000-image subset. (a) Same data, 640 px, 40 epochs: COCO-pretrained weights give "
       "mAP50-95 0.330 versus 0.132 from scratch. (b) COCO-pretrained, 30 epochs: input size 416 / 512 / 640 px gives "
       "0.299 / 0.315 / 0.331, while the time per epoch roughly doubles from 54 s to 104 s.")
P("Transfer learning was therefore chosen as the main approach and 640 px as the input size. These are short pilot "
  "runs on the 34-class data and are not directly comparable with the final v3 numbers.", align="j")
H("8.6 Limitations and Next Steps", 2)
bullets([
    "The locked test sets (in-distribution, domain-shift, VIDVIP, text, banknote) have **not** been read yet; all "
    "numbers above are validation results. They will be read once, after all decisions are frozen.",
    "`hole` has no public per-image source beyond RDD2022 and VIDVIP and remains weak (AP50 0.403).",
    "Laptop run-time (FPS, latency, VRAM) of the detector on the RTX 5050 with the 4K stream is still to be measured "
    "against the targets of Section 13.",
    "Next: measure the 1080p vs. 4K effect on small objects, integrate the OCR subsystem and the speech manager.",
])

# ----------------------------------------------------------------- 9 OCR (unchanged plan)
H("9. OCR Algorithms: Bilingual Text Detection and Recognition", 1)
H("9.1 Pipeline", 2)
pre("""4K frame -> text region (from detector 'text' box or whole frame on key press) -> crop at full resolution
  -> quality gate (sharpness / exposure / minimum character height / framing)
  -> optional CLAHE -> DB text detection -> polygons -> size filter
  -> line rectification (height 48 px) -> language routing (Arabic-first)
  -> fine-tuned recognisers: English / Arabic, CTC decoding with space bias
  -> temperature-calibrated confidence -> TRUST GATE (speak / ask to adjust / refuse)
  -> reading order (rows top->bottom; LTR for EN, RTL for AR) -> normalisation -> Piper TTS""", "Planned OCR pipeline")
H("9.2 Interaction Model", 2)
P("In watch mode, the system will check for text periodically using detection only (cheap). When text is found, the "
  "user is asked “Text detected. Do you want me to read it?”; on confirmation, full recognition runs on the 4K crop. "
  "Short signs (1–3 lines) seen in consecutive checks may be offered automatically. A cooldown prevents re-reading "
  "the same page.", align="j")
H("9.3 Text Detection", 2)
P("The pretrained PP-OCRv5 DB detector {ppocr} {db} will be the starting point. Its recall will be measured on the "
  "project’s test set at 4K and at down-scaled resolutions; fine-tuning the detector on the project’s data is a "
  "planned option if recall on Arabic or small text is insufficient.", align="j")
H("9.4 Text Recognition — Two Planned Approaches", 2)
P("Two recognition approaches will be built on the same detector, crops and training data, and compared on the same "
  "locked test set. The better approach per language (or a combination) will be kept.", align="j")
P("**9.4.1 Approach A — Fine-Tuned PP-OCRv5 Recognisers with CTC**")
P("Two recognisers will be fine-tuned from PP-OCRv5 mobile checkpoints: one English and one Arabic (whose character "
  "set also includes Latin letters and digits for mixed lines). A light convolutional/transformer encoder produces "
  "per-time-step character distributions, decoded with CTC {ctc}:", align="j")
P("p(y | x) = Σ_{π ∈ B^(−1)(y)} Π_t p(π_t | x)", align="c", italic=True)
P("where B removes repeats and blanks. Strengths: small and fast. Planned safeguards: Arabic labels validated in "
  "visual order; realistic word gaps in training lines; space-bias decoding (a small bias β added to the space logit, "
  "tuned on validation) so that words are not merged.", align="j")
P("**9.4.2 Approach B — BERT-Based Recognition and Correction**")
P("CTC predicts each character almost independently and has little knowledge of language. BERT {bert} is a "
  "Transformer pre-trained on large text corpora with masked-language modelling, so it captures word and spelling "
  "context. Two ways of using it are planned:", align="j")
bullets([
    "**B1 — Encoder–decoder recogniser (TrOCR-style {trocr}):** a Vision Transformer encoder {vit} splits the line "
    "image into patches and encodes them; a BERT-family decoder with cross-attention generates the text token by "
    "token. English uses a BERT/RoBERTa decoder; Arabic uses AraBERT {arabert}, with multilingual BERT as an "
    "alternative for mixed lines. Training uses the same OCR data with teacher forcing and cross-entropy loss "
    "L = − Σ_t log p(y_t | y_<t, Enc(x)).",
    "**B2 — BERT post-correction of Approach A {postocr}:** low-confidence words in A’s output are masked; a BERT "
    "masked-language model (AraBERT / BERT) proposes candidates, re-ranked by score(w) = λ·log p_OCR(w) + "
    "(1 − λ)·log p_BERT(w | context). A correction is accepted only above a threshold, so confident words are never "
    "changed.",
])
table(["Aspect", "Approach A (CTC)", "Approach B (BERT-based)"], [
    ("Language knowledge", "Weak (character-level)", "Strong (pre-trained on text)"),
    ("Expected strengths", "Fast, small, robust on short signs and numbers", "Better on blurred or partial words and Arabic spelling"),
    ("Expected risks", "Spelling errors, merged words", "Slower, larger, may produce fluent but wrong words"),
    ("Compared on", "CER, WER, garbled-read rate, latency per page", "Same metrics, same locked test set"),
], widths=[3.6, 6.5, 6.5])
P("**Decision rule (fixed in advance):** Approach B (or A + B2) replaces Approach A for a language only if it lowers "
  "CER and WER on the locked test set, does not increase the garbled-read rate, and keeps page latency under 1.5 s. "
  "Its output passes through the same trust gate (Section 9.6).", align="j")
H("9.5 Language Routing", 2)
P("Each line will first be read by the Arabic model; if the result is predominantly Arabic with sufficient confidence "
  "it is kept, otherwise the English model reads it. Per-language thresholds will be tuned on validation data, so "
  "English text is not read as Arabic and mixed lines remain intact.", align="j")
H("9.6 Confidence Calibration and the Trust Gate", 2)
P("Fine-tuned networks tend to be over-confident, so line confidences will be calibrated with temperature scaling "
  "{calib} fitted on validation data:", align="j")
P("p̂ = softmax(z / T), T > 1 softens over-confident predictions", align="c", italic=True)
P("Line confidence will be the geometric mean of calibrated per-character probabilities. A page will be read aloud "
  "only if the fraction of ‘good’ lines and the mean confidence exceed language-specific thresholds; otherwise the "
  "user is asked to adjust the camera or told the text cannot be read. The rule is that the fine-tuned system must "
  "never read more garbled pages than the stock baseline.", align="j")
H("9.7 Text Normalisation", 2)
P("NFKC normalisation and whitespace collapsing; optional removal of Arabic diacritics and tatweel; alef/yeh "
  "unification (أ إ آ → ا ، ى → ي), evaluated with and without.", align="j")
H("9.8 Synthetic Arabic Data Generation", 2)
P("Real multi-word Arabic line images are scarce, so the team will render synthetic lines with correct Arabic shaping "
  "(arabic-reshaper + python-bidi) using openly licensed Google Fonts (e.g., Amiri, Noto Naskh/Kufi/Sans Arabic, "
  "Cairo, Tajawal, Almarai, Lateef, Scheherazade New, Reem Kufi), varied sizes and real backgrounds, then degrade them "
  "with blur, noise, perspective, lighting changes, down-up scaling and JPEG compression. Mixed Arabic–English lines "
  "will be included deliberately. A sample grid will be reviewed before generating at scale.", align="j")

# ----------------------------------------------------------------- 10 datasets
H("10. Datasets", 1)
P("All datasets are public and used for academic, non-commercial research under their stated licences. Licences are "
  "checked before download (the detector pipeline refuses any source not marked as licence-verified). No dataset is "
  "redistributed.", align="j")
H("10.1 Master Dataset Table", 2)
table(["Dataset", "Content / use", "Licence / access", "Used for"], [
    ("COCO 2017 {coco}", "Natural images, 80 classes; train2017 filtered to our classes; val2017 for validation/testing only", "Annotations CC BY 4.0; Flickr image terms", "Detector"),
    ("LVIS v1 {lvis}", "Long-tail labels on COCO images (pole, barrier, trash bin, traffic sign)", "CC BY 4.0", "Detector"),
    ("Open Images V7 {oi}", "Boxes for door, stairs, street light, traffic sign, waste container, etc.", "CC BY 4.0 (annotations)", "Detector"),
    ("Objects365 (subset) {o365}", "Staircase, traffic cone, street lights, fire hydrant, trash bin", "Research use", "Detector"),
    ("RDD2022 {rdd}", "Road-damage images (potholes)", "CC BY-SA 4.0", "Detector `hole`"),
    ("CDSet {cdset}", "Zebra-crossing dashcam frames", "CC BY 4.0", "Detector `crosswalk`"),
    ("Roboflow Universe sets", "Tuk-tuk, Egyptian currency, dogs; sidewalk/assistive sets for testing", "Per-dataset licence", "Detector Egypt-specific classes"),
    ("VIDVIP {vidvip}", "Pedestrian-viewpoint images for visually impaired navigation", "Access granted by the author", "Detector training + domain-shift test"),
    ("HierText {hiertext}, COCO-Text {cocotext}", "Word / paragraph text boxes on natural images", "Research licences", "Detector `text` trigger"),
    ("EvArEST {evarest}", "Real Egyptian scene text (Arabic + English)", "Research use", "OCR training + test; detector `text`"),
    ("GenSynthAr", "Synthetic Arabic word images", "Public research dataset", "Arabic recogniser"),
    ("Team synthetic Arabic set", "Rendered Arabic / mixed lines (to be generated)", "Generated by the team (OFL fonts)", "Arabic + mixed recogniser"),
    ("TextOCR {textocr}", "Real English scene text", "CC BY 4.0", "English recogniser + test source"),
    ("CORD {cord}", "Receipt images", "CC BY 4.0", "English / numeric recogniser + test source"),
    ("Team 4K captures (C960)", "Chest-height video and photos of streets, indoor scenes, signs and documents in Egypt", "Recorded by the team with consent", "Live evaluation"),
], widths=[3.6, 6.2, 3.6, 3.2], size=9)
H("10.2 Detector Dataset (Built)", 2)
P("The detector dataset is described in Sections 6 and 7: 102,052 unique training images, 11,373 validation images "
  "and six locked test sets (12,744 images in total), split 80/10/10 by near-duplicate groups, with COCO tests from "
  "val2017 only and VIDVIP as a domain-shift test.", align="j")
H("10.3 OCR Dataset Plan", 2)
table(["Source", "Planned crops", "Main script", "Role"], [
    ("EvArEST", "all available word crops (≈ 5k)", "Arabic + English", "Real Egyptian scene text"),
    ("GenSynthAr", "≈ 200,000", "Arabic", "Arabic word variety"),
    ("Team synthetic Arabic set", "≈ 250,000 (to be generated)", "Arabic + mixed", "Multi-word lines, realistic spacing"),
    ("TextOCR", "≈ 40,000", "English", "Real English scene text"),
    ("CORD", "≈ 19,000", "English / digits", "Receipts, prices, numbers"),
    ("Planned total", "≈ 515,000", "", "Target Arabic : English ≈ 9 : 1"),
], widths=[4.2, 4.2, 3.4, 4.8])
P("The mix is deliberately weighted toward Arabic, the harder script. Both OCR approaches use the same crops and "
  "splits so the comparison is fair; Approach B also relies on the text corpora BERT / AraBERT were pre-trained on.",
  align="j")
bullets([
    "**OCR real-world test set:** about 90–100 photos drawn from held-out splits of EvArEST, TextOCR and CORD, plus "
    "team 4K captures of Egyptian signs, packaging and documents, each with line-level ground truth in reading order. "
    "These images and their whole source splits will never be used for training, tuning or calibration.",
    "**Development hold-out:** a separate set for threshold tuning and temperature calibration.",
])
H("10.4 Data Hygiene Rules", 2)
numbered([
    "Cross-source perceptual-hash de-duplication before splitting; whole duplicate clusters go to one split "
    "(implemented for the detector, Section 6.3).",
    "Locked test sets (detector in-distribution, domain shift, VIDVIP, text, banknote, OCR real-world, team 4K "
    "captures) are read once, after all decisions are frozen.",
    "Pseudo-labels are allowed only in training data.",
    "Every dataset version is recorded with counts and SHA-256 hashes; licences are quoted in the documentation.",
])

# ----------------------------------------------------------------- 11 training
H("11. Training Plan", 1)
H("11.1 Strategy", 2)
bullets([
    "Transfer learning first, with from-scratch training as an ablation (done for the detector: +0.198 mAP50-95 from "
    "pre-training, Section 8.5; planned for the OCR recognisers).",
    "One change at a time: each experiment varies a single factor (data amount, real vs. synthetic, augmentation, "
    "input size) and is logged.",
    "Error-analysis-driven iterations: confusion matrices and recall by object size decide the next step.",
])
H("11.2 Configuration", 2)
table(["Model", "Initialisation", "Input", "Where", "Key settings"], [
    ("Detector YOLO26n (47) — done", "COCO-pretrained, staged", "640", "Colab L4", "MuSGD, final stage 20 epochs at lr0 0.002; per-class thresholds"),
    ("OCR A: EN / AR CTC", "PP-OCRv5 mobile rec", "Height 48", "Colab L4", "Realistic word gaps, augmentation, from-scratch ablation"),
    ("OCR B1: ViT + BERT / AraBERT", "Pre-trained ViT + BERT / AraBERT", "Line image", "Colab L4", "Cross-entropy, teacher forcing, mixed precision"),
    ("OCR B2: BERT correction", "BERT / AraBERT MLM", "Text", "Laptop GPU", "Optional domain fine-tuning; λ tuned on validation"),
], widths=[3.8, 3.6, 1.8, 2.0, 5.4])

# ----------------------------------------------------------------- 12 evaluation
H("12. Evaluation Plan and Acceptance Criteria", 1)
H("12.1 Metrics", 2)
table(["Metric", "Definition", "Used for"], [
    ("Precision, Recall, F1", "P = TP/(TP+FP), R = TP/(TP+FN), F1 = 2PR/(P+R)", "All detectors and classifiers"),
    ("AP50, mAP50-95", "Area under the precision–recall curve at IoU 0.5; averaged over IoU 0.50:0.05:0.95 and classes", "Detector"),
    ("R@P85", "Recall at the threshold giving 85% precision", "Detector, per class"),
    ("False-alarm (FA) rate", "Share of validation images without the class that receive a box above the threshold", "Detector, per class"),
    ("CER, WER", "Character / word edit distance divided by reference length", "OCR"),
    ("Garbled-read rate", "Pages spoken whose CER exceeds a threshold", "OCR trust gate"),
    ("Recognition vs. distance", "CER and detection recall at 0.5–5 m, at 1080p vs 4K input", "Value of 4K"),
    ("FPS, p50/p95 latency, VRAM, GPU temperature", "Measured on the laptop", "Run-time"),
], widths=[4.2, 8.4, 4.0])
P("CER = (S + D + I) / N,     WER = (S_w + D_w + I_w) / N_w", align="c", italic=True)
H("12.2 Pre-Registered Acceptance Gates", 2)
table(["Component", "Gate (fixed before testing)"], [
    ("Detector, per class", "AP50 ≥ 0.65, recall ≥ 0.60 at precision ≥ 0.85 and false-alarm rate ≤ 1% (7 of 47 classes pass on validation)"),
    ("Detector updates", "A new version must not lose accuracy on earlier classes beyond a fixed tolerance"),
    ("Detector `text` trigger", "Recall ≥ 0.70 and precision ≥ 0.70 before it may start OCR automatically (not yet met)"),
    ("OCR", "Lower CER and WER per language than stock PP-OCRv5, never more garbled reads; Approach B adopted only if it also beats Approach A"),
    ("4K benefit", "4K crops must improve CER or detection recall at distances ≥ 2 m compared with 1080p input"),
], widths=[4.2, 12.4])
P("Gates are written before the data they judge is seen. Results are reported honestly with sample sizes, including "
  "the classes that fail.", align="j")
H("12.3 Baselines and Ablations", 2)
bullets([
    "**Detector:** COCO-pretrained detector without fine-tuning vs. our trained model; transfer vs. scratch (done).",
    "**OCR:** stock PP-OCRv5 vs. Approach A (fine-tuned CTC) vs. Approach B1 (TrOCR-style BERT) vs. A + B2 (BERT "
    "post-correction).",
    "**Resolution:** 1080p vs. 4K input for OCR and small objects; detector input size 416/512/640 (done).",
])

# ----------------------------------------------------------------- 13 runtime
H("13. Real-Time Run-Time Design on the Laptop", 1)
bullets([
    "Dedicated 4K MJPEG capture thread with a latest-frame buffer; scene analysis on down-scaled frames, recognition "
    "on 4K crops.",
    "GPU inference with ONNX Runtime / TensorRT in FP16.",
    "On-demand OCR with gating; per-model VRAM budget within 8 GB; AC power and temperature logging.",
])
H("13.1 Performance Targets", 2)
bullets([
    "Capture: 3840×2160 at ≥ 25 fps sustained over USB 3.0.",
    "Detector: ≥ 30 FPS end-to-end (capture + down-scale + inference).",
    "Hazard announcement latency < 0.5 s from first appearance (excluding speech duration).",
    "OCR: full page on a 4K crop in < 1.5 s; GPU memory for all models ≤ 6 GB of 8 GB; stable over a 30-minute run.",
])

# ----------------------------------------------------------------- 14 risks
H("14. Risks and Mitigations", 1)
table(["Risk", "Impact", "Mitigation"], [
    ("Domain gap between public photos and a chest-mounted camera", "Lower real-world accuracy", "VIDVIP pedestrian-view data; blur/low-light tags; live tests with the C960"),
    ("Small or distant objects and text", "Missed cups, phones, signs", "4K crops, resolution comparison, per-class thresholds"),
    ("4K MJPEG decoding cost and USB bandwidth", "Dropped frames, lag", "Dedicated capture thread, USB 3.0 port, fall back to 1440p stream + 4K stills"),
    ("Autofocus hunting and motion blur", "Unreadable text", "Quality gate (Laplacian variance), ask user to hold still, test fixed vs auto focus"),
    ("GPU memory (8 GB) and laptop heat", "Crashes, throttling", "FP16 / TensorRT, per-model VRAM budget, temperature monitoring"),
    ("Test-set leakage", "Inflated metrics", "pHash de-duplication, grouped splits, locked tests read once"),
    ("Incomplete labels across datasets", "Wrong learning signal", "Class-masked loss/evaluation, LVIS negative lists, teacher pseudo-labels in training only"),
    ("Arabic OCR difficulty (cursive, RTL, merged words)", "High error rate", "Arabic-weighted data, synthetic lines, space-bias decoding, Arabic-first routing"),
    ("Over-confident OCR", "Garbled text read aloud", "Temperature scaling + trust gate; refusal preferred over guessing"),
    ("BERT producing fluent but wrong words; larger, slower models", "Wrong text read; latency", "Correction only above a score threshold; same trust gate; B adopted only if it beats A"),
    ("Dataset access or licence restrictions", "Missing data", "Licence gate in the pipeline; alternative datasets listed; academic use only"),
], widths=[5.4, 3.4, 7.8], size=9)

# ----------------------------------------------------------------- 15 ethics
H("15. Ethics and Privacy", 1)
P("All processing runs locally; no images are uploaded. Test recordings involve consenting participants, and "
  "bystanders’ faces will be blurred before sharing. Dataset licences are respected and checked by the pipeline before "
  "any download. The system is an aid, not a replacement for the white cane.", align="j")

# ----------------------------------------------------------------- 16 conclusion
H("16. Expected Outcomes and Conclusion", 1)
numbered([
    "A trained 47-class YOLO26n detector with a documented, reproducible preprocessing pipeline and per-class "
    "operating points (done: mAP50 0.458 on 11,373 validation images; locked tests pending).",
    "A bilingual OCR reader with a measured comparison of the CTC approach (A) and the BERT-based approach (B), which "
    "reads Arabic, English and mixed text and refuses rather than misreads.",
    "A real-time, offline application on a GPU laptop with an EMEET C960 4K camera, and a quantitative study of 4K vs. "
    "1080p for text and small objects.",
])
P("AWPS-Vision applies the image-processing chain — acquisition, multi-resolution analysis, format conversion and "
  "normalisation, quality assessment (Laplacian focus measure, brightness), perceptual hashing for de-duplication, "
  "morphological mask-to-box conversion, letterboxing and photometric augmentation, region-of-interest processing and "
  "binarisation for text — together with compact deep-learning models, to give visually impaired users an offline "
  "understanding of their surroundings and bilingual reading, with acceptance criteria fixed in advance so that what "
  "the system says can be trusted.", align="j")

# ----------------------------------------------------------------- references
H("References", 1)
for i, (_, txt) in enumerate(REFS, 1):
    p = doc.add_paragraph(); p.paragraph_format.left_indent = Cm(0.9); p.paragraph_format.first_line_indent = Cm(-0.9)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(f"[{i}]\t{txt}"); r.font.size = Pt(9)

# ----------------------------------------------------------------- appendix
H("Appendix A — Class List of the Object Detector (IDs as trained)", 1)
names = ["person", "car", "bus", "truck", "motorcycle", "bicycle", "tuk_tuk", "dog", "stairs", "pole", "barrier", "hole",
         "door", "crosswalk", "traffic_light", "traffic_sign", "bench", "chair", "table", "sofa", "bed", "trash_bin",
         "fire_hydrant", "cat", "toilet", "sink", "refrigerator", "microwave", "tv", "bottle", "cup", "cell_phone",
         "laptop", "bag", "banknote", "text", "book", "bowl", "plate", "remote", "keyboard", "potted_plant", "clock",
         "umbrella", "lamp", "vase", "mouse"]
cells = [f"{i}. {n}" for i, n in enumerate(names)]
rows = [cells[i:i + 4] + [""] * (4 - len(cells[i:i + 4])) for i in range(0, len(cells), 4)]
table(["ID / class", "ID / class", "ID / class", "ID / class"], rows, widths=[4.15] * 4, size=9.5)

doc.save(OUT)
print("saved", OUT, "figures", FIGN[0])
