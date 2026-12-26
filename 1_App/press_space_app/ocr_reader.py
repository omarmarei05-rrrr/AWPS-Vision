"""OCR part of AWPS-Vision (Image Processing course).

The reading logic is the team's OCR notebook (AWPS_OCR_with_detector.ipynb, sections 2 and 6): PaddleOCR
Arabic + English, reading-order reconstruction, sharpness gate and confidence (trust) gate, same thresholds.
Left out on purpose: the BERT / AraBERT correction. The notebook's own benchmark found it slightly harmful on
scene text (EvArEST CER 0.387 -> 0.390) and concluded that it is not adopted.
"""
import re

import cv2
import numpy as np

BOX_CONF_MIN = 0.5      # a text box below this is ignored
CONF_GATE = 0.75        # mean confidence needed before a text is spoken
SHARPNESS_MIN = 60.0    # variance of the Laplacian; below = too blurry
SHARPNESS_SIDE = 1600   # sharpness is always measured at this size, so 4K and phone photos are comparable


def clean(s):
    return re.sub(r"\s+", " ", s).strip()


def sharpness(bgr):
    """Variance of the 3x3 Laplacian on the grey image."""
    k = SHARPNESS_SIDE / max(bgr.shape[:2])
    if k < 1:
        bgr = cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    lap = cv2.Laplacian(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F, ksize=1)
    return float(lap[1:-1, 1:-1].var()) if min(lap.shape) > 2 else 0.0


def arabic_ratio(s):
    letters = [c for c in s if c.isalpha()]
    return sum("\u0600" <= c <= "\u06ff" for c in letters) / len(letters) if letters else 0.0


def order_items(res, rtl, min_conf=BOX_CONF_MIN):
    """Boxes -> rows from top to bottom, right-to-left inside a row for Arabic. [(word, box confidence), ...]"""
    boxes = []
    for t, s, p in zip(res["rec_texts"], res["rec_scores"], res["rec_polys"]):
        if s < min_conf or not t.strip():
            continue
        p = np.array(p)
        boxes.append({"t": t, "s": float(s), "cx": p[:, 0].mean(), "cy": p[:, 1].mean(),
                      "h": p[:, 1].max() - p[:, 1].min()})
    if not boxes:
        return []
    med_h = np.median([b["h"] for b in boxes])
    boxes.sort(key=lambda d: d["cy"])
    rows, cur = [], []
    for b in boxes:
        if cur and abs(b["cy"] - np.mean([c["cy"] for c in cur])) > 0.6 * med_h:
            rows.append(cur)
            cur = []
        cur.append(b)
    rows.append(cur)
    items = []
    for row in rows:
        row.sort(key=lambda d: d["cx"], reverse=rtl)
        for b in row:
            items += [(w, b["s"]) for w in b["t"].split()]
    return items


def choose(by_lang):
    """{'ar': result, 'en': result} of the same region -> the accepted reading, or None when there is no text."""
    items = {k: order_items(r, k == "ar") for k, r in by_lang.items()}
    conf = {k: float(np.mean([c for _, c in v])) for k, v in items.items() if v}
    if not conf:
        return None
    lang = max(("ar", "en"), key=lambda k: conf.get(k, -1))
    text = clean(" ".join(w for w, _ in items[lang]))
    routed = "ar" if arabic_ratio(text) > 0.5 else "en"      # the script decides the language
    if routed != lang and routed in conf:
        lang, text = routed, clean(" ".join(w for w, _ in items[routed]))
    return {"lang": lang, "text": text, "conf": round(conf[lang], 3),
            "status": "ok" if conf[lang] >= CONF_GATE else "low_confidence"}


class PaddleReader:
    """The notebook's two PaddleOCR engines. Any OCR can replace this class: it only needs a read(bgr) method
    that returns {'ar': r, 'en': r} with r = {rec_texts, rec_scores, rec_polys (4 points, full-frame pixels)}."""

    def __init__(self, device=None, max_side=1920, fast=False):
        import paddle
        from paddleocr import PaddleOCR
        self.max_side = max_side
        self.device = device or ("gpu" if paddle.device.is_compiled_with_cuda() and
                                 paddle.device.cuda.device_count() else "cpu")
        kw = {"device": self.device, "use_doc_orientation_classify": False, "use_doc_unwarping": False,
              "use_textline_orientation": False}
        if self.device == "cpu":
            kw["enable_mkldnn"] = False          # oneDNN fails with these models on PC processors
        self.engines = {}
        for lang in ("en", "ar"):
            extra = {}
            if fast:                             # small text finder: quicker on a processor, may miss small text
                extra = {"text_detection_model_name": "PP-OCRv5_mobile_det", "text_recognition_model_name":
                         {"en": "en_PP-OCRv5_mobile_rec", "ar": "arabic_PP-OCRv5_mobile_rec"}[lang]}
            else:
                extra = {"lang": lang}
            self.engines[lang] = PaddleOCR(**kw, **extra)

    def read(self, bgr):
        """Text is FOUND on a copy limited to max_side, but each line is CUT from the full-resolution frame."""
        out = {}
        for lang, e in self.engines.items():
            r = e.predict(bgr, text_det_limit_side_len=self.max_side, text_det_limit_type="max")[0]
            out[lang] = {"rec_texts": list(r["rec_texts"]), "rec_scores": [float(s) for s in r["rec_scores"]],
                         "rec_polys": [np.asarray(p).tolist() for p in r["rec_polys"]]}
        return out
