"""Reading logic. order_items, clean, arabic_ratio, sharpness and the ar/en choice are the notebook's
(AWPS_OCR_photo_test.ipynb, sections 2 and 6); assign_objects / read_groups apply them once per detected object."""
import re

import numpy as np


def clean(s):
    return re.sub(r"\s+", " ", s).strip()


def sharpness(bgr):
    """Variance of the Laplacian, as in the notebook (PIL "L" grey = ITU-R 601 weights)."""
    from PIL import Image
    g = np.asarray(Image.fromarray(bgr[:, :, ::-1]).convert("L"), dtype=np.float64)
    if min(g.shape) < 3:
        return 0.0
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4.0 * g[1:-1, 1:-1]
    return float(lap.var())


def arabic_ratio(s):
    letters = [c for c in s if c.isalpha()]
    return 0.0 if not letters else sum("\u0600" <= c <= "\u06ff" for c in letters) / len(letters)


def order_items(res, rtl, min_conf=0.5):
    """Ordered [(word, box_confidence), ...]. res: rec_texts, rec_scores, rec_polys."""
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


def choose(by_lang, min_conf, gate):
    """The notebook's read_image choice: best mean confidence, then route by script, then the trust gate."""
    items = {k: order_items(r, k == "ar", min_conf) for k, r in by_lang.items()}
    conf = {k: float(np.mean([c for _, c in v])) for k, v in items.items() if v}
    if not conf:
        return None
    lang = max(("ar", "en"), key=lambda k: conf.get(k, -1))            # tie -> "ar", as in the notebook
    text = clean(" ".join(w for w, _ in items[lang]))
    routed = "ar" if arabic_ratio(text) > 0.5 else "en"
    if routed != lang and routed in conf:
        lang, text = routed, clean(" ".join(w for w, _ in items[routed]))
    return {"lang": lang, "text": text, "conf": round(conf[lang], 3),
            "status": "ok" if conf[lang] >= gate else "low_confidence"}


def owner(poly, objects, overlap_min):
    """Index of the smallest object holding >= overlap_min of the text box, or None."""
    p = np.array(poly, dtype=float)
    x0, y0, x1, y1 = p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()
    area, best = max((x1 - x0) * (y1 - y0), 1e-6), None
    for i, o in enumerate(objects):
        a, b, c, d = o["box"]
        inter = max(0, min(x1, c) - max(x0, a)) * max(0, min(y1, d) - max(y0, b))
        size = (c - a) * (d - b)
        if inter / area >= overlap_min and (best is None or size < best[0]):
            best = (size, i)
    return None if best is None else best[1]


def read_groups(results, objects, cfg):
    """results {lang: res} for one frame -> one reading per object that carries text, plus one for free text."""
    groups = {}
    for lang, res in results.items():
        for t, s, p in zip(res["rec_texts"], res["rec_scores"], res["rec_polys"]):
            g = groups.setdefault(owner(p, objects, cfg["overlap_min"]), {})
            r = g.setdefault(lang, {"rec_texts": [], "rec_scores": [], "rec_polys": []})
            r["rec_texts"].append(t); r["rec_scores"].append(s); r["rec_polys"].append(p)
    out = []
    for i, by_lang in groups.items():
        c = choose(by_lang, cfg["box_conf_min"], cfg["conf_gate"])
        if c:
            c["object"] = None if i is None else objects[i]["name"]
            c["object_box"] = None if i is None else objects[i]["box"]
            c["polys"] = by_lang[c["lang"]]["rec_polys"]
            out.append(c)
    return out


def sentence(r):
    """[(voice language, words), ...] for one accepted reading."""
    if r["object"] is None:
        return [("en", "I can see text:"), (r["lang"], r["text"])]
    name = r["object"].replace("_", " ")
    tail = "on its label" if name == "bottle" else "on it"
    return [("en", f"I can see {article(name)} with text"), (r["lang"], r["text"]), ("en", tail)]


def article(name):
    return ("an " if name[0] in "aeiou" else "a ") + name
