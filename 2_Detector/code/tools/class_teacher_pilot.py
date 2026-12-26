"""Phase 2b new-class teacher pilot (D60): which teacher may fill the new relation classes.

    <awps venv>/python -m tools.class_teacher_pilot --pilot C:/AWPS_cache/phase2b/pilot --device 0

Images: tools/pilot_sample.py `classes` (150 COCO train + 50 OI train with Window boxes).
Teachers (predictions cached in <pilot>/cls_preds_<teacher>.json):
  * yolo11x  - COCO-80 weights, for book, bowl, remote, keyboard, potted_plant, clock, umbrella
  * yoloe11l - YOLOE-11L text prompts, for plate, picture, lamp, mirror, window
  * owlv2b   - OWLv2-B/16 ensemble text prompts, same 5 classes
Scoring per class only on images exhaustive for it (COCO GT; LVIS exhaustive flags; OI Window
boxes with IsGroupOf boxes as ignore regions): P / R at IoU 0.5 over conf thresholds; the operating
conf = lowest conf with P >= 0.8 (gate). Writes reports/pseudo/class_pilot/class_pilot.{md,json}.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

COCO80 = {"book": "book", "bowl": "bowl", "remote": "remote", "keyboard": "keyboard",
          "potted_plant": "potted plant", "clock": "clock", "umbrella": "umbrella"}
OPEN = {"plate": "plate", "picture": "framed picture", "lamp": "lamp", "mirror": "mirror",
        "window": "window"}
CONFS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
GATE_P = 0.8


def load(pilot: Path):
    s = json.loads((pilot / "sample.json").read_text(encoding="utf-8"))["classes"]
    its = []
    for r in s["coco"]:
        its.append({"path": str(pilot / r["file"]), "gt": r["gt"], "exh": set(r["exhaustive"]), "ign": {}})
    for r in s["oi_window"]:
        p = pilot / r["file"]
        if not p.exists():
            continue
        W, H = Image.open(p).size
        box = lambda b: [b[0] * W, b[1] * H, b[2] * W, b[3] * H]
        its.append({"path": str(p), "gt": {"window": [box(b) for b in r["gt_norm"] if not b[4]]},
                    "exh": {"window"}, "ign": {"window": [box(b) for b in r["gt_norm"] if b[4]]}})
    return [i for i in its if Path(i["path"]).exists()]


def run_yolo11x(its, device):
    from ultralytics import YOLO
    m = YOLO("yolo11x.pt")
    inv = {v: k for k, v in COCO80.items()}
    out = {}
    for it in its:
        r = m.predict(it["path"], conf=0.05, device=device, verbose=False, max_det=300)[0]
        out[it["path"]] = [[*map(float, b), float(c), inv[r.names[int(k)]]]
                           for b, c, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())
                           if r.names[int(k)] in inv]
    return out


def run_yoloe(its, device):
    from ultralytics import YOLOE
    m = YOLOE("yoloe-11l-seg.pt")
    names = list(OPEN.values())
    m.set_classes(names, m.get_text_pe(names))
    inv = {v: k for k, v in OPEN.items()}
    out = {}
    for it in its:
        r = m.predict(it["path"], conf=0.05, device=device, verbose=False, max_det=300)[0]
        out[it["path"]] = [[*map(float, b), float(c), inv[names[int(k)]]]
                           for b, c, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]
    return out


def run_owlv2(its, device):
    import torch
    from transformers import Owlv2ForObjectDetection, Owlv2Processor
    name = "google/owlv2-base-patch16-ensemble"
    proc = Owlv2Processor.from_pretrained(name)
    model = Owlv2ForObjectDetection.from_pretrained(name).to(f"cuda:{device}").eval()
    keys = list(OPEN)
    texts = [[f"a photo of a {OPEN[k]}" for k in keys]]
    out = {}
    for it in its:
        im = Image.open(it["path"]).convert("RGB")
        inp = proc(text=texts, images=im, return_tensors="pt").to(f"cuda:{device}")
        with torch.no_grad():
            o = model(**inp)
        side = max(im.size)   # OWLv2 pads to a square: boxes are relative to the padded image
        res = proc.post_process_object_detection(o, threshold=0.05, target_sizes=[(side, side)])[0]
        boxes = []
        for b, sc, lb in zip(res["boxes"].tolist(), res["scores"].tolist(), res["labels"].tolist()):
            boxes.append([*b, sc, keys[lb]])
        out[it["path"]] = nms_per_class(boxes)
    return out


def nms_per_class(boxes, thr=0.5):
    keep = []
    for c in {b[5] for b in boxes}:
        bs = sorted([b for b in boxes if b[5] == c], key=lambda b: -b[4])
        while bs:
            t = bs.pop(0)
            keep.append(t)
            bs = [b for b in bs if iou_m(np.array([t[:4]]), np.array([b[:4]]))[0, 0] < thr]
    return keep


def iou_m(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    i = ix * iy
    ar = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return i / (ar(a)[:, None] + ar(b)[None, :] - i + 1e-9)


def ioa(a, b):
    """intersection / area(a) for a (N,4) vs b (M,4)."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    return ix * iy / ((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]) + 1e-9)[:, None]


def pr(its, preds, cls, conf):
    tp = npred = ngt = 0
    for it in its:
        if cls not in it["exh"]:
            continue
        gt = np.array(it["gt"].get(cls, [])).reshape(-1, 4)
        p = [b for b in preds.get(it["path"], []) if b[5] == cls and b[4] >= conf]
        p.sort(key=lambda b: -b[4])
        pb = np.array([b[:4] for b in p]).reshape(-1, 4)
        ign = it["ign"].get(cls, [])
        if ign and len(pb):
            m = ioa(pb, ign).max(1) >= 0.5
            pb = pb[~m] if not len(gt) else pb[~m | (iou_m(pb, gt).max(1) >= 0.5)]
        used = np.zeros(len(gt), bool)
        m = iou_m(pb, gt)
        for k in range(len(pb)):
            if len(gt):
                g = np.where(used, -1, m[k]).argmax()
                if m[k, g] >= 0.5 and not used[g]:
                    used[g] = True
                    tp += 1
        npred += len(pb)
        ngt += len(gt)
    return tp, npred, ngt


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pilot", type=Path, required=True)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", type=Path, default=Path("reports/pseudo/class_pilot"))
    a = ap.parse_args(argv)
    its = load(a.pilot)
    print(f"{len(its)} images")
    runs = {"yolo11x": (run_yolo11x, list(COCO80)), "yoloe11l": (run_yoloe, list(OPEN)),
            "owlv2b": (run_owlv2, list(OPEN))}
    res = {}
    for t, (fn, classes) in runs.items():
        cache = a.pilot / f"cls_preds_{t}.json"
        if cache.exists():
            preds = json.loads(cache.read_text())
        else:
            preds = fn(its, a.device)
            cache.write_text(json.dumps(preds))
        for c in classes:
            curve = []
            for cf in CONFS:
                tp, n, g = pr(its, preds, c, cf)
                curve.append({"conf": cf, "P": round(tp / n, 3) if n else None, "R": round(tp / g, 3) if g else None,
                              "pred": n, "gt": g})
            ok = [x for x in curve if x["P"] is not None and x["P"] >= GATE_P and x["pred"] >= 5]
            op = ok[0] if ok else None
            best_f1 = max(curve, key=lambda x: 0 if not x["P"] or not x["R"] else 2 * x["P"] * x["R"] / (x["P"] + x["R"]))
            n_img = sum(1 for i in its if c in i["exh"])
            res[f"{c}|{t}"] = {"class": c, "teacher": t, "exhaustive_images": n_img, "gt": curve[0]["gt"],
                               "operating": op, "best_f1": best_f1, "pass": bool(op and op["R"] and op["R"] >= 0.3),
                               "curve": curve}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "class_pilot.json").write_text(json.dumps(res, indent=1))
    L = ["# New-class teacher pilot (200 train images, laptop GPU, 0 CU)", "",
         f"IoU 0.5, scored only on images exhaustive for the class. Operating conf = lowest conf with "
         f"P >= {GATE_P} (>= 5 predictions). Pass = such a conf exists with R >= 0.30 (a fill that adds at "
         "least a third of the missing boxes; precision is what protects the labels).", "",
         "| class | teacher | exh. images | GT | operating conf | P | R | best-F1 conf (P / R) | pass |",
         "|---|---|---:|---:|---:|---:|---:|---|---|"]
    for k, r in res.items():
        op = r["operating"] or {}
        b = r["best_f1"]
        L.append(f"| {r['class']} | {r['teacher']} | {r['exhaustive_images']} | {r['gt']} | {op.get('conf', '-')} | "
                 f"{op.get('P', '-')} | {op.get('R', '-')} | {b['conf']} ({b['P']} / {b['R']}) | "
                 f"{'yes' if r['pass'] else '**no**'} |")
    (a.out / "class_pilot.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
