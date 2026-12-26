"""B2 fill of the 34 v1 classes on new v2 sources with Baseline A as teacher (D56).

Rules = pipeline.pseudo_label B2 (config/pipeline.yaml -> pseudo_label): conf 0.5 (per_class_conf
floors), only classes not exhaustive on the image, a pseudo box is dropped if it overlaps a real box
of the same class (IoU >= iou_suppress) or of another class (IoU >= cross_class_iou). Train images
only (the caller passes only train images). Real labels are never modified: pseudo boxes go to
--out/<stem>.txt, merged at build time.

    python -m tools.teacher_fill --images DIR --labels DIR --out DIR --exhaustive banknote \
        --weights C:/AWPS_cache/val_pack/runs/B_baselineA/weights/best.pt --device 0
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from awps_od.utils.classes import name_to_id, names
from evaluation.class_masked_eval import box_iou
from pipeline.common import pipeline_config

NC_V1 = 34


def read_real(lbl: Path, W: int, H: int) -> list[tuple[int, list[float]]]:
    out = []
    if lbl.exists():
        for line in lbl.read_text().splitlines():
            v = line.split()
            if not v:
                continue
            c, *r = int(v[0]), *map(float, v[1:])
            if len(r) > 4:   # polygon -> box
                xs, ys = r[0::2], r[1::2]
                r = [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)]
            cx, cy, w, h = r[:4]
            out.append((c, [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]))
    return out


def fill_image(real, pred: np.ndarray, exhaustive: set[int], pcfg: dict, nm: list[str]):
    """real [(c, xyxy)], pred (P,6) xyxy conf cls -> kept pseudo [(c, xyxy, conf)], drop reasons."""
    floor = {name_to_id()[k]: v for k, v in (pcfg.get("per_class_conf") or {}).items()}
    rb = np.array([b for _, b in real]).reshape(-1, 4)
    rc = np.array([c for c, _ in real], int)
    kept, why = [], Counter()
    for x1, y1, x2, y2, p, c in sorted(pred.tolist(), key=lambda t: -t[4]):
        c = int(c)
        if c >= NC_V1 or c in exhaustive:
            why["exhaustive"] += 1
            continue
        if p < max(pcfg["conf"], floor.get(c, 0)):
            why["conf"] += 1
            continue
        b = np.array([[x1, y1, x2, y2]])
        if len(rb):
            iou = box_iou(b, rb)[0]
            if ((rc == c) & (iou >= pcfg["iou_suppress"])).any():
                why["same_class_real"] += 1
                continue
            if ((rc != c) & (iou >= pcfg["cross_class_iou"])).any():
                why["cross_class_real"] += 1
                continue
        if any(k == c and box_iou(b, np.array([kb]))[0, 0] >= pcfg["iou_suppress"] for k, kb, _ in kept):
            why["dup"] += 1
            continue
        kept.append((c, [x1, y1, x2, y2], p))
    return kept, why


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--images", required=True, nargs="+")
    ap.add_argument("--labels", required=True, nargs="+", help="real label dir per --images dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--exhaustive", default="", help="comma list of v1 class names labelled exhaustively")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--only", default="", help="text file of image stems to fill (train images); default all")
    a = ap.parse_args(argv)
    from ultralytics import YOLO

    pcfg = pipeline_config()["pseudo_label"]
    nm = names()
    exh = {name_to_id()[x] for x in a.exhaustive.split(",") if x and x in name_to_id()}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(a.weights)
    stats, why_all, n_img = Counter(), Counter(), 0
    for img_dir, lbl_dir in zip(a.images, a.labels):
        files = sorted(p for p in Path(img_dir).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if a.only:
            keep = set(Path(a.only).read_text().split())
            files = [f for f in files if f.stem in keep]
        for s in range(0, len(files), a.batch):
            chunk = files[s:s + a.batch]
            for f, r in zip(chunk, model.predict([str(f) for f in chunk], imgsz=a.imgsz, conf=0.1,
                                                 device=a.device, verbose=False)):
                H, W = r.orig_shape
                b = r.boxes
                pred = np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None],
                                       b.cls.cpu().numpy()[:, None]], 1) if len(b) else np.zeros((0, 6))
                kept, why = fill_image(read_real(Path(lbl_dir) / f"{f.stem}.txt", W, H), pred, exh, pcfg, nm)
                why_all.update(why)
                n_img += 1
                lines = [f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"
                         for c, (x1, y1, x2, y2), _ in kept]
                stats.update(nm[c] for c, _, _ in kept)
                (out / f"{f.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    rep = {"images": n_img, "pseudo_boxes": dict(stats.most_common()), "dropped": dict(why_all),
           "rules": {k: pcfg[k] for k in ("conf", "per_class_conf", "iou_suppress", "cross_class_iou")},
           "weights": a.weights, "exhaustive": sorted(nm[c] for c in exh)}
    (out / "_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
