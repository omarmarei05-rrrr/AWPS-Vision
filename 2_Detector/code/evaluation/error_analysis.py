"""Error analysis of a trained model on VAL (never test): where does it fail, and why?

    python -m evaluation.error_analysis --weights <Drive>/runs/B_baselineA/weights/best.pt \
        --name baselineA --device 0 --imgsz 416

Outputs reports_dir/error_analysis/<name>/:
    report.md            per-class AP50 / AP50-95 / recall at the best-F1 confidence, per source,
                         per scene (indoor/outdoor/unknown), per box size (small/medium/large),
                         the most confused class pairs, and a ranked list of candidate fixes
    confusions.csv       (true class, predicted class, count) for wrong-class detections
    gallery_<class>.jpg  per weak class: missed boxes (red) and confident false positives (blue)
    ultralytics/         Ultralytics val plots (confusion matrix, PR curves) for the same split
Only val is allowed (evaluation/guard.py): error analysis drives the improvement runs, so using
test here would be tuning on the test set.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from awps_od.utils.classes import load_classes, name_to_id
from awps_od.utils.config import path, resolve_path
from evaluation.class_masked_eval import box_iou, evaluate, load_split, scene_of, summarize
from evaluation.guard import require_split_access

SIZE_BINS = {"small": (0, 32 ** 2), "medium": (32 ** 2, 96 ** 2), "large": (96 ** 2, 1e12)}  # px^2, COCO


def size_of(b: np.ndarray, scale: float) -> str:
    a = (b[2] - b[0]) * (b[3] - b[1]) * scale * scale
    return next(k for k, (lo, hi) in SIZE_BINS.items() if lo <= a < hi)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--data-dir", help="default: processed_dir")
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--gallery-classes", type=int, default=8, help="weakest N classes get a gallery")
    a = ap.parse_args(argv)
    require_split_access("val")
    from PIL import Image, ImageDraw
    from ultralytics import YOLO

    from pipeline.common import pipeline_config

    cfg = pipeline_config()
    cls = load_classes()
    names = [c.name for c in cls]
    n2i = name_to_id()
    data_dir = resolve_path(a.data_dir) if a.data_dir else path("processed_dir")
    out = path("reports_dir") / "error_analysis" / a.name
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(resolve_path(a.weights)), task="detect")
    rows = load_split(data_dir, "val")
    recs, confusions = [], Counter()
    misses, fps = defaultdict(list), defaultdict(list)
    for r in rows:
        res = model.predict(str(r["_img"]), imgsz=a.imgsz, conf=a.conf, device=a.device, verbose=False)[0]
        H, W = res.orig_shape
        gt = defaultdict(list)
        for line in r["_lbl"].read_text().splitlines() if r["_lbl"].exists() else []:
            if line.split():
                c, cx, cy, w, h = (float(x) for x in line.split())
                gt[int(c)].append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
        pred = defaultdict(list)
        if res.boxes is not None:
            for xyxy, c, p in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), res.boxes.conf.tolist()):
                if int(c) < len(names):           # a model with a different class list cannot crash this
                    pred[int(c)].append([*xyxy, p])
        gt = {c: np.array(v) for c, v in gt.items()}
        pred = {c: np.array(v) for c, v in pred.items()}
        scale = a.imgsz / max(W, H)               # size bins measured at the model's input size
        recs.append({"gt": gt, "pred": pred, "exhaustive": r["_exhaustive"], "source": r["source"],
                     "scene": scene_of(set(gt), cfg["scene"], n2i), "group": r.get("group_id", ""),
                     "img": r["_img"], "scale": scale})
        # wrong-class confusions and per-class misses / confident FPs (conf >= 0.25)
        allp = [(c, p) for c, ps in pred.items() for p in ps if p[4] >= 0.25]
        for c, g in gt.items():
            for b in g:
                best = max(((box_iou(b[None], p[None, :4])[0, 0], pc) for pc, p in allp), default=(0, -1))
                if best[0] >= 0.5 and best[1] != c:
                    confusions[(names[c], names[best[1]])] += 1
                same = [p for pc, p in allp if pc == c]
                if not same or box_iou(b[None], np.array(same)[:, :4]).max() < 0.5:
                    misses[c].append((r["_img"], b))
        for c, ps in pred.items():
            g = gt.get(c, np.zeros((0, 4)))
            for p in ps:
                if p[4] >= 0.5 and c in r["_exhaustive"] and (len(g) == 0 or box_iou(p[None, :4], g).max() < 0.5):
                    fps[c].append((r["_img"], p))

    ids = [c.id for c in cls]
    subsets = {"overall": recs}
    for s in sorted({r["source"] for r in recs}):
        subsets[f"source:{s}"] = [r for r in recs if r["source"] == s]
    for sc in ("indoor", "outdoor", "unknown"):
        subsets[f"scene:{sc}"] = [r for r in recs if r["scene"] == sc]
    overall = evaluate(recs, ids)
    L = [f"# Error analysis: {a.name} on val ({len(recs)} images, imgsz {a.imgsz})", "",
         "Val only - test is locked. AP masked like class_masked_eval (unlabelled classes are not FPs).", "",
         "| subset | images | mAP50 | mAP50-95 |", "|---|---:|---:|---:|"]
    for k, rs in subsets.items():
        s = summarize(evaluate(rs, ids)) if rs else {"map50": float("nan"), "map50_95": float("nan")}
        L.append(f"| {k} | {len(rs)} | {s['map50']:.3f} | {s['map50_95']:.3f} |")
    # per class + per size recall at IoU 0.5 for confident predictions
    size_hits = defaultdict(lambda: Counter())
    for r in recs:
        for c, g in r["gt"].items():
            ps = r["pred"].get(c, np.zeros((0, 5)))
            ps = ps[ps[:, 4] >= 0.25] if len(ps) else ps
            for b in g:
                k = size_of(b, r["scale"])
                size_hits[(c, k)]["n"] += 1
                if len(ps) and box_iou(b[None], ps[:, :4]).max() >= 0.5:
                    size_hits[(c, k)]["hit"] += 1
    L += ["", "## Per class (sorted by AP50-95)", "",
          "| class | tier | GT boxes | AP50 | AP50-95 | recall small | recall medium | recall large | misses (conf>=.25) | confident FPs |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    order = sorted([c for c in ids if overall[c]["n_gt"]], key=lambda c: overall[c]["ap50_95"])
    rec = lambda c, k: (f"{size_hits[(c, k)]['hit'] / size_hits[(c, k)]['n']:.2f} ({size_hits[(c, k)]['n']})"  # noqa: E731
                        if size_hits[(c, k)]["n"] else "-")
    for c in order:
        v = overall[c]
        L.append(f"| {names[c]} | {cls[c].tier} | {v['n_gt']} | {v['ap50']:.3f} | {v['ap50_95']:.3f} | "
                 f"{rec(c, 'small')} | {rec(c, 'medium')} | {rec(c, 'large')} | {len(misses[c])} | {len(fps[c])} |")
    L += ["", "## Most confused class pairs (true -> predicted, IoU >= 0.5, conf >= 0.25)", "",
          "| true | predicted | count |", "|---|---|---:|"]
    L += [f"| {t} | {p} | {n} |" for (t, p), n in confusions.most_common(15)]
    with open(out / "confusions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["true", "predicted", "count"])
        w.writerows([(t, p, n) for (t, p), n in confusions.most_common()])
    # candidate fixes: rule-based hints for the improvement runs (Omar picks two)
    hints = []
    for c in order[:a.gallery_classes]:
        sm, lg = size_hits[(c, "small")], size_hits[(c, "large")]
        if sm["n"] >= 20 and sm["hit"] / sm["n"] < 0.3:
            hints.append(f"{names[c]}: small objects missed (recall {sm['hit'] / sm['n']:.2f}) -> larger imgsz / less downscaling")
        if overall[c]["n_gt"] < 100:
            hints.append(f"{names[c]}: only {overall[c]['n_gt']} VAL boxes -> its AP is noisy; check its TRAIN "
                         "count in dataset_stats.md (viability rule) before choosing a data fix")
        if len(fps[c]) > len(misses[c]) and len(fps[c]) >= 20:
            hints.append(f"{names[c]}: confident false positives dominate -> label review / hard negatives")
        top = [(p, n) for (t, p), n in confusions.items() if t == names[c]]
        if top:
            p, n = max(top, key=lambda x: x[1])
            if n >= 10:
                hints.append(f"{names[c]}: confused with {p} ({n}x) -> class definition / mapping check")
        if lg["n"] >= 20 and lg["hit"] / lg["n"] < 0.6:
            hints.append(f"{names[c]}: large objects missed (recall {lg['hit'] / lg['n']:.2f}) -> check box definition (e.g. whole staircase)")
    L += ["", "## Candidate fixes (rule-based hints; Omar chooses the two improvement runs)", ""]
    L += [f"- {h}" for h in hints] or ["- no strong pattern found"]
    # galleries for the weakest classes
    for c in order[:a.gallery_classes]:
        tiles = []
        for kind, items, col in (("miss", misses[c][:8], (230, 30, 30)), ("fp", fps[c][:4], (30, 90, 230))):
            for img, b in items:
                with Image.open(img) as im:
                    im = im.convert("RGB")
                    d = ImageDraw.Draw(im)
                    d.rectangle(list(b[:4]), outline=col, width=max(2, im.width // 150))
                    im.thumbnail((320, 320))
                    tiles.append(im)
        if tiles:
            g = Image.new("RGB", (4 * 320, ((len(tiles) + 3) // 4) * 320), "white")
            for k, im in enumerate(tiles):
                g.paste(im, ((k % 4) * 320, (k // 4) * 320))
            g.save(out / f"gallery_{names[c]}.jpg", quality=85)
    L += ["", f"Galleries (red = missed GT, blue = confident FP): gallery_<class>.jpg for "
          f"{', '.join(names[c] for c in order[:a.gallery_classes])}."]
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "per_class.json").write_text(json.dumps({names[c]: overall[c] for c in order}, indent=1))
    # Ultralytics' own plots (confusion matrix, PR curves) on the same val split
    try:
        model.val(data=str(data_dir / "data.yaml"), split="val", imgsz=a.imgsz, device=a.device,
                  project=str(out), name="ultralytics", exist_ok=True, plots=True, verbose=False)
    except Exception as e:  # noqa: BLE001 - the custom report above is the main output
        print("ultralytics val plots skipped:", e)
    print("\n".join(L[:12]))
    print(f"report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
