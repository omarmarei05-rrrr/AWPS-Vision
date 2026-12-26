"""Class confusion from cached val predictions (analysis only, Phase 2a / D55).

GT side: every GT box of a focus class is matched first to a same-class prediction
(IoU >= 0.5, conf >= --conf) -> "correct"; else to the best other-class prediction -> "as <cls>";
else "missed". A GT box of another class at IoU >= 0.5 with the same object (dual labels) is
reported separately as "dual".
Pred side: focus-class predictions (conf >= --conf) not matched to a same-class GT -> the class of
the best-overlapping GT (IoU >= 0.5) or "background" (split exhaustive / non-exhaustive).
Run on val raw labels and on the gold 300 (exhaustive for all classes).

    python -m tools.confusion --data-dir C:/AWPS_cache/val_pack --gold C:/AWPS_cache/phase1/gold \
        --preds C:/AWPS_cache/phase1/preds/preds_B_baselineA_val.npz --run B_baselineA
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from evaluation.class_masked_eval import box_iou, load_split, split_flat
from tools.gold_score import read_boxes, yolo_boxes

GROUPS = {"vehicles": ["car", "truck", "bus", "tuk_tuk", "motorcycle"],
          "street": ["pole", "traffic_sign"]}


def names() -> list[str]:
    import yaml
    y = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "config" / "classes.yaml"))
    return [c["name"] for c in sorted(y["classes"], key=lambda c: c["id"])]


def analyse(images, focus: list[int], conf: float):
    """images: iterable of (source, gt [(c, box)], pred (P,6), exhaustive set). Returns counters."""
    gt_side = defaultdict(Counter)            # gt class -> outcome
    gt_src = defaultdict(Counter)             # (gt class, source) -> outcome
    pred_side = defaultdict(Counter)          # pred class -> outcome
    for src, gt, pred, exh in images:
        pred = pred[pred[:, 4] >= conf] if len(pred) else np.zeros((0, 6))
        gb = np.array([b for _, b in gt]).reshape(-1, 4)
        gc = np.array([c for c, _ in gt], int)
        iou = box_iou(gb, pred[:, :4]) if len(gb) and len(pred) else np.zeros((len(gb), len(pred)))
        pc = pred[:, 5].astype(int)
        for i, c in enumerate(gc):
            if c not in focus:
                continue
            row = iou[i]
            same = (pc == c) & (row >= 0.5)
            if same.any():
                out = "correct"
            else:
                other = np.where((pc != c) & (row >= 0.5))[0]
                if len(other):
                    k = other[np.argmax(row[other] * pred[other, 4])]
                    k_cls = pc[k]
                    dual = any(gc[j] == k_cls and box_iou(gb[j:j + 1], gb[i:i + 1])[0, 0] >= 0.5
                               for j in range(len(gc)) if j != i)
                    out = f"dual:{k_cls}" if dual else f"as:{k_cls}"
                else:
                    out = "missed"
            gt_side[c][out] += 1
            gt_src[(c, src)][out] += 1
        for k in np.where(np.isin(pc, focus))[0]:
            c = pc[k]
            col = iou[:, k] if len(gb) else np.zeros(0)
            if len(gb) and ((gc == c) & (col >= 0.5)).any():
                continue
            if len(gb) and (col >= 0.5).any():
                j = np.argmax(col)
                pred_side[c][f"on:{gc[j]}"] += 1
            else:
                pred_side[c]["bg_exh" if c in exh else "bg_nonexh"] += 1
    return gt_side, gt_src, pred_side


def fmt_gt(gt_side, focus, nm, top_other=4):
    cols = focus
    lines = ["| GT \\ pred | n | " + " | ".join(nm[c] for c in cols) + " | other (top) | missed | dual-labelled |",
             "|---|---|" + "---|" * (len(cols) + 3)]
    for c in focus:
        cnt = gt_side[c]
        n = sum(cnt.values())
        if not n:
            continue
        pct = lambda v: f"{100 * v / n:.1f}"
        cells = [pct(cnt["correct"]) if d == c else pct(cnt[f"as:{d}"]) for d in cols]
        oth = Counter({int(k[3:]): v for k, v in cnt.items() if k.startswith("as:") and int(k[3:]) not in cols})
        oth_s = ", ".join(f"{nm[k]} {pct(v)}" for k, v in oth.most_common(top_other)) or "-"
        dual = sum(v for k, v in cnt.items() if k.startswith("dual:"))
        lines.append(f"| {nm[c]} | {n} | " + " | ".join(cells) + f" | {oth_s} | {pct(cnt['missed'])} | {pct(dual)} |")
    return "\n".join(lines)


def fmt_pred(pred_side, focus, nm, top=4):
    lines = ["| pred | unmatched FPs | on GT of other class (top) | background, exhaustive | background, non-exh. |",
             "|---|---|---|---|---|"]
    for c in focus:
        cnt = pred_side[c]
        n = sum(cnt.values())
        if not n:
            continue
        on = Counter({int(k[3:]): v for k, v in cnt.items() if k.startswith("on:")})
        on_s = ", ".join(f"{nm[k]} {100 * v / n:.1f}" for k, v in on.most_common(top)) or "-"
        lines.append(f"| {nm[c]} | {n} | {on_s} | {100 * cnt['bg_exh'] / n:.1f} | {100 * cnt['bg_nonexh'] / n:.1f} |")
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", default="reports/eval")
    a = ap.parse_args(argv)
    from PIL import Image

    nm = names()
    n2i = {n: i for i, n in enumerate(nm)}
    rows = load_split(Path(a.data_dir), "val")
    z = np.load(a.preds, allow_pickle=False)
    preds = split_flat(z["ids"].tolist(), z["boxes"])
    val_imgs, by_id = [], {}
    for r in rows:
        with Image.open(r["_img"]) as im:
            W, H = im.size
        p = preds.get(r["image_id"], np.zeros((0, 6)))
        by_id[r["image_id"]] = (r["source"], W, H, p)
        val_imgs.append((r["source"], yolo_boxes(r["_lbl"], W, H), p, r["_exhaustive"]))

    key = {r["gold_id"]: r["image_id"] for r in csv.DictReader(open("reports/gold/gold_key.csv", encoding="utf-8"))}
    gold_rows = []
    for f in sorted(Path(a.gold).glob("pack_*/labels_*.csv")):
        gold_rows += list(csv.DictReader(open(f, encoding="utf-8")))
    size = {r["gold_id"]: (float(r["img_w"]), float(r["img_h"])) for r in gold_rows}
    gold_imgs = []
    for gid, boxes in read_boxes(gold_rows, n2i).items():
        src, W, H, p = by_id[key[gid]]
        gw, gh = size[gid]
        s = np.array([W / gw, H / gh, W / gw, H / gh])
        gold_imgs.append((src, [(c, list(np.array(b) * s)) for c, b in boxes], p, set(range(len(nm)))))

    md = [f"# Confusion analysis - {a.run} (val, conf >= {a.conf}, IoU 0.5)", "",
          "Generated by `python -m tools.confusion` (D55, analysis only). Rows = GT boxes, % of row.",
          "`as X` = no same-class prediction, best other-class prediction is X. `dual-labelled` = the",
          "object also has a GT box of the predicted class (not a real confusion).",
          "Pred side: focus-class predictions with no same-class GT; non-exhaustive background may be a",
          "real unlabelled object.", ""]
    for title, imgs in (("gold 300 (exhaustive)", gold_imgs), ("val raw (5,677 images)", val_imgs)):
        for g, cls in GROUPS.items():
            focus = [n2i[c] for c in cls]
            gt_side, gt_src, pred_side = analyse(imgs, focus, a.conf)
            md += [f"## {title} - {g}", "", "GT side:", "", fmt_gt(gt_side, focus, nm), "",
                   "Pred side:", "", fmt_pred(pred_side, focus, nm), ""]
            if title.startswith("val"):
                md += ["Per source (GT rows with >= 30 boxes): correct / top confusion / missed", "",
                       "| class | source | n | correct | top other-class | missed |", "|---|---|---|---|---|---|"]
                for (c, src), cnt in sorted(gt_src.items(), key=lambda kv: (kv[0][0], -sum(kv[1].values()))):
                    n = sum(cnt.values())
                    if n < 30:
                        continue
                    conf_ = Counter({k: v for k, v in cnt.items() if k.startswith("as:")})
                    tc = ", ".join(f"{nm[int(k[3:])]} {100 * v / n:.1f}" for k, v in conf_.most_common(2)) or "-"
                    md.append(f"| {nm[c]} | {src} | {n} | {100 * cnt['correct'] / n:.1f} | {tc} | {100 * cnt['missed'] / n:.1f} |")
                md.append("")
    out = Path(a.out) / f"confusion_{a.run}_val.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
