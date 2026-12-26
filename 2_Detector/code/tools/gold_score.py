"""Score a run on the gold 300 (D54): weighted to all of val, with stratified bootstrap CIs.

    python -m tools.gold_score --data-dir C:/AWPS_cache/val_pack --gold C:/AWPS_cache/phase1/gold \
        --preds C:/AWPS_cache/phase1/preds/preds_B_baselineA_val.npz --run B_baselineA

Gold = reviewed labels (pack_X/labels_X.csv, tools.gold_collect), exhaustive for every class.
Weights: Horvitz-Thompson, w = 1/pi with pi = 1 - prod_k (1 - drawn_k / eligible_k) over every
selection cell k (stratum x source, tools.gold_subset) the image was eligible for. The `weight`
column of gold_key.csv is not used: its random-stratum pools are double counted by the fallback
draw in gold_subset (e.g. coco2017 random 4616 'available' vs 2384 val images) and it ignores that
an image can be drawn by more than one stratum. Eligibility is recomputed from the val labels and
the Baseline A predictions exactly as gold_subset does (pool = all eligible groups; the 300 groups
removed by earlier strata are ignored, < 6% of any pool).
Also writes: the same 300 images scored against the ORIGINAL val labels (raw / masked, same
weights) = paired label-bias estimate; pre-fill bias (kept/edited/added/deleted rates); original
label error rates (missing / wrong class / bad box / spurious) per class.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict

import numpy as np

from awps_od.utils.classes import load_classes, name_to_id
from awps_od.utils.config import path, resolve_path
from evaluation.class_masked_eval import IOU_THRS, box_iou, load_split, match_image, split_flat
from tools.gold_subset import PRIORITY, SUSPECT_CONF

RS = np.linspace(0, 1, 101)
BAD_BOX_IOU = 0.98      # same object, same class, IoU below this = box edited (gold_collect rule)


def ap_weighted(conf: np.ndarray, tp: np.ndarray, w: np.ndarray, n_gt: float) -> np.ndarray:
    """COCO 101-point AP per IoU threshold with per-prediction weights. Inputs sorted by -conf."""
    if n_gt <= 0:
        return np.full(len(IOU_THRS), np.nan)
    if len(conf) == 0:
        return np.zeros(len(IOU_THRS))
    ctp = np.cumsum(tp * w[:, None], 0)
    cfp = np.cumsum(~tp * w[:, None], 0)
    rec, prec = ctp / n_gt, ctp / np.maximum(ctp + cfp, 1e-12)
    out = np.zeros(len(IOU_THRS))
    for t in range(len(IOU_THRS)):
        p = np.append(np.maximum.accumulate(prec[::-1, t])[::-1], 0.0)
        out[t] = p[np.minimum(np.searchsorted(rec[:, t], RS, side="left"), len(p) - 1)].mean()
    return out


def read_boxes(rows: list[dict], n2i: dict) -> dict[str, list[tuple[int, list[float]]]]:
    out = defaultdict(list)
    for r in rows:
        out[r["gold_id"]]
        if r["class_name"] != "__none__":
            out[r["gold_id"]].append((n2i[r["class_name"]], [float(r[k]) for k in ("x1", "y1", "x2", "y2")]))
    return out


def yolo_boxes(lbl, W, H):
    out = []
    if lbl.exists():
        for line in lbl.read_text().splitlines():
            if line.split():
                c, cx, cy, w, h = (float(x) for x in line.split()[:5])
                out.append((int(c), [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]))
    return out


class Scorer:
    """Per class: predictions over all images sorted by conf, with image index and tp[10]."""

    def __init__(self, imgs: list[dict], key: str, nc: int, exhaustive_all: bool):
        self.n = len(imgs)
        self.cls = {}
        for c in range(nc):
            conf, tp, idx, ngt = [], [], [], np.zeros(self.n)
            for i, im in enumerate(imgs):
                g = np.array([b for k, b in im[key] if k == c]).reshape(-1, 4)
                ngt[i] = len(g)
                p = im["pred"].get(c)
                if p is None or len(p) == 0:
                    continue
                p = p[np.argsort(-p[:, 4], kind="stable")]
                cf, t, keep = match_image(p, g, exhaustive_all or c in im["exh"])
                conf.append(cf[keep]); tp.append(t[keep]); idx.append(np.full(keep.sum(), i))
            if conf:
                conf, tp, idx = np.concatenate(conf), np.concatenate(tp), np.concatenate(idx)
                o = np.argsort(-conf, kind="stable")
                conf, tp, idx = conf[o], tp[o], idx[o]
            else:
                conf, tp, idx = np.zeros(0), np.zeros((0, 10), bool), np.zeros(0, int)
            self.cls[c] = (conf, tp, idx, ngt)

    def ap(self, c: int, wimg: np.ndarray) -> np.ndarray:
        conf, tp, idx, ngt = self.cls[c]
        return ap_weighted(conf, tp, wimg[idx], float((ngt * wimg).sum()))

    def classes_with_gt(self) -> list[int]:
        return [c for c, v in self.cls.items() if v[3].sum() > 0]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--elig-preds", default=None,
                    help="predictions used for gold-cell eligibility / weights (default --preds); "
                         "pass the Baseline A preds when comparing another run to A (D66)")
    a = ap.parse_args(argv)
    cls, n2i = load_classes(), name_to_id()
    names = [c.name for c in cls]
    nc = len(names)
    gold_dir = resolve_path(a.gold)
    rows = {r["image_id"]: r for r in load_split(resolve_path(a.data_dir), "val")}
    z = np.load(resolve_path(a.preds), allow_pickle=False)
    pred_all = split_flat(z["ids"].tolist(), z["boxes"])
    if a.elig_preds:
        ze = np.load(resolve_path(a.elig_preds), allow_pickle=False)
        pred_elig = split_flat(ze["ids"].tolist(), ze["boxes"])
    else:
        pred_elig = pred_all
    from PIL import Image

    # --- eligibility of every val group for every selection cell (as tools.gold_subset) ---
    elig = defaultdict(set)        # (stratum, source) -> groups
    img_cells = {}
    for iid, r in rows.items():
        grp = r.get("group_id") or iid
        with Image.open(r["_img"]) as im:
            W, H = im.size
        r["_wh"] = (W, H)
        gt = defaultdict(list)
        for c, b in yolo_boxes(r["_lbl"], W, H):
            gt[c].append(b)
        p = pred_elig.get(iid, np.zeros((0, 6)))
        sus = set()
        for c in {int(x) for x in p[p[:, 4] >= SUSPECT_CONF][:, 5]}:
            if c in r["_exhaustive"]:
                continue
            pc = p[(p[:, 5] == c) & (p[:, 4] >= SUSPECT_CONF)][:, :4]
            g = np.array(gt.get(c, []), float).reshape(-1, 4)
            if len(g) == 0 or (box_iou(pc, g).max(1) < 0.5).any():
                sus.add(c)
        cells = [("random", r["source"])]
        for nm in PRIORITY:
            if n2i[nm] in sus:
                cells.append((f"{nm}:suspect", r["source"]))
            if n2i[nm] in gt:
                cells.append((f"{nm}:gt", r["source"]))
        img_cells[iid] = cells
        for k in cells:
            elig[k].add(grp)
    n_groups = len({r.get("group_id") or i for i, r in rows.items()})

    key = list(csv.DictReader(open(path("reports_dir") / "gold" / "gold_key.csv", encoding="utf-8")))
    drawn = defaultdict(int)
    for k in key:
        drawn[(k["why"], k["source"])] += 1

    # --- gold images ---
    imgs = []
    for X in "ABC":
        gold = read_boxes(list(csv.DictReader(open(gold_dir / f"pack_{X}" / f"labels_{X}.csv", encoding="utf-8"))), n2i)
        pre = read_boxes(list(csv.DictReader(open(gold_dir / f"pack_{X}" / f"labels_{X}_prefill.csv", encoding="utf-8"))), n2i)
        for k in key:
            if k["pack"] != X:
                continue
            g = k["gold_id"]
            assert g in gold, f"{g} has no reviewed labels"
            r = rows[k["image_id"]]
            pi = 1 - np.prod([1 - drawn[c] / len(elig[c]) for c in img_cells[k["image_id"]] if drawn[c]])
            p = pred_all.get(k["image_id"], np.zeros((0, 6)))
            imgs.append({"gold_id": g, "image_id": k["image_id"], "source": k["source"], "why": k["why"],
                         "cell": (k["why"], k["source"]), "pi": pi, "w": 1 / pi, "w_key": float(k["weight"]),
                         "gold": gold[g], "orig": pre[g], "exh": r["_exhaustive"],
                         "pred": {c: p[p[:, 5] == c][:, :5] for c in range(nc)}})
    w = np.array([im["w"] for im in imgs])
    print(f"gold images {len(imgs)}; sum(1/pi) = {w.sum():.0f} vs {n_groups} val groups; "
          f"sum(key weight) = {sum(im['w_key'] for im in imgs):.0f}")

    S = {"gold": Scorer(imgs, "gold", nc, True), "orig_raw": Scorer(imgs, "orig", nc, True),
         "orig_masked": Scorer(imgs, "orig", nc, False)}
    gold_cls = S["gold"].classes_with_gt()

    def table(wimg):
        out = {}
        for s, sc in S.items():
            aps = {c: sc.ap(c, wimg) for c in gold_cls}
            out[s] = {c: (v[0], np.nanmean(v) if not np.isnan(v).all() else np.nan) for c, v in aps.items()}
        return out

    point_w, point_u = table(w), table(np.ones(len(imgs)))
    # stratified bootstrap: resample images with replacement within each selection cell
    rng = np.random.default_rng(a.seed)
    cells = defaultdict(list)
    for i, im in enumerate(imgs):
        cells[im["cell"]].append(i)
    boots = []
    for b in range(a.n_boot):
        m = np.zeros(len(imgs))
        for ix in cells.values():
            np.add.at(m, rng.choice(ix, len(ix)), 1)
        boots.append(table(w * m))
        if b % 200 == 0:
            print(f"  bootstrap {b}/{a.n_boot}", flush=True)

    def ci(s, c, j):
        v = np.array([bt[s][c][j] for bt in boots], float)
        v = v[~np.isnan(v)]
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [np.nan, np.nan]

    def mean_ci(s, j, cl):
        v = np.array([np.nanmean([bt[s][c][j] for c in cl]) for bt in boots])
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    ngt_w = {c: float((S["gold"].cls[c][3] * w).sum()) for c in gold_cls}
    ngt_u = {c: int(S["gold"].cls[c][3].sum()) for c in gold_cls}
    res = {"run": a.run, "n_images": len(imgs), "sum_w": float(w.sum()), "val_groups": n_groups,
           "n_boot": a.n_boot, "per_class": {}, "overall": {}}
    for c in gold_cls:
        d = {"n_gt": ngt_u[c], "n_gt_weighted": ngt_w[c]}
        for s in S:
            d[s] = {"ap50": float(point_w[s][c][0]), "ap50_95": float(point_w[s][c][1]),
                    "ap50_ci": ci(s, c, 0), "ap50_95_ci": ci(s, c, 1),
                    "ap50_unweighted": float(point_u[s][c][0]), "ap50_95_unweighted": float(point_u[s][c][1])}
        res["per_class"][names[c]] = d
    for s in S:
        cl = [c for c in gold_cls if not np.isnan(point_w[s][c][0])]
        res["overall"][s] = {"classes": len(cl),
                             "map50": float(np.mean([point_w[s][c][0] for c in cl])),
                             "map50_95": float(np.mean([point_w[s][c][1] for c in cl])),
                             "map50_ci": mean_ci(s, 0, cl), "map50_95_ci": mean_ci(s, 1, cl),
                             "map50_unweighted": float(np.nanmean([point_u[s][c][0] for c in cl])),
                             "map50_95_unweighted": float(np.nanmean([point_u[s][c][1] for c in cl]))}

    # --- original label errors vs gold (class-agnostic matching, IoU >= 0.5) ---
    err = {c: defaultdict(float) for c in range(nc)}
    for im in imgs:
        G, O = im["gold"], im["orig"]
        iou = box_iou(np.array([b for _, b in G]).reshape(-1, 4), np.array([b for _, b in O]).reshape(-1, 4))
        used = set()
        pairs = sorted(((iou[i, j], i, j) for i in range(len(G)) for j in range(len(O)) if iou[i, j] >= 0.5), reverse=True)
        gm = {}
        for v, i, j in pairs:
            if i in gm or j in used:
                continue
            gm[i] = j
            used.add(j)
        for i, (c, _) in enumerate(G):
            e = err[c]
            for sfx, ww in (("", 1.0), ("_w", im["w"])):
                e["gold" + sfx] += ww
                if i not in gm:
                    e[("missing_exh" if c in im["exh"] else "missing_nonexh") + sfx] += ww
                elif O[gm[i]][0] != c:
                    e["wrong_class" + sfx] += ww
                elif iou[i, gm[i]] < BAD_BOX_IOU:
                    e["bad_box" + sfx] += ww
        for j, (c, _) in enumerate(O):
            for sfx, ww in (("", 1.0), ("_w", im["w"])):
                err[c]["orig" + sfx] += ww
                if j not in used:
                    err[c]["spurious" + sfx] += ww
    res["label_errors"] = {names[c]: dict(v) for c, v in err.items() if v.get("gold") or v.get("orig")}

    # --- pre-fill bias: review counts (all packs) ---
    rev = defaultdict(lambda: defaultdict(int))
    for X in "ABC":
        for r in csv.DictReader(open(gold_dir / f"pack_{X}" / f"labels_{X}.csv", encoding="utf-8")):
            if r["class_name"] != "__none__":
                rev[r["class_name"]][r["origin"]] += 1
    for nm, v in res["label_errors"].items():
        rev[nm]["deleted"] = int(v.get("spurious", 0))
    res["review"] = {k: dict(v) for k, v in rev.items()}

    out = path("reports_dir") / "gold"
    (out / f"gold_score_{a.run}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"wrote {out / f'gold_score_{a.run}.json'}")


if __name__ == "__main__":
    main()
