"""Class-masked detection evaluation: raw / masked / clean AP per class (Phase 1 v2, D52).

    python -m evaluation.class_masked_eval --weights best.pt --split val --name B_baselineA
    python -m evaluation.class_masked_eval --weights best.pt --split test_T2 --final

Why masked: many sources label only some AWPS classes. For an image whose source does not
label class c exhaustively (manifest `exhaustive_classes`), a prediction of c is IGNORED
(neither TP nor FP) unless it overlaps a ground-truth box of c at IoU >= 0.5. The keep/ignore
decision is made ONCE per prediction, from geometry only, and applied at every IoU threshold
0.50:0.95; an overlapping prediction is then scored normally (TP, localisation error or
duplicate). Ground truth that exists always counts for recall. Same idea as the Open Images
evaluation of non-exhaustive labels.

Three numbers per class (AP50 and AP50-95, COCO 101-point interpolation):
  raw     every prediction counts (= what Ultralytics val reports; kept for continuity with D49/D50)
  masked  the rule above, pooled over all sources
  clean   only the (image, class) pairs where c is exhaustive, AP computed PER SOURCE, then the
          mean over sources with >= evaluation.clean_min_gt GT boxes of c; D44 reject strata
          (evaluation.biased_gt_strata) are reported but excluded (noisy GT). NaN = no such source.
Subsets (masked, with a cluster-bootstrap 95% CI over manifest group_id): overall, per source,
per T2 group, and on val/test per scene. Small subsets are flagged "do not conclude".

imgsz defaults to the training imgsz stored in the checkpoint (train_args); an explicit --imgsz
that differs is refused unless --force-imgsz. Predictions are cached once per (run, split) in
reports_dir/eval/preds_<run>_<split>.npz, so re-scoring is free.
test / test_T2 require --final (evaluation/guard.py).
Output: reports_dir/eval/<run>_<split>.json and .md
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from awps_od.utils.classes import load_classes, name_to_id
from awps_od.utils.config import path, resolve_path
from evaluation.guard import require_split_access

IOU_THRS = np.linspace(0.5, 0.95, 10)
MASK_IOU = 0.5
MODES = ("raw", "masked")


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (N,4) xyxy, b: (M,4) xyxy -> (N,M)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match_image(pred: np.ndarray, gt: np.ndarray, exhaustive: bool):
    """pred: (P,5) xyxy+conf sorted desc, gt: (G,4). Returns (conf, tp[P,10], keep[P]).
    keep=False marks masked (ignored) predictions: non-exhaustive pair and no GT of the class at
    IoU >= MASK_IOU. One keep mask for all IoU thresholds."""
    P = len(pred)
    tp = np.zeros((P, len(IOU_THRS)), bool)
    if P == 0:
        return np.zeros(0), tp, np.ones(0, bool)
    ious = box_iou(pred[:, :4], gt)
    for t, thr in enumerate(IOU_THRS):
        taken = np.zeros(len(gt), bool)
        for i in range(P):
            if len(gt) == 0:
                break
            cand = np.where(~taken & (ious[i] >= thr))[0]
            if len(cand):
                j = cand[np.argmax(ious[i, cand])]
                taken[j] = True
                tp[i, t] = True
    if exhaustive:
        keep = np.ones(P, bool)
    else:
        keep = (ious.max(1) >= MASK_IOU) if len(gt) else np.zeros(P, bool)
    return pred[:, 4], tp, keep


def average_precision(conf: np.ndarray, tp: np.ndarray, n_gt: int) -> np.ndarray:
    """COCO 101-point AP for each IoU threshold. tp: (N,10)."""
    if n_gt == 0:
        return np.full(len(IOU_THRS), np.nan)
    if len(conf) == 0:
        return np.zeros(len(IOU_THRS))
    order = np.argsort(-conf, kind="stable")
    return ap_sorted(tp[order], n_gt)


def ap_sorted(tp: np.ndarray, n_gt: float) -> np.ndarray:
    """AP for predictions already sorted by descending confidence."""
    if n_gt == 0:
        return np.full(len(IOU_THRS), np.nan)
    if len(tp) == 0:
        return np.zeros(len(IOU_THRS))
    ctp = np.cumsum(tp, 0)
    cfp = np.cumsum(~tp, 0)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-9)
    ap = np.zeros(len(IOU_THRS))
    rs = np.linspace(0, 1, 101)
    for t in range(len(IOU_THRS)):
        p = np.maximum.accumulate(precision[::-1, t])[::-1]
        idx = np.searchsorted(recall[:, t], rs, side="left")
        ap[t] = np.mean([p[i] if i < len(p) else 0.0 for i in idx])
    return ap


def _match_cached(r: dict, c: int, exhaustive: bool):
    """match_image for (record, class), memoised on the record (subsets / modes reuse it)."""
    cache = r.setdefault("_match", {})
    if (c, exhaustive) not in cache:
        gt = r["gt"].get(c, np.zeros((0, 4)))
        pred = r["pred"].get(c, np.zeros((0, 5)))
        pred = pred[np.argsort(-pred[:, 4], kind="stable")]
        cache[(c, exhaustive)] = match_image(pred, gt, exhaustive)
    return cache[(c, exhaustive)]


def _class_ap(records: list[dict], c: int, mode: str) -> dict:
    confs, tps, n_gt = [], [], 0
    for r in records:
        gt = r["gt"].get(c, np.zeros((0, 4)))
        pred = r["pred"].get(c, np.zeros((0, 5)))
        n_gt += len(gt)
        if len(pred) == 0:
            continue
        conf, tp, keep = _match_cached(r, c, mode == "raw" or c in r["exhaustive"])
        confs.append(conf[keep])
        tps.append(tp[keep])
    ap = average_precision(np.concatenate(confs) if confs else np.zeros(0),
                           np.concatenate(tps) if tps else np.zeros((0, 10), bool), n_gt)
    return {"n_gt": n_gt, "ap50": float(ap[0]),
            "ap50_95": float(np.nanmean(ap)) if not np.isnan(ap).all() else float("nan")}


def evaluate(records: list[dict], class_ids: list[int], mode: str = "masked") -> dict:
    """records: [{'pred': {c: (P,5)}, 'gt': {c: (G,4)}, 'exhaustive': set}]; mode raw|masked."""
    assert mode in MODES, mode
    return {c: _class_ap(records, c, mode) for c in class_ids}


def evaluate_clean(records: list[dict], class_ids: list[int], min_gt: int = 50,
                   biased: set[tuple[int, str]] = frozenset()) -> dict:
    """Per class: AP per source over the images where the class is exhaustive (so every
    prediction counts), then the mean over eligible sources (>= min_gt GT, not biased)."""
    by_src: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_src[r["source"]].append(r)
    out = {}
    for c in class_ids:
        per_src = {}
        for s, recs in sorted(by_src.items()):
            ex = [r for r in recs if c in r["exhaustive"]]
            if not ex:
                continue
            v = _class_ap(ex, c, "raw")
            if v["n_gt"] == 0:
                continue
            v["images"] = len(ex)
            v["eligible"] = v["n_gt"] >= min_gt and (c, s) not in biased
            v["why_not"] = ("" if v["eligible"] else
                            "biased GT (D44 stratum)" if (c, s) in biased else f"< {min_gt} GT")
            per_src[s] = v
        el = [v for v in per_src.values() if v["eligible"]]
        out[c] = {"sources": per_src, "n_sources": len(el),
                  "n_gt": int(sum(v["n_gt"] for v in el)),
                  "ap50": float(np.mean([v["ap50"] for v in el])) if el else float("nan"),
                  "ap50_95": float(np.mean([v["ap50_95"] for v in el])) if el else float("nan")}
    return out


def precompute(records: list[dict], class_ids: list[int]) -> dict:
    """Match once (masked); per class keep kept predictions sorted by confidence with their
    record index, and the GT count per record, so bootstrap resamples need no re-matching."""
    pre = {}
    for c in class_ids:
        confs, tps, idx = [], [], []
        n_gt = np.zeros(len(records))
        for k, r in enumerate(records):
            gt = r["gt"].get(c, np.zeros((0, 4)))
            n_gt[k] = len(gt)
            pred = r["pred"].get(c, np.zeros((0, 5)))
            if len(pred) == 0:
                continue
            conf, tp, keep = _match_cached(r, c, c in r["exhaustive"])
            confs.append(conf[keep])
            tps.append(tp[keep])
            idx.append(np.full(int(keep.sum()), k))
        if n_gt.sum() == 0:
            continue
        conf = np.concatenate(confs) if confs else np.zeros(0)
        order = np.argsort(-conf, kind="stable")
        pre[c] = {"tp": (np.concatenate(tps) if tps else np.zeros((0, 10), bool))[order],
                  "rec": (np.concatenate(idx) if idx else np.zeros(0, int))[order], "n_gt": n_gt}
    return pre


def map_from_counts(pre: dict, counts: np.ndarray) -> tuple[float, float]:
    """mAP50 / mAP50-95 when record k is drawn counts[k] times (classes with GT in the draw)."""
    a50, a5095 = [], []
    for v in pre.values():
        n_gt = float(v["n_gt"] @ counts)
        if n_gt == 0:
            continue
        ap = ap_sorted(np.repeat(v["tp"], counts[v["rec"]].astype(int), axis=0), n_gt)
        a50.append(ap[0])
        a5095.append(np.nanmean(ap))
    return (float(np.mean(a50)), float(np.mean(a5095))) if a50 else (float("nan"), float("nan"))


def bootstrap_ci(records: list[dict], class_ids: list[int], n_boot: int, seed: int = 0) -> dict:
    """Cluster bootstrap: resample manifest groups (near-duplicates, video blocks) with
    replacement, because frames of one group are not independent. Percentile 95% CI."""
    if n_boot <= 0 or not records:
        return {}
    pre = precompute(records, class_ids)
    groups: dict[str, list[int]] = defaultdict(list)
    for k, r in enumerate(records):
        groups[r.get("group") or f"_img{k}"].append(k)
    members = list(groups.values())
    rng = np.random.default_rng(seed)
    m50, m5095 = [], []
    for _ in range(n_boot):
        counts = np.zeros(len(records))
        for g in rng.integers(0, len(members), len(members)):
            counts[members[g]] += 1
        a, b = map_from_counts(pre, counts)
        m50.append(a)
        m5095.append(b)
    q = lambda x: [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]  # noqa: E731
    return {"n_boot": n_boot, "groups": len(members), "map50_ci95": q(m50), "map50_95_ci95": q(m5095)}


def scene_of(gt_class_ids: set[int], scfg: dict, n2i: dict[str, int]) -> str:
    """indoor / outdoor / unknown from the image's ground-truth classes (config: scene)."""
    ind = gt_class_ids & {n2i[c] for c in scfg["indoor_classes"]}
    out = gt_class_ids & {n2i[c] for c in scfg["outdoor_classes"]}
    return "indoor" if ind and not out else "outdoor" if out and not ind else "unknown"


def summarize(per_class: dict) -> dict:
    valid = [v for v in per_class.values() if v["n_gt"] > 0 and not np.isnan(v["ap50"])]
    return {"classes_with_gt": len(valid),
            "map50": float(np.mean([v["ap50"] for v in valid])) if valid else float("nan"),
            "map50_95": float(np.mean([v["ap50_95"] for v in valid])) if valid else float("nan")}


def load_split(data_dir: Path, split: str):
    import csv

    rows = list(csv.DictReader(open(data_dir / "manifests" / f"{split}.csv", encoding="utf-8")))
    rows = [r for r in rows if r.get("status", "ok") == "ok"]
    n2i = name_to_id()
    for r in rows:
        r["_exhaustive"] = {n2i[c] for c in r["exhaustive_classes"].split("|") if c}
        r["_img"] = next((data_dir / "images" / split).glob(f"{r['image_id']}.*"))
        r["_lbl"] = data_dir / "labels" / split / f"{r['image_id']}.txt"
    return rows


def train_imgsz(weights: Path) -> int | None:
    """imgsz the checkpoint was trained at (Ultralytics stores train_args in .pt files)."""
    if weights.suffix != ".pt":
        return None
    import torch

    ck = torch.load(str(weights), map_location="cpu", weights_only=False)
    v = (ck.get("train_args") or {}).get("imgsz")
    return int(v) if isinstance(v, (int, float)) else None


def predict_cached(weights: Path, rows: list[dict], cache: Path, imgsz: int, conf: float,
                   iou: float, device: str, batch: int = 16) -> dict[str, np.ndarray]:
    """{image_id: (P,6) [x1,y1,x2,y2,conf,cls]} - from cache when the settings match."""
    meta = {"weights": str(weights), "imgsz": imgsz, "conf": conf, "iou": iou,
            "images": len(rows)}
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if json.loads(str(z["meta"])) == meta:
            print(f"predictions from cache {cache.name}")
            return split_flat(z["ids"].tolist(), z["boxes"])
    from ultralytics import YOLO

    model = YOLO(str(weights), task="detect")
    ids = [r["image_id"] for r in rows]
    flat = []
    for s in range(0, len(rows), batch):
        chunk = rows[s:s + batch]
        res = model.predict([str(r["_img"]) for r in chunk], imgsz=imgsz, conf=conf, iou=iou,
                            device=device, batch=batch, verbose=False, max_det=300)
        for k, r in enumerate(res):
            b = r.boxes
            if b is None or len(b) == 0:
                continue
            arr = np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None],
                                  b.cls.cpu().numpy()[:, None]], 1)
            flat.append(np.concatenate([np.full((len(arr), 1), s + k), arr], 1))
        if s // batch % 50 == 0:
            print(f"  predicted {min(s + batch, len(rows))}/{len(rows)}", flush=True)
    flat = np.concatenate(flat).astype(np.float32) if flat else np.zeros((0, 7), np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, ids=np.array(ids), boxes=flat, meta=np.array(json.dumps(meta)))
    return split_flat(ids, flat)


def split_flat(ids: list[str], flat: np.ndarray) -> dict[str, np.ndarray]:
    """(N,7) [img_idx, x1,y1,x2,y2,conf,cls] -> {image_id: (P,6)} in one pass."""
    flat = flat[np.argsort(flat[:, 0], kind="stable")]
    bounds = np.searchsorted(flat[:, 0], np.arange(len(ids) + 1))
    return {i: flat[bounds[k]:bounds[k + 1], 1:] for k, i in enumerate(ids)}


def build_records(rows: list[dict], preds: dict[str, np.ndarray], scfg: dict) -> list[dict]:
    from PIL import Image

    n2i = name_to_id()
    records = []
    for r in rows:
        with Image.open(r["_img"]) as im:
            W, H = im.size
        gt = defaultdict(list)
        if r["_lbl"].exists():
            for line in r["_lbl"].read_text().splitlines():
                if line.split():
                    c, cx, cy, w, h = (float(x) for x in line.split()[:5])
                    gt[int(c)].append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
        pred = defaultdict(list)
        for x1, y1, x2, y2, p, c in preds.get(r["image_id"], np.zeros((0, 6))).tolist():
            pred[int(c)].append([x1, y1, x2, y2, p])
        tags = set(r["tags"].split("|")) if r.get("tags") else set()
        records.append({"image_id": r["image_id"],
                        "gt": {c: np.array(v) for c, v in gt.items()},
                        "pred": {c: np.array(v) for c, v in pred.items()},
                        "exhaustive": r["_exhaustive"], "source": r["source"],
                        "group": r.get("group_id", ""),
                        "scene": scene_of(set(gt), scfg, n2i),
                        "t2_group": next((t[3:] for t in tags if t.startswith("t2:")), None)})
    return records


def score(records: list[dict], split: str, ecfg: dict, n_boot: int) -> dict:
    cls = load_classes()
    ids = [c.id for c in cls]
    n2i = name_to_id()
    biased = set()
    for s in ecfg.get("biased_gt_strata", []):
        c, src = s.split("/", 1)
        biased.add((n2i[c], src))
    raw, masked = evaluate(records, ids, "raw"), evaluate(records, ids, "masked")
    clean = evaluate_clean(records, ids, int(ecfg.get("clean_min_gt", 50)), biased)
    per_class = {}
    for c in ids:
        if raw[c]["n_gt"] == 0:
            continue
        per_class[cls[c].name] = {
            "n_gt": raw[c]["n_gt"],
            "raw": {k: raw[c][k] for k in ("ap50", "ap50_95")},
            "masked": {k: masked[c][k] for k in ("ap50", "ap50_95")},
            "clean": {k: clean[c][k] for k in ("ap50", "ap50_95", "n_sources", "n_gt")},
            "clean_sources": clean[c]["sources"]}
    summ = {"raw": summarize(raw), "masked": summarize(masked),
            "clean": summarize({c: v for c, v in clean.items() if v["n_sources"]})}
    subsets = {"overall": records}
    for s in sorted({r["source"] for r in records}):
        subsets[f"source:{s}"] = [r for r in records if r["source"] == s]
    for g in sorted({r["t2_group"] for r in records if r["t2_group"]}):
        subsets[f"t2_group:{g}"] = [r for r in records if r["t2_group"] == g]
    if split != "test_T2":     # T1: indoor slice reported separately (no indoor T2 source)
        for sc in ("indoor", "outdoor", "unknown"):
            subsets[f"scene:{sc}"] = [r for r in records if r["scene"] == sc]
    sub_out = {}
    for name, recs in subsets.items():
        s = summarize(masked if name == "overall" else evaluate(recs, ids, "masked"))
        ci = bootstrap_ci(recs, ids, n_boot)
        width = (ci["map50_ci95"][1] - ci["map50_ci95"][0]) if ci else float("nan")
        conclude = (len(recs) >= ecfg.get("min_images_to_conclude", 200)
                    and not width > ecfg.get("max_ci_width_to_conclude", 0.15))
        sub_out[name] = {"summary": s, "images": len(recs), "bootstrap": ci,
                         "conclusive": bool(conclude)}
    return {"summary": summ, "per_class": per_class, "subsets": sub_out}


def write_report(result: dict, run: str, split: str, out: Path) -> str:
    f = lambda x: "-" if x != x else f"{100 * x:.1f}"  # noqa: E731
    S = result["summary"]
    L = [f"# Class-masked evaluation: {run} on {split}", "",
         f"Images {result['images']}, imgsz {result['imgsz']}, conf {result['conf']}, NMS IoU {result['iou']}. "
         "AP in %, COCO 101-point. raw = every prediction counts (Ultralytics-like); masked = "
         "predictions of a non-exhaustive class ignored unless they overlap a GT of that class at "
         "IoU >= 0.5 (same rule at every IoU threshold); clean = per-source AP on exhaustive pairs only, "
         "mean over sources with enough GT and no D44 biased stratum.", "",
         "| score | classes | mAP50 | mAP50-95 |", "|---|---:|---:|---:|"]
    for k in ("raw", "masked", "clean"):
        L.append(f"| {k} | {S[k]['classes_with_gt']} | {f(S[k]['map50'])} | {f(S[k]['map50_95'])} |")
    L += ["", "## Per class (AP50-95)", "",
          "| class | GT | raw | masked | masked-raw | clean | clean srcs (GT) | excluded sources |",
          "|---|---:|---:|---:|---:|---:|---|---|"]
    for name, v in result["per_class"].items():
        d = v["masked"]["ap50_95"] - v["raw"]["ap50_95"]
        excl = ", ".join(f"{s} ({w['why_not']})" for s, w in v["clean_sources"].items() if not w["eligible"])
        L.append(f"| {name} | {v['n_gt']} | {f(v['raw']['ap50_95'])} | {f(v['masked']['ap50_95'])} | "
                 f"{100 * d:+.1f} | {f(v['clean']['ap50_95'])} | {v['clean']['n_sources']} "
                 f"({v['clean']['n_gt']}) | {excl} |")
    L += ["", "## Subsets (masked, cluster-bootstrap 95% CI)", "",
          "| subset | images | groups | classes | mAP50 [95% CI] | mAP50-95 [95% CI] | note |",
          "|---|---:|---:|---:|---|---|---|"]
    fmt = lambda x, ci: f"{x:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else f"{x:.3f}"  # noqa: E731
    for name, v in result["subsets"].items():
        s, b = v["summary"], v["bootstrap"]
        L.append(f"| {name} | {v['images']} | {b.get('groups', '-')} | {s['classes_with_gt']} | "
                 f"{fmt(s['map50'], b.get('map50_ci95'))} | {fmt(s['map50_95'], b.get('map50_95_ci95'))} | "
                 f"{'' if v['conclusive'] else 'do not conclude'} |")
    text = "\n".join(L) + "\n"
    (out / f"{run}_{split}.md").write_text(text, encoding="utf-8")
    return text


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test", "test_T2"])
    ap.add_argument("--final", action="store_true", help="required for test / test_T2")
    ap.add_argument("--data-dir", default=None, help="default: processed_dir")
    ap.add_argument("--imgsz", type=int, default=None, help="default: training imgsz of the ckpt")
    ap.add_argument("--force-imgsz", action="store_true", help="allow --imgsz != training imgsz")
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--name", default=None)
    ap.add_argument("--cache-dir", default=None, help="prediction cache dir (default reports_dir/eval)")
    ap.add_argument("--bootstrap", type=int, default=None,
                    help="cluster-bootstrap resamples for 95%% CIs (default: config evaluation)")
    a = ap.parse_args(argv)
    require_split_access(a.split, final=a.final)

    from pipeline.common import pipeline_config

    cfg = pipeline_config()
    ecfg = cfg.get("evaluation", {})
    n_boot = ecfg.get("bootstrap", 1000) if a.bootstrap is None else a.bootstrap
    weights = resolve_path(a.weights)
    trained = train_imgsz(weights)
    if a.imgsz is None:
        if trained is None:
            raise SystemExit("no training imgsz in the weights: pass --imgsz")
        imgsz = trained
    else:
        if trained is not None and a.imgsz != trained and not a.force_imgsz:
            raise SystemExit(f"--imgsz {a.imgsz} != training imgsz {trained} (use --force-imgsz)")
        imgsz = a.imgsz
    data_dir = resolve_path(a.data_dir) if a.data_dir else path("processed_dir")
    rows = load_split(data_dir, a.split)
    run = a.name or weights.stem
    out = path("reports_dir") / "eval"
    out.mkdir(parents=True, exist_ok=True)
    cdir = resolve_path(a.cache_dir) if a.cache_dir else out
    cdir.mkdir(parents=True, exist_ok=True)
    preds = predict_cached(weights, rows, cdir / f"preds_{run}_{a.split}.npz", imgsz, a.conf,
                           a.iou, a.device, a.batch)
    records = build_records(rows, preds, cfg["scene"])
    result = {"weights": a.weights, "run": run, "split": a.split, "images": len(records),
              "imgsz": imgsz, "conf": a.conf, "iou": a.iou,
              "masking": f"non-exhaustive pair: prediction ignored unless IoU >= {MASK_IOU} with a GT "
                         "of its class; one decision for all IoU thresholds",
              **score(records, a.split, ecfg, n_boot)}
    (out / f"{run}_{a.split}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(write_report(result, run, a.split, out))


if __name__ == "__main__":
    main()
