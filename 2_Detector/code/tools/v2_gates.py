"""D65 quality gates for a detector v2 run (val only; locked tests are never read).

    python -m tools.v2_gates --weights C:/AWPS_cache/v2/v2_check/best.pt --name v2_check --device 0

Gates (docs/DECISIONS.md D65, pre-registered; applied as written):
  O1  old 34 classes vs Baseline A on raw v1 val (5,677): mean per-class AP50-95 delta >= -0.005 or its 95% CI
      includes 0 (D67); no class
      delta < -0.03 unless its paired cluster-bootstrap 95% CI includes 0. Masked reported alongside.
  O2  gold 300 (tools.gold_score, weights from Baseline A's eligibility): gold mAP50-95 delta >= -0.01;
      truck, car, pole, traffic_sign each delta >= -0.02.
  N   each new class (36-46) on val images where it is exhaustive (real labels only): AP50 >= 0.50;
      max recall at precision >= 0.85 >= 0.40 (that conf = operating conf); <= 1% of exhaustive val images
      without the class get a box >= the operating conf. lamp / potted_plant: AP50 per source (< 0.30 flagged).
  B   banknote on val_banknote_real: same three checks; false alarms on banknote-exhaustive
      non-currency val images (none exist -> all non-currency val images, stricter; D66).
  T   text on HierText val (legible-only): one conf with block recall >= 0.70 and precision >= 0.70 at IoU 0.5.
Also the v2_final go / no-go (D65.4 / D66): O1 raw mean delta >= -0.02.

Laptop data: v1 val = C:/AWPS_cache/val_pack (Baseline A preds cached in phase1/preds); v2 val =
C:/AWPS_cache/v2_eval (built here: hard links of the overlay val + the v1 val images it reuses).
Output: reports/eval/v2_gates_<name>.{md,json}.
"""

from __future__ import annotations

import os

os.environ.setdefault("AWPS_CLASSES", "config/classes_v2.yaml")   # before awps_od imports

import argparse
import csv
import json
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from awps_od.utils.classes import names as class_names
from awps_od.utils.config import path
from evaluation.class_masked_eval import (IOU_THRS, box_iou, ap_sorted, average_precision, build_records,
                                          load_split, match_image, predict_cached, split_flat)

CACHE = Path("C:/AWPS_cache")
OVERLAY = CACHE / "phase2b" / "v2_overlay"
V1VAL = CACHE / "val_pack"
V2EVAL = CACHE / "v2_eval"
BASE_PREDS = CACHE / "phase1" / "preds" / "preds_B_baselineA_val.npz"
GOLD = CACHE / "phase1" / "gold"
OLD = list(range(34))
NEW = list(range(36, 47))
BANKNOTE, TEXT = 34, 35
GOLD_CLASSES = ("truck", "car", "pole", "traffic_sign")


def build_v2_eval() -> None:
    """C:/AWPS_cache/v2_eval/{images,labels}/<split> + manifests/<split>.csv for val and val_banknote_real
    (hard links; val images missing from the overlay come from the v1 val pack)."""
    for split in ("val", "val_banknote_real"):
        rows = list(csv.DictReader(open(OVERLAY / "manifests_v2" / f"{split}.csv", encoding="utf-8")))
        (V2EVAL / "manifests").mkdir(parents=True, exist_ok=True)
        shutil.copy2(OVERLAY / "manifests_v2" / f"{split}.csv", V2EVAL / "manifests" / f"{split}.csv")
        for sub in ("images", "labels"):
            (V2EVAL / sub / split).mkdir(parents=True, exist_ok=True)
        n_v1 = 0
        for r in rows:
            name = Path(r["image"]).name
            dst = V2EVAL / "images" / split / name
            if not dst.exists():
                src = OVERLAY / r["image"]
                if not src.exists():
                    src = V1VAL / "images" / split / name
                    n_v1 += 1
                os.link(src, dst)
            lb = V2EVAL / "labels" / split / f"{r['image_id']}.txt"
            if not lb.exists():
                os.link(OVERLAY / "labels" / split / f"{r['image_id']}.txt", lb)
        print(f"v2_eval/{split}: {len(rows)} images ({n_v1} new links from the v1 val pack)")


def load_preds(npz: Path) -> dict[str, np.ndarray]:
    z = np.load(npz, allow_pickle=False)
    return split_flat(z["ids"].tolist(), z["boxes"])


def keep_classes(preds: dict, ids: list[int]) -> dict:
    s = set(ids)
    return {k: v[np.isin(v[:, 5], list(s))] for k, v in preds.items()}


# ---------------------------------------------------------------- gate O1 (paired, per class)
def per_record_matches(records: list[dict], c: int, raw: bool):
    """Sorted kept predictions of class c: tp (N,10), record index (N,), GT count per record."""
    confs, tps, idx = [], [], []
    n_gt = np.zeros(len(records))
    for k, r in enumerate(records):
        gt = r["gt"].get(c, np.zeros((0, 4)))
        n_gt[k] = len(gt)
        pred = r["pred"].get(c, np.zeros((0, 5)))
        if len(pred) == 0:
            continue
        pred = pred[np.argsort(-pred[:, 4], kind="stable")]
        conf, tp, keep = match_image(pred, gt, raw or c in r["exhaustive"])
        confs.append(conf[keep]); tps.append(tp[keep]); idx.append(np.full(int(keep.sum()), k))
    conf = np.concatenate(confs) if confs else np.zeros(0)
    o = np.argsort(-conf, kind="stable")
    return ((np.concatenate(tps) if tps else np.zeros((0, 10), bool))[o],
            (np.concatenate(idx) if idx else np.zeros(0, int))[o], n_gt)


def ap5095(tp, rec, n_gt, counts=None):
    if counts is None:
        n = n_gt.sum()
        a = ap_sorted(tp, n)
    else:
        n = float(n_gt @ counts)
        a = ap_sorted(np.repeat(tp, counts[rec].astype(int), axis=0), n) if n else np.full(10, np.nan)
    return float(np.nanmean(a)) if n else float("nan")


def gate_o1(rec_new, rec_base, n_boot, seed=0) -> dict:
    groups = defaultdict(list)
    for k, r in enumerate(rec_new):
        groups[r["group"] or f"_img{k}"].append(k)
    members = list(groups.values())
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        counts = np.zeros(len(rec_new))
        for g in rng.integers(0, len(members), len(members)):
            counts[members[g]] += 1
        draws.append(counts)
    names = class_names()
    out = {}
    for mode in ("raw", "masked"):
        per = {}
        boot_d = np.full((n_boot, len(OLD)), np.nan)
        for j, c in enumerate(OLD):
            mn = per_record_matches(rec_new, c, mode == "raw")
            mb = per_record_matches(rec_base, c, mode == "raw")
            if mn[2].sum() == 0:
                continue
            a_new, a_base = ap5095(*mn), ap5095(*mb)
            for b, counts in enumerate(draws):
                boot_d[b, j] = ap5095(*mn, counts) - ap5095(*mb, counts)
            v = boot_d[:, j][~np.isnan(boot_d[:, j])]
            ci = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            d = a_new - a_base
            per[names[c]] = {"n_gt": int(mn[2].sum()), "base": a_base, "new": a_new, "delta": d,
                             "ci95": ci, "fail": bool(d < -0.03 and ci[1] < 0)}
        md = float(np.mean([v["delta"] for v in per.values()]))
        mb = np.nanmean(boot_d, 1)
        mci = [float(np.percentile(mb, 2.5)), float(np.percentile(mb, 97.5))]
        mean_ok = bool(md >= -0.005 or mci[0] <= 0 <= mci[1])  # D67: or 95% CI includes 0
        out[mode] = {"per_class": per, "mean_delta": md, "mean_delta_ci95": mci, "mean_pass": mean_ok,
                     "classes_failing": [k for k, v in per.items() if v["fail"]],
                     "pass": bool(mean_ok and not any(v["fail"] for v in per.values()))}
    return out


# ---------------------------------------------------------------- operating-point gates (N, B, T)
def pr_points(records: list[dict], c: int):
    """All predictions of class c on records (exhaustive -> every prediction counts), IoU 0.5."""
    confs, tp50, n_gt = [], [], 0
    for r in records:
        gt = r["gt"].get(c, np.zeros((0, 4)))
        n_gt += len(gt)
        pred = r["pred"].get(c, np.zeros((0, 5)))
        if len(pred):
            pred = pred[np.argsort(-pred[:, 4], kind="stable")]
            conf, tp, _ = match_image(pred, gt, True)
            confs.append(conf); tp50.append(tp)
    conf = np.concatenate(confs) if confs else np.zeros(0)
    tp = np.concatenate(tp50) if tp50 else np.zeros((0, 10), bool)
    o = np.argsort(-conf, kind="stable")
    conf, tp = conf[o], tp[o]
    ap = average_precision(conf, tp, n_gt) if n_gt else np.full(10, np.nan)
    ctp = np.cumsum(tp[:, 0])
    prec = ctp / np.arange(1, len(conf) + 1) if len(conf) else np.zeros(0)
    rec = ctp / max(n_gt, 1)
    return conf, prec, rec, n_gt, ap


def op_point(conf, prec, rec, p_min=0.85):
    ok = np.where(prec >= p_min)[0]
    if len(ok) == 0:
        return None, 0.0, float("nan")
    i = ok[np.argmax(rec[ok])]
    i = np.where(conf == conf[i])[0].max()          # all predictions tied at that conf are kept
    return float(conf[i]), float(rec[i]), float(prec[i])


def false_alarm_rate(records: list[dict], c: int, conf_op) -> tuple[float, int]:
    neg = [r for r in records if len(r["gt"].get(c, [])) == 0]
    if conf_op is None or not neg:
        return float("nan"), len(neg)
    hit = sum(bool(len(r["pred"].get(c, [])) and (r["pred"][c][:, 4] >= conf_op).any()) for r in neg)
    return hit / len(neg), len(neg)


def gate_class(pos_records, neg_records, c):
    conf, prec, rec, n_gt, ap = pr_points(pos_records, c)
    conf_op, r_op, p_op = op_point(conf, prec, rec)
    fa, n_neg = false_alarm_rate(neg_records, c, conf_op)
    d = {"images": len(pos_records), "n_gt": int(n_gt), "ap50": float(ap[0]),
         "ap50_95": float(np.nanmean(ap)) if n_gt else float("nan"),
         "op_conf": conf_op, "recall_at_p85": r_op, "precision_at_op": p_op,
         "fa_rate": fa, "fa_images": n_neg}
    d["g_ap50"] = d["ap50"] >= 0.50
    d["g_recall"] = r_op >= 0.40
    d["g_fa"] = bool(fa == fa and fa <= 0.01)
    d["pass"] = bool(d["g_ap50"] and d["g_recall"] and d["g_fa"])
    return d


def gate_text(records) -> dict:
    conf, prec, rec, n_gt, ap = pr_points(records, TEXT)
    both = np.where((prec >= 0.70) & (rec >= 0.70))[0]
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    i = both[np.argmax(f1[both])] if len(both) else (int(np.argmax(f1)) if len(f1) else None)
    d = {"images": len(records), "n_gt": int(n_gt), "ap50": float(ap[0]) if n_gt else float("nan"),
         "op_conf": float(conf[i]) if i is not None else None,
         "recall": float(rec[i]) if i is not None else 0.0,
         "precision": float(prec[i]) if i is not None else 0.0, "pass": bool(len(both))}
    return d


def text_readable(records, op_conf, min_side=16.0) -> dict:
    """REPORT-ONLY (D68, added after v2_check): text recall / precision on readable-size text (GT min side
    >= 16 px). GT smaller than that is an ignore region: a prediction matched to it (IoU >= 0.5) is not
    counted; unmatched predictions with min side < 16 px are not counted either. Greedy match by conf,
    IoU 0.5. Does not change gate T."""
    confs, tps, n_gt = [], [], 0
    for r in records:
        gt = r["gt"].get(TEXT, np.zeros((0, 4)))
        pred = r["pred"].get(TEXT, np.zeros((0, 5)))
        big = (np.minimum(gt[:, 2] - gt[:, 0], gt[:, 3] - gt[:, 1]) >= min_side) if len(gt) else np.zeros(0, bool)
        n_gt += int(big.sum())
        if not len(pred):
            continue
        pred = pred[np.argsort(-pred[:, 4], kind="stable")]
        iou = box_iou(pred[:, :4], gt) if len(gt) else np.zeros((len(pred), 0))
        used = np.zeros(len(gt), bool)
        for k, p in enumerate(pred):
            j = -1
            if iou.shape[1]:
                cand = np.where(~used & (iou[k] >= 0.5))[0]
                if len(cand):
                    j = int(cand[np.argmax(iou[k, cand])])
                    used[j] = True
            if j >= 0 and not big[j]:
                continue                                    # matched small text: ignored
            if j < 0 and min(p[2] - p[0], p[3] - p[1]) < min_side:
                continue                                    # small unmatched prediction: ignored
            confs.append(p[4])
            tps.append(j >= 0)
    conf, tp = np.array(confs, float), np.array(tps, bool)
    o = np.argsort(-conf, kind="stable")
    conf, tp = conf[o], tp[o]
    ctp = np.cumsum(tp)
    prec = ctp / np.arange(1, len(conf) + 1) if len(conf) else np.zeros(0)
    rec = ctp / max(n_gt, 1)

    def at(c):
        if c is None or not len(conf):
            return None
        i = int(np.searchsorted(-conf, -c, side="right")) - 1
        return {"conf": float(c), "recall": float(rec[i]) if i >= 0 else 0.0,
                "precision": float(prec[i]) if i >= 0 else 0.0}
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    best = float(conf[int(np.argmax(f1))]) if len(conf) else None
    return {"report_only": True, "added": "D68, after v2_check", "min_side_px": min_side, "n_gt": n_gt,
            "at_T_op_conf": at(op_conf), "best_f1": at(best)}


# ---------------------------------------------------------------- O2 gold
def gate_o2(new_preds_npz: Path, name: str, n_boot: int) -> dict:
    env = dict(os.environ, AWPS_CLASSES="config/classes.yaml")
    subprocess.run([sys.executable, "-m", "tools.gold_score", "--data-dir", str(V1VAL), "--gold", str(GOLD),
                    "--preds", str(new_preds_npz), "--run", name, "--n-boot", str(n_boot),
                    "--elig-preds", str(BASE_PREDS)], check=True, env=env)
    g = path("reports_dir") / "gold"
    new = json.load(open(g / f"gold_score_{name}.json", encoding="utf-8"))
    base = json.load(open(g / "gold_score_B_baselineA.json", encoding="utf-8"))
    d = {"map50_95_base": base["overall"]["gold"]["map50_95"], "map50_95_new": new["overall"]["gold"]["map50_95"]}
    d["delta"] = d["map50_95_new"] - d["map50_95_base"]
    d["classes"] = {}
    for c in GOLD_CLASSES:
        b, n = base["per_class"][c]["gold"]["ap50_95"], new["per_class"][c]["gold"]["ap50_95"]
        d["classes"][c] = {"base": b, "new": n, "delta": n - b, "pass": n - b >= -0.02}
    d["pass"] = bool(d["delta"] >= -0.01 and all(v["pass"] for v in d["classes"].values()))
    return d


def report(res: dict, name: str) -> str:
    f = lambda x: "-" if x is None or x != x else f"{x:.3f}"  # noqa: E731
    yn = lambda b: "PASS" if b else "**FAIL**"  # noqa: E731
    L = [f"# D65 gates: {name} (val only)", "", f"Weights `{res['weights']}`. Locked tests not used.", ""]
    o = res["O1"]
    L += ["## Go / no-go for v2_final (D65.4 / D66)", "",
          f"O1 raw mean AP50-95 delta vs Baseline A = **{o['raw']['mean_delta']:+.4f}** "
          f"(threshold >= -0.02) -> **{'GO' if res['go_v2_final'] else 'NO-GO'}**", ""]
    L += ["## Gate summary", "", "| gate | result | note |", "|---|---|---|"]
    L.append(f"| O1 old classes, raw v1 val | {yn(o['raw']['pass'])} | mean {o['raw']['mean_delta']:+.4f} "
             f"[{o['raw']['mean_delta_ci95'][0]:+.4f}, {o['raw']['mean_delta_ci95'][1]:+.4f}]; failing: "
             f"{', '.join(o['raw']['classes_failing']) or 'none'} |")
    L.append(f"| O1 masked (reported alongside) | {yn(o['masked']['pass'])} | mean {o['masked']['mean_delta']:+.4f}; "
             f"failing: {', '.join(o['masked']['classes_failing']) or 'none'} |")
    if res.get("O2"):
        g = res["O2"]
        L.append(f"| O2 gold 300 | {yn(g['pass'])} | mAP50-95 {g['map50_95_base']:.3f} -> {g['map50_95_new']:.3f} "
                 f"({g['delta']:+.4f}); " + ", ".join(f"{c} {v['delta']:+.3f}" for c, v in g['classes'].items()) + " |")
    L.append(f"| B banknote (val_banknote_real) | {yn(res['B']['pass'])} | |")
    L.append(f"| T text (HierText val) | {yn(res['T']['pass'])} | |")
    if res.get("T_readable"):
        q = res["T_readable"]
        fmt = lambda d: "-" if not d else f"conf {d['conf']:.2f}: R {d['recall']:.3f} / P {d['precision']:.3f}"  # noqa: E731
        L.append(f"| T readable text >= 16 px (REPORT ONLY, added after v2_check, D68; not a gate) | - | "
                 f"at T op conf {fmt(q['at_T_op_conf'])}; best F1 {fmt(q['best_f1'])}; {q['n_gt']} GT |")
    L.append(f"| N new classes | {sum(v['pass'] for v in res['N'].values())} / 11 pass | |")
    L.append(f"| **old classes shippable as v2 (O1 + O2)** | {yn(res['old_ok'])} | fail -> v2_preview stays deployed |")
    L += ["", "## Per-class ship table (N, B, T)", "",
          "| id | class | images | GT | AP50 | op conf | recall @P>=0.85 | FA rate (neg imgs) | ship |",
          "|---:|---|---:|---:|---:|---:|---:|---|---|"]
    for cname, v in list(res["N"].items()) + [("banknote", res["B"])]:
        L.append(f"| {v['id']} | {cname} | {v['images']} | {v['n_gt']} | {f(v['ap50'])} | {f(v['op_conf'])} | "
                 f"{f(v['recall_at_p85'])} | {f(v['fa_rate'])} ({v['fa_images']}) | {'yes' if v['pass'] else '**no**'} |")
    t = res["T"]
    L.append(f"| 35 | text | {t['images']} | {t['n_gt']} | {f(t['ap50'])} | {f(t['op_conf'])} | "
             f"R {f(t['recall'])} / P {f(t['precision'])} (need both >= 0.70) | - | {'yes' if t['pass'] else '**no**'} |")
    L += ["", "lamp / potted_plant AP50 per source (< 0.30 flagged for Omar):", ""]
    for cname, srcs in res["per_source"].items():
        L.append(f"- {cname}: " + ", ".join(f"{s} {f(v['ap50'])} ({v['n_gt']} GT){' **FLAG**' if v['ap50'] < 0.30 else ''}"
                                             for s, v in srcs.items()))
    L += ["", "## O1 per class (AP50-95, raw v1 val; paired cluster-bootstrap 95% CI)", "",
          "| class | GT | Baseline A | new | delta [95% CI] | masked delta | fail |", "|---|---:|---:|---:|---|---:|---|"]
    for cname, v in o["raw"]["per_class"].items():
        m = o["masked"]["per_class"].get(cname, {})
        L.append(f"| {cname} | {v['n_gt']} | {v['base']:.3f} | {v['new']:.3f} | {v['delta']:+.3f} "
                 f"[{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | {m.get('delta', float('nan')):+.3f} | {'**yes**' if v['fail'] else ''} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--device", default="0")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--no-gold", action="store_true")
    a = ap.parse_args(argv)
    from pipeline.common import pipeline_config

    scfg = pipeline_config()["scene"]
    weights = Path(a.weights)
    cdir = CACHE / "v2_gates" / a.name
    cdir.mkdir(parents=True, exist_ok=True)
    names = class_names()
    assert len(names) == 47, names

    # O1 - v1 val, old classes
    rows1 = load_split(V1VAL, "val")
    p_new1 = predict_cached(weights, rows1, cdir / "preds_v1val.npz", 640, 0.001, 0.7, a.device, a.batch)
    p_base1 = load_preds(BASE_PREDS)
    assert set(p_base1) <= {r["image_id"] for r in rows1}
    rec_new = build_records(rows1, keep_classes(p_new1, OLD), scfg)
    rec_base = build_records(rows1, keep_classes(p_base1, OLD), scfg)
    res = {"weights": str(weights), "name": a.name, "O1": gate_o1(rec_new, rec_base, a.n_boot)}
    print("O1 raw mean delta", res["O1"]["raw"]["mean_delta"], flush=True)
    res["go_v2_final"] = bool(res["O1"]["raw"]["mean_delta"] >= -0.02)

    # O2 - gold 300 (v1 class ids only; gold_score ignores ids >= 34)
    if not a.no_gold:
        z = np.load(cdir / "preds_v1val.npz")
        old = z["boxes"][z["boxes"][:, 6] < 34] if len(z["boxes"]) else z["boxes"]
        gp = cdir / "preds_v1val_old.npz"
        np.savez_compressed(gp, ids=z["ids"], boxes=old, meta=z["meta"])
        res["O2"] = gate_o2(gp, a.name, 1000)

    # N, B, T - v2 val
    build_v2_eval()
    rows2 = load_split(V2EVAL, "val")
    assert all(int(r.get("n_pseudo") or 0) == 0 for r in rows2), "val has pseudo boxes - gates need real labels"
    p2 = predict_cached(weights, rows2, cdir / "preds_v2val.npz", 640, 0.001, 0.7, a.device, a.batch)
    rec2 = build_records(rows2, p2, scfg)
    res["N"], res["per_source"] = {}, {}
    for c in NEW:
        ex = [r for r in rec2 if c in r["exhaustive"]]
        res["N"][names[c]] = {"id": c, **gate_class(ex, ex, c)}
        if names[c] in ("lamp", "potted_plant"):
            srcs = defaultdict(list)
            for r in ex:
                srcs[r["source"]].append(r)
            res["per_source"][names[c]] = {}
            for s, rs in sorted(srcs.items()):
                _, _, _, n, apv = pr_points(rs, c)
                if n:
                    res["per_source"][names[c]][s] = {"ap50": float(apv[0]), "n_gt": int(n)}
    rows_b = load_split(V2EVAL, "val_banknote_real")
    pb = predict_cached(weights, rows_b, cdir / "preds_val_banknote_real.npz", 640, 0.001, 0.7, a.device, a.batch)
    rec_b = build_records(rows_b, pb, scfg)
    # D65.7 says "banknote-exhaustive non-currency val images", but no non-currency val image is marked
    # banknote-exhaustive (only rf_egp_currency is). D66 note: use ALL non-currency val images (stricter:
    # a real unlabelled banknote there also counts as a false alarm).
    neg_b = [r for r in rec2 if r["source"] != "rf_egp_currency"]
    res["B"] = {"id": BANKNOTE, **gate_class(rec_b, neg_b, BANKNOTE)}
    res["T"] = gate_text([r for r in rec2 if r["source"] == "hiertext"])
    res["T_readable"] = text_readable([r for r in rec2 if r["source"] == "hiertext"], res["T"]["op_conf"])
    res["old_ok"] = bool(res["O1"]["raw"]["pass"] and res.get("O2", {"pass": True})["pass"])
    res["ship"] = {names[c]: (res["old_ok"] and True) for c in OLD}
    res["ship"].update({k: bool(res["old_ok"] and v["pass"]) for k, v in res["N"].items()})
    res["ship"]["banknote"] = bool(res["old_ok"] and res["B"]["pass"])
    res["ship"]["text"] = bool(res["old_ok"] and res["T"]["pass"])
    out = path("reports_dir") / "eval"
    (out / f"v2_gates_{a.name}.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    txt = report(res, a.name)
    (out / f"v2_gates_{a.name}.md").write_text(txt, encoding="utf-8")
    print(txt)
    # Report-only refresh (D69 class table); never changes the gate result above.
    try:
        from tools import class_table
        class_table.main(["--name", a.name, "--no-raw"])
    except Exception as e:  # noqa: BLE001
        print("class_table refresh failed (gates unaffected):", repr(e), flush=True)


if __name__ == "__main__":
    main()
