"""Per-class confidence thresholds for v3 (val only, cached predictions, no inference, 0 CU).

    C:/Users/Omar Marei/venvs/awps/Scripts/python.exe -m tools.v3_thresholds --name v3

Reuses tools.v2_gates (pr_points, build_records, load_preds, matching IoU 0.5, FA definition) and the cached
preds in C:/AWPS_cache/v2_gates/<name>/. Writes reports/eval/thresholds_<name>.{json,md}; refuses to overwrite.
Pools: classes 0-33, 36-46 = v2 val images where the class is exhaustive (pos = neg = those images, as in
class_table); banknote = val_banknote_real (neg = all non-rf_egp_currency v2 val images, as gate B);
text = HierText val images (FA over HierText images without text; informational).
Sweep: conf 0.01..0.99 step 0.005. P/R at conf t use all predictions with conf >= t (ties kept).
FA(t) = fraction of negative images with a class prediction >= t (v2_gates.false_alarm_rate).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from awps_od.utils.classes import names as class_names
from awps_od.utils.config import path
from evaluation.class_masked_eval import build_records, load_split
from tools.v2_gates import BANKNOTE, CACHE, NEW, OLD, TEXT, V2EVAL, load_preds, pr_points

GRID = np.round(np.arange(0.01, 0.9951, 0.005), 3)
NOSHIP = {"hole", "book", "bag", "table", "text"}


def curve(pos, neg, c):
    """-> dict of arrays over GRID: p, r, f1, f2, fa (nan where undefined)."""
    conf, prec, rec, n_gt, _ = pr_points(pos, c)
    if n_gt == 0 or not len(conf):
        return None
    idx = np.searchsorted(-conf, -GRID, side="right") - 1          # last prediction with conf >= t
    p = np.where(idx >= 0, prec[np.maximum(idx, 0)], np.nan)
    r = np.where(idx >= 0, rec[np.maximum(idx, 0)], 0.0)
    f = lambda b: (1 + b * b) * p * r / np.maximum(b * b * p + r, 1e-9)  # noqa: E731
    mx = np.array([max((r_["pred"][c][:, 4].max() if len(r_["pred"].get(c, [])) else 0.0) for _ in [0])
                   for r_ in neg if len(r_["gt"].get(c, [])) == 0])
    fa = np.array([(mx >= t).mean() for t in GRID]) if len(mx) else np.full(len(GRID), np.nan)
    return {"p": p, "r": r, "f1": np.nan_to_num(f(1)), "f2": np.nan_to_num(f(2)), "fa": fa, "n_gt": int(n_gt),
            "n_neg": int(len(mx))}


def at(cv, i):
    return None if i is None else {"conf": float(GRID[i]), "p": float(cv["p"][i]), "r": float(cv["r"][i]),
                                   "f1": float(cv["f1"][i]), "f2": float(cv["f2"][i]), "fa": float(cv["fa"][i])}


def rules(cv):
    out = {"best_f1": at(cv, int(np.argmax(cv["f1"]))), "f2": at(cv, int(np.argmax(cv["f2"])))}
    ok = np.where(cv["r"] >= 0.80)[0]
    out["r80"] = at(cv, int(ok.max())) if len(ok) else None            # highest conf with R >= 0.80
    p50 = np.where(cv["p"] >= 0.50)[0]
    if len(p50):
        m = cv["r"][p50].max()
        out["maxr_p50"] = at(cv, int(p50[cv["r"][p50] >= m].max()))   # max R with P >= 0.50 (highest conf at that R)
    else:
        out["maxr_p50"] = None
    for lim in (0.01, 0.015, 0.02):
        okf = np.where(cv["fa"] <= lim)[0]
        out[f"fa_le_{lim * 100:g}"] = at(cv, int(okf.min())) if len(okf) else None   # lowest conf with FA <= lim
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="v3")
    a = ap.parse_args(argv)
    from pipeline.common import pipeline_config

    scfg = pipeline_config()["scene"]
    names = class_names()
    assert len(names) == 47
    out = path("reports_dir") / "eval"
    jp, mp = out / f"thresholds_{a.name}.json", out / f"thresholds_{a.name}.md"
    if jp.exists() or mp.exists():
        raise SystemExit(f"exists: {jp} / {mp}")
    safety = {k: v["safety"] for k, v in yaml.safe_load(open("config/class_tiers_notes.yaml", encoding="utf-8")).items()
              if isinstance(v, dict) and "safety" in v}
    ct = json.load(open(out / f"class_table_{a.name}.json", encoding="utf-8"))["metrics"]
    cdir = CACHE / "v2_gates" / a.name
    rows2 = load_split(V2EVAL, "val")
    rec2 = build_records(rows2, load_preds(cdir / "preds_v2val.npz"), scfg)
    rec_b = build_records(load_split(V2EVAL, "val_banknote_real"), load_preds(cdir / "preds_val_banknote_real.npz"), scfg)
    res = {}
    for c in OLD + NEW + [BANKNOTE, TEXT]:
        n = names[c]
        if c == BANKNOTE:
            pos, neg = rec_b, [r for r in rec2 if r["source"] != "rf_egp_currency"]
        elif c == TEXT:
            pos = neg = [r for r in rec2 if r["source"] == "hiertext"]
        else:
            pos = neg = [r for r in rec2 if c in r["exhaustive"]]
        cv = curve(pos, neg, c) if pos else None
        sf = safety.get(n, "none")
        d = {"id": c, "safety": sf, "ship": n not in NOSHIP, "p85_op_conf": ct.get(n, {}).get("op_conf"),
             "p85_recall": ct.get(n, {}).get("recall_at_p85"), "p85_fa": ct.get(n, {}).get("fa_rate")}
        if cv is None:
            d.update(recommended=None, rule="no val data", n_gt=0)
            res[n] = d
            continue
        rl = rules(cv)
        d.update(n_gt=cv["n_gt"], n_neg=cv["n_neg"], rows=rl)
        crit = sf != "none" or n in ("banknote", "text")
        if n == "pole":
            fa1 = rl["fa_le_1"]
            if fa1 and fa1["r"] > 0.02:
                d["recommended"], d["rule"] = fa1, "pole: lowest conf with FA<=1%"
            else:
                d["recommended"], d["rule"] = fa1, "pole: FA<=1% conf has recall ~0 -> Omar decides"
        elif crit:
            r80 = rl["r80"]
            if r80 and r80["p"] >= 0.50:
                d["recommended"], d["rule"] = r80, "recall-first: highest conf with R>=0.80 (P>=0.50)"
            else:
                d["recommended"], d["rule"] = rl["f2"], "recall-first: max F2 (R>=0.80 not reachable at P>=0.50)"
        else:
            d["recommended"], d["rule"] = rl["best_f1"], "best F1"
        res[n] = d
    # person / car FA check at their recommended conf (report only)
    chk = {k: {"conf": res[k]["recommended"]["conf"], "fa": res[k]["recommended"]["fa"]} for k in ("person", "car")
           if res[k].get("recommended")}
    meta = {"name": a.name, "grid": "0.01..0.99 step 0.005", "val_only": True, "person_car_fa_check": chk}
    jp.write_text(json.dumps({"meta": meta, "classes": res}, indent=1, default=float), encoding="utf-8")
    f = lambda x, k=3: "-" if x is None or x != x else f"{x:.{k}f}"  # noqa: E731
    g = lambda x: "none" if not x else f"{x['conf']:.3f} ({x['p']:.2f}/{x['r']:.2f}/{x['fa']:.4f})"  # noqa: E731
    L = [f"# Per-class confidence thresholds - {a.name} (val only)", "",
         "Grid conf 0.01..0.99 step 0.005. P/R IoU 0.5; FA = share of exhaustive val images without the class that get a "
         "box >= conf (banknote: non-currency val images; text: HierText images without text). Safety = 12 hazard + 3 "
         "navigation (config/class_tiers_notes.yaml). ship=no (Omar map): " + ", ".join(sorted(NOSHIP)) + ".", "",
         "| id | class | safety | ship | rec conf | rule | P | R | FA | P85 conf | P85 R | P85 FA | best-F1 conf (P/R/FA) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, d in res.items():
        r = d.get("recommended")
        bf = d.get("rows", {}).get("best_f1")
        L.append(f"| {d['id']} | {n} | {d['safety']} | {'yes' if d['ship'] else 'no'} | {f(r and r['conf'])} | {d['rule']} | "
                 f"{f(r and r['p'])} | {f(r and r['r'])} | {f(r and r['fa'], 4)} | {f(d['p85_op_conf'])} | "
                 f"{f(d['p85_recall'])} | {f(d['p85_fa'], 4)} | "
                 f"{g(bf)} |")
    pr = res["pole"]["rows"]
    L += ["", "## Pole (FA targets)", "", "| FA limit | lowest conf | P | R | FA |", "|---|---|---|---|---|"]
    for k, lab in (("fa_le_1", "<=1%"), ("fa_le_1.5", "<=1.5%"), ("fa_le_2", "<=2%")):
        x = pr[k]
        L.append(f"| {lab} | " + (" | ".join([f(x['conf']), f(x['p']), f(x['r']), f(x['fa'], 4)]) if x else "not reachable | - | - | -") + " |")
    L += ["", "## Recall-first candidates (safety classes + triggers)", "",
          "| class | F2 conf (P/R/FA) | R>=0.80 conf (P/R/FA) | max R with P>=0.50 conf (P/R/FA) |", "|---|---|---|---|"]
    for n, d in res.items():
        if d["safety"] != "none" or n in ("banknote", "text"):
            rr = d.get("rows", {})
            L.append(f"| {n} | {g(rr.get('f2'))} | {g(rr.get('r80'))} | {g(rr.get('maxr_p50'))} |")
    mp.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(json.dumps(chk))


if __name__ == "__main__":
    main()
