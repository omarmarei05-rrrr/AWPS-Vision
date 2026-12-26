"""Confusion summary on v2 val (cached gate preds, CPU): where each class's GT goes and where its FPs land.

Usage: python -m tools.v2_confusion --name v2_cont [--conf op|0.25] -> reports/eval/confusion_<name>[_c<conf>].json
Per class c, on v2 val images where c is exhaustive: GT -> correct / "as X" (IoU >= 0.5 with another class) /
missed; FP of c -> "on GT X" / background. conf = the class's operating conf from class_table_<name>.json
(fallback 0.25).
"""
import argparse, json, os
from collections import Counter
from pathlib import Path
import numpy as np
os.environ.setdefault("AWPS_CLASSES", "config/classes_v2.yaml")
from evaluation.class_masked_eval import box_iou, load_split, build_records
from pipeline.common import pipeline_config
from tools.v2_gates import load_preds, class_names, V2EVAL, CACHE

EVAL = Path("reports/eval")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--conf", default="op")
    a = ap.parse_args(argv)
    N = class_names()
    table = json.loads((EVAL / f"class_table_{a.name}.json").read_text(encoding="utf-8-sig"))["metrics"]
    rec = build_records(load_split(V2EVAL, "val"), load_preds(CACHE / f"v2_gates/{a.name}/preds_v2val.npz"),
                        pipeline_config()["scene"])
    out = {}
    for c, name in enumerate(N):
        oc = (table.get(name) or {}).get("op_conf") if a.conf == "op" else float(a.conf)
        oc = float(oc) if oc else 0.25
        gt_out, fp_out = Counter(), Counter()
        for r in rec:
            if c not in r["exhaustive"]:
                continue
            gc = r["gt"].get(c, np.zeros((0, 4)))
            # other-class preds/GT at their own op conf would be fairer; one conf keeps it simple and comparable
            others = [(k, p[p[:, 4] >= oc]) for k, p in r["pred"].items() if k != c and len(p)]
            same = r["pred"].get(c, np.zeros((0, 5))); same = same[same[:, 4] >= oc] if len(same) else same
            for b in gc:
                if len(same) and box_iou(b[None], same[:, :4]).max() >= 0.5:
                    gt_out["correct"] += 1; continue
                best, bk = 0.0, None
                for k, p in others:
                    if len(p):
                        v = box_iou(b[None], p[:, :4]).max()
                        if v > best: best, bk = v, k
                gt_out["as " + N[bk] if best >= 0.5 else "missed"] += 1
            for p in same:
                if len(gc) and box_iou(p[None, :4], gc).max() >= 0.5:
                    continue
                best, bk = 0.0, None
                for k, g in r["gt"].items():
                    if k != c and len(g):
                        v = box_iou(p[None, :4], g).max()
                        if v > best: best, bk = v, k
                fp_out["on GT " + N[bk] if best >= 0.5 else "background"] += 1
        n = sum(gt_out.values())
        if n:
            out[name] = {"conf": round(oc, 3), "n_gt": n, "gt": dict(gt_out.most_common(6)),
                         "fp": dict(fp_out.most_common(5)), "n_fp": sum(fp_out.values())}
    p = EVAL / (f"confusion_{a.name}.json" if a.conf == "op" else f"confusion_{a.name}_c{a.conf}.json")
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", p, len(out), "classes")


if __name__ == "__main__":
    main()
