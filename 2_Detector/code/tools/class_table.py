"""D69 F0: per-class quality table (all 47 classes) vs the D69 excellence target, plus real / teacher box
counts in the v2 train set and real boxes available in the raw annotation files (COCO, LVIS, O365 val,
OI v6 train). Laptop CPU, 0 CU; reuses the cached gate predictions (no inference).

  set AWPS_CLASSES=config/classes_v2.yaml
  python -m tools.class_table --name v2_check            # metrics + counts
  python -m tools.class_table --name v2_cont --no-raw    # refresh metrics only (raw counts cached)

Metrics per class on v2 val images where the class is exhaustive (same code as gate N): AP50, max recall at
precision >= 0.85, false-alarm rate at that conf (exhaustive val images without the class). banknote = gate B,
text = gate T (its own operating point). Target D69: AP50 >= 0.65, R@P85 >= 0.60, FA <= 1%.
-> reports/eval/class_table_<name>.{json,md}
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from awps_od.utils.classes import names as class_names
from awps_od.utils.config import path
from evaluation.class_masked_eval import build_records, load_split
from tools.build_v2 import COCO_NEW, LVIS_NEW, O365_NEW, OI_NEW
from tools.v2_gates import BANKNOTE, CACHE, NEW, OLD, TEXT, V2EVAL, gate_class, load_preds

RAW = CACHE / "phase2b" / "raw"
OVERLAY = CACHE / "phase2b" / "v2_overlay"
MAPS = Path("config/class_mapping")
TARGET = {"ap50": 0.65, "recall_at_p85": 0.60, "fa_rate": 0.01}
O365_TRAIN_SCALE = 1_742_292 / 80_000   # O365 v2 train / val images: only val json is local -> estimate


def cmap(src: str) -> dict:
    return yaml.safe_load(open(MAPS / f"{src}.yaml", encoding="utf-8"))["map"]


def raw_counts() -> dict[str, Counter]:
    out = {}
    m = cmap("coco2017") | COCO_NEW
    c = Counter()
    with zipfile.ZipFile(RAW / "coco" / "annotations_trainval2017.zip") as z:
        for part in ("train", "val"):
            d = json.load(z.open(f"annotations/instances_{part}2017.json"))
            cat = {x["id"]: m.get(x["name"]) for x in d["categories"]}
            c.update(cat[a["category_id"]] for a in d["annotations"] if cat[a["category_id"]])
    out["coco2017"] = c
    print("coco", sum(c.values()), flush=True)

    m = cmap("lvis_v1") | LVIS_NEW
    c = Counter()
    for part in ("train", "val"):
        with zipfile.ZipFile(RAW / "lvis" / f"lvis_v1_{part}.json.zip") as z:
            d = json.load(z.open(z.namelist()[0]))
        cat = {x["id"]: m.get(x["name"]) for x in d["categories"]}
        c.update(cat[a["category_id"]] for a in d["annotations"] if cat[a["category_id"]])
    out["lvis_v1"] = c
    print("lvis", sum(c.values()), flush=True)

    m = {k.casefold(): v for k, v in (cmap("objects365_v2") | O365_NEW).items()}
    d = json.load(open(RAW / "o365" / "zhiyuan_objv2_val.json", encoding="utf-8"))
    cat = {x["id"]: m.get(x["name"].casefold()) for x in d["categories"]}
    c = Counter(cat[a["category_id"]] for a in d["annotations"] if cat[a["category_id"]])
    out["objects365_v2_val"] = c
    out["objects365_v2_train_est"] = Counter({k: int(v * O365_TRAIN_SCALE) for k, v in c.items()})
    print("o365 val", sum(c.values()), flush=True)

    m = cmap("openimages_v7") | OI_NEW
    mid = {}
    for row in csv.reader(open(RAW / "oi" / "oidv7-class-descriptions-boxable.csv", encoding="utf-8")):
        if len(row) == 2 and row[1] in m:
            mid[row[0]] = m[row[1]]
    c = Counter()
    with open(RAW / "oi" / "oidv6-train-annotations-bbox.csv", encoding="utf-8") as f:
        hdr = f.readline().strip().split(",")
        li = hdr.index("LabelName")
        for line in f:
            k = mid.get(line.split(",", li + 1)[li])
            if k:
                c[k] += 1
    out["openimages_v6_train"] = c
    print("oi", sum(c.values()), flush=True)
    return out


def train_counts(names: list[str]) -> dict:
    """Boxes per class in v2 train: real vs teacher (class in the image's filled_classes), and real by source."""
    real, teach = Counter(), Counter()
    by_src = defaultdict(Counter)
    for r in csv.DictReader(open(OVERLAY / "manifests_v2" / "train.csv", encoding="utf-8")):
        lb = OVERLAY / "labels" / "train" / f"{r['image_id']}.txt"
        if not lb.exists():
            continue
        filled = set(r["filled_classes"].split("|")) - {""}
        for line in lb.read_text().splitlines():
            if line.split():
                n = names[int(float(line.split()[0]))]
                if n in filled:
                    teach[n] += 1
                else:
                    real[n] += 1
                    by_src[n][r["source"]] += 1
    return {n: {"real": real[n], "teacher": teach[n],
                "teacher_share": teach[n] / max(real[n] + teach[n], 1), "real_by_source": dict(by_src[n])}
            for n in names}


def metrics(name: str, names: list[str]) -> dict:
    from pipeline.common import pipeline_config

    gates = json.load(open(path("reports_dir") / "eval" / f"v2_gates_{name}.json", encoding="utf-8"))
    rows = load_split(V2EVAL, "val")
    rec = build_records(rows, load_preds(CACHE / "v2_gates" / name / "preds_v2val.npz"), pipeline_config()["scene"])
    out = {}
    for c in OLD + NEW:
        ex = [r for r in rec if c in r["exhaustive"]]
        d = gate_class(ex, ex, c) if ex else {"images": 0, "n_gt": 0}
        out[names[c]] = {k: d.get(k) for k in ("images", "n_gt", "ap50", "op_conf", "recall_at_p85", "fa_rate")}
        o1 = gates["O1"]["raw"]["per_class"].get(names[c])
        if o1:
            out[names[c]]["o1_delta_ap5095"] = o1["delta"]
    b = gates["B"]
    out["banknote"] = {k: b[k] for k in ("images", "n_gt", "ap50", "op_conf", "recall_at_p85", "fa_rate")}
    t = gates["T"]
    out["text"] = {"images": t["images"], "n_gt": t["n_gt"], "ap50": t["ap50"], "op_conf": t["op_conf"],
                   "recall_at_p85": None, "fa_rate": None, "recall_at_op": t["recall"], "precision_at_op": t["precision"]}
    for v in out.values():
        v["meets"] = {k: (v.get(k) is not None and v[k] == v[k] and
                          (v[k] <= t_ if k == "fa_rate" else v[k] >= t_)) for k, t_ in TARGET.items()}
        v["at_target"] = all(v["meets"].values())
    return out


def report(res: dict, names: list[str], name: str) -> str:
    f = lambda x, p=3: "-" if x is None or x != x else f"{x:.{p}f}"  # noqa: E731
    L = [f"# Per-class table vs D69 target - {name}", "",
         "Target: AP50 >= 0.65, recall >= 0.60 at precision >= 0.85, FA <= 1%. Val = v2 val images where the class "
         "is exhaustive. `real avail` = real boxes in the local raw files (COCO tv + LVIS tv + OI v6 train + "
         "O365 train *estimated* from val x21.8), before dedup with what is already used.", "",
         "| id | class | val GT | AP50 | R@P85 | FA | target | train real | teacher % | real avail (raw) | gap to 5k real |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, n in enumerate(names):
        v, t = res["metrics"].get(n, {}), res["train"].get(n, {})
        av = res.get("raw_total", {}).get(n)
        miss = lambda k: "" if v.get("meets", {}).get(k) else "**"  # noqa: E731
        L.append(f"| {i} | {n} | {v.get('n_gt', '-')} | {miss('ap50')}{f(v.get('ap50'))}{miss('ap50')} | "
                 f"{miss('recall_at_p85')}{f(v.get('recall_at_p85'))}{miss('recall_at_p85')} | "
                 f"{miss('fa_rate')}{f(v.get('fa_rate'), 4)}{miss('fa_rate')} | {'yes' if v.get('at_target') else 'no'} | "
                 f"{t.get('real', '-')} | {f(100 * t['teacher_share'], 0) if t else '-'} | {av if av is not None else '-'} | "
                 f"{max(0, 5000 - t['real']) if t else '-'} |")
    n_ok = sum(v["at_target"] for v in res["metrics"].values())
    L += ["", f"At target: **{n_ok} / {len(res['metrics'])}**. Text: T op point R {f(res['metrics']['text'].get('recall_at_op'))} "
          f"/ P {f(res['metrics']['text'].get('precision_at_op'))} (no R@P85 / FA defined)."]
    return "\n".join(L) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--no-raw", action="store_true", help="reuse raw/train counts from class_table_counts.json")
    a = ap.parse_args(argv)
    names = class_names()
    assert len(names) == 47, names
    out = path("reports_dir") / "eval"
    cnt_p = out / "class_table_counts.json"
    if a.no_raw and cnt_p.exists():
        cnt = json.load(open(cnt_p, encoding="utf-8"))
    else:
        raw = raw_counts()
        cnt = {"train": train_counts(names), "raw": {s: dict(c) for s, c in raw.items()}}
        cnt["raw_total"] = {n: sum(c.get(n, 0) for s, c in raw.items() if s != "objects365_v2_val") for n in names}
        cnt_p.write_text(json.dumps(cnt, indent=1), encoding="utf-8")
    res = {"name": a.name, "target": TARGET, "metrics": metrics(a.name, names), **cnt}
    (out / f"class_table_{a.name}.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    (out / f"class_table_{a.name}.md").write_text(report(res, names, a.name), encoding="utf-8")
    print(report(res, names, a.name))


if __name__ == "__main__":
    main()
