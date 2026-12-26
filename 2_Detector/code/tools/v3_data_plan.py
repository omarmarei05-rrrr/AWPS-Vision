"""D69 F3+F4 dry run (counts only, no download, no dataset change): which extra real images would bring each
class to >= 5,000 real train boxes, from sources that can be fetched per image on the laptop (COCO 2017 via
images.cocodataset.org, Open Images v6/v7 via the public bucket). Objects365 train needs whole patch archives
(not per image) and only the val json is local -> listed as available, not selected.

Excludes every image already in any v2 split (train / val / test*). Greedy: largest deficit first; per class,
COCO candidates before OI (COCO is exhaustive for most classes -> fewer teacher fills), images with the most
deficit-class boxes first. Counts every mapped box an image brings (all 47 classes).
Input: reports/eval/class_table_counts.json (tools.class_table). -> reports/eval/v3_data_plan.json
"""
from __future__ import annotations

import csv
import json
import os
import zipfile
from collections import Counter, defaultdict

os.environ.setdefault("AWPS_CLASSES", "config/classes_v2.yaml")
from awps_od.utils.config import path  # noqa: E402
from tools.build_v2 import COCO_NEW, OI_NEW  # noqa: E402
from tools.class_table import OVERLAY, RAW, cmap  # noqa: E402

TARGET = 5000
NO_PUBLIC = {"tuk_tuk", "hole", "crosswalk", "banknote", "text"}    # no COCO / OI source (own sets only)
KB = {"coco2017": 160, "openimages_v7": 280}                       # mean file size (KB), estimate


def used_keys() -> set[str]:
    keys = set()
    for f in (OVERLAY / "manifests_v2").glob("*.csv"):
        for r in csv.DictReader(open(f, encoding="utf-8")):
            keys.add(r["image_id"].split("__", 1)[-1])
    return keys


def coco_images(used: set) -> dict[str, Counter]:
    m = cmap("coco2017") | COCO_NEW
    out = {}
    with zipfile.ZipFile(RAW / "coco" / "annotations_trainval2017.zip") as z:
        for part in ("train", "val"):
            d = json.load(z.open(f"annotations/instances_{part}2017.json"))
            cat = {x["id"]: m.get(x["name"]) for x in d["categories"]}
            per = defaultdict(Counter)
            for a in d["annotations"]:
                c = cat[a["category_id"]]
                if c and not a.get("iscrowd"):
                    per[a["image_id"]][c] += 1
            for iid, cnt in per.items():
                k = f"{part}2017_{iid:012d}"
                if k not in used:
                    out["coco2017:" + k] = cnt
    return out


def oi_images(used: set, want: set) -> dict[str, Counter]:
    m = cmap("openimages_v7") | OI_NEW
    mid = {}
    for row in csv.reader(open(RAW / "oi" / "oidv7-class-descriptions-boxable.csv", encoding="utf-8")):
        if len(row) == 2 and row[1] in m:
            mid[row[0]] = m[row[1]]
    per = defaultdict(Counter)
    with open(RAW / "oi" / "oidv6-train-annotations-bbox.csv", encoding="utf-8") as f:
        hdr = f.readline().strip().split(",")
        ii, li = hdr.index("ImageID"), hdr.index("LabelName")
        for line in f:
            p = line.split(",", max(ii, li) + 1)
            c = mid.get(p[li])
            if c:
                per[p[ii]][c] += 1
    return {"openimages_v7:" + k: v for k, v in per.items() if k not in used and want & set(v)}


def main() -> None:
    cnt = json.load(open(path("reports_dir") / "eval" / "class_table_counts.json", encoding="utf-8"))
    real = {n: v["real"] for n, v in cnt["train"].items()}
    deficit = {n: TARGET - r for n, r in real.items() if r < TARGET and n not in NO_PUBLIC}
    used = used_keys()
    cand = coco_images(used)
    print("coco candidates", len(cand), flush=True)
    cand |= oi_images(used, set(deficit))
    print("all candidates", len(cand), flush=True)
    by_class = defaultdict(list)
    for k, v in cand.items():
        for c in v:
            if c in deficit:
                by_class[c].append(k)
    added, chosen = Counter(), {}
    for c in sorted(deficit, key=lambda n: -deficit[n]):
        need = deficit[c] - added[c]
        if need <= 0:
            continue
        pool = sorted(by_class[c], key=lambda k: (not k.startswith("coco"),
                                                  -sum(n for x, n in cand[k].items() if x in deficit)))
        for k in pool:
            if added[c] >= deficit[c]:
                break
            if k in chosen:
                continue
            chosen[k] = cand[k]
            added.update(cand[k])
    src = Counter(k.split(":")[0] for k in chosen)
    gb = sum(KB[s] * n for s, n in src.items()) / 1024 / 1024
    res = {"target_real_boxes": TARGET, "train_images_v2": 92746, "images_added": dict(src),
           "download_gb_est": round(gb, 2),
           "epoch_cost_factor": round(1 + sum(src.values()) / 92746, 3),
           "per_class": {n: {"real_v2": real[n], "deficit": deficit.get(n, 0), "added": added[n],
                             "real_v3": real[n] + added[n],
                             "candidates_left": len(set(by_class[n]) - set(chosen)) if n in deficit else None}
                         for n in real},
           "still_below": sorted(n for n in deficit if real[n] + added[n] < TARGET),
           "no_public_source": sorted(NO_PUBLIC),
           "o365_train_note": "O365 train boxes (estimated from val x21.8) are large for every new class, but need "
                              "patch archives (~tens of GB each) -> not selected; see class_table_counts.json"}
    (path("reports_dir") / "eval" / "v3_data_plan.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (path("reports_dir") / "eval" / "v3_data_plan_images.txt").write_text("\n".join(sorted(chosen)) + "\n",
                                                                          encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "per_class"}, indent=1))
    for n, v in res["per_class"].items():
        if v["deficit"] or v["added"]:
            print(n, v)


if __name__ == "__main__":
    main()
