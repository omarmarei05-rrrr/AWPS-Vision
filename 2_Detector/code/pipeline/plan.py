"""Per-class plan BEFORE the bulk download -> reports/class_plan.md.

    python -m pipeline.plan

Uses only annotation metadata that is cheap to get on the laptop:
  * COCO 2017: exact counts streamed from instances_{train,val}2017.json (ijson, low RAM), plus
    a simulation of the configured person-only downsampling and class-aware selection
  * Open Images: raw_dir/openimages_v7/plan_counts.csv from `fetch_openimages --plan`; projected
    instances = min(cap, images_c) * boxes_c / images_c for each targeted class (lower bound:
    co-occurring classes in the selected images are not counted)
  * LVIS: counted from any LVIS json present (val is on the laptop; train on Colab)
Other sources (Objects365, RDD2022, CDSet, Roboflow, T2) are counted in the Colab build.
Projections are labelled as such.
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter, defaultdict

from awps_od.utils.classes import load_classes, name_to_id
from awps_od.utils.config import path
from pipeline.common import Box, pipeline_config, raw_dir, setup_logging
from pipeline.harmonize import Mapping, class_aware_select

log = setup_logging("plan")


def coco_counts(subset: str, m: Mapping, crowd_max: float):
    import ijson

    f = raw_dir("coco2017") / "annotations" / f"instances_{subset}.json"
    with open(f, "rb") as fh:
        cats = {c["id"]: c["name"] for c in ijson.items(fh, "categories.item")}
    with open(f, "rb") as fh:
        area = {im["id"]: im["width"] * im["height"] for im in ijson.items(fh, "images.item")}
    per_img: dict[int, Counter] = defaultdict(Counter)
    crowd = Counter()
    with open(f, "rb") as fh:
        for a in ijson.items(fh, "annotations.item", use_float=True):
            if a["iscrowd"]:
                crowd[a["image_id"]] += a["bbox"][2] * a["bbox"][3]
                continue
            t = m.target(cats[a["category_id"]])
            if t:
                per_img[a["image_id"]][t] += 1
    keep = {i for i in area if crowd[i] / area[i] <= crowd_max}
    return {i: per_img.get(i, Counter()) for i in keep}, len(area) - len(keep)


def main(argv=None) -> None:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args(argv)
    cfg = pipeline_config()
    cc = cfg["sources"]["coco2017"]
    m = Mapping("coco2017")
    n2i = name_to_id()
    cols = defaultdict(Counter)
    notes = []

    tr, dropped_tr = coco_counts("train2017", m, cc["crowd_area_drop_fraction"])
    va, dropped_va = coco_counts("val2017", m, cc["crowd_area_drop_fraction"])
    for c in tr.values():
        cols["coco_train_all"].update(c)
    for c in va.values():
        cols["coco_val2017"].update(c)
    rng = random.Random(cfg["seed"])
    items = []
    person_only_dropped = 0
    for i, c in tr.items():
        if set(c) == {"person"} and rng.random() >= cc["person_only_keep_fraction"]:
            person_only_dropped += 1
            continue
        items.append({"boxes": [Box(n2i[k], .5, .5, .1, .1) for k, v in c.items() for _ in range(v)],
                      "c": c})
    sel = class_aware_select(items, cc["select"]["max_images"], cc["select"]["per_class_image_quota"],
                             cfg["seed"])
    for it in sel:
        cols["coco_train_selected"].update(it["c"])
    notes.append(f"COCO train2017: {len(tr)} images after crowd filter ({dropped_tr} dropped), "
                 f"{person_only_dropped} person-only images dropped, {len(sel)} selected "
                 f"(max_images={cc['select']['max_images']}). val2017: {len(va)} images "
                 f"({dropped_va} dropped for crowd).")

    oi_file = raw_dir("openimages_v7") / "plan_counts.csv"
    if oi_file.exists():
        oc = cfg["sources"]["openimages_v7"]
        caps, keep_g = oc["per_class_max_images"], set(oc.get("keep_groupof_for", []))
        with open(oi_file, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                # same filters as convert_openimages: no depictions, no group-of (unless kept)
                usable = int(r["boxes"]) - int(r["depiction_boxes"]) * bool(oc.get("skip_depictions")) \
                    - (0 if r["oi_class"] in keep_g else int(r["groupof_boxes"]))
                cols["oi_available_boxes"][r["awps_class"]] += usable
                if r["oi_class"] in caps and int(r["images"]):
                    take = min(caps[r["oi_class"]], int(r["images"]))
                    cols["oi_projected"][r["awps_class"]] += round(take * usable / int(r["images"]))
        notes.append("Open Images: boxes from the full train box CSV (streamed); projection counts "
                     "only the targeted class in each selected image (lower bound).")
    else:
        notes.append("Open Images: plan_counts.csv missing - run `python -m pipeline.fetch_openimages --plan`.")

    # LVIS (overlay on COCO): count mapped categories in whichever LVIS jsons are present.
    # Only images whose COCO split is train2017 add to the train projection.
    lm = Mapping("lvis_v1")
    for split in ("train", "val"):
        f = raw_dir("lvis_v1") / f"lvis_v1_{split}.json"
        if not f.exists():
            notes.append(f"LVIS {split}: json not on this machine - counted in the Colab build.")
            continue
        import ijson
        with open(f, "rb") as fh:
            cats = {c["id"]: c["name"] for c in ijson.items(fh, "categories.item")}
        with open(f, "rb") as fh:
            coco_split = {im["id"]: im["coco_url"].split("/")[-2] for im in ijson.items(fh, "images.item")}
        with open(f, "rb") as fh:
            for a in ijson.items(fh, "annotations.item"):
                tgt = lm.target(cats[a["category_id"]])
                if tgt:
                    col = "lvis_on_train2017" if coco_split[a["image_id"]] == "train2017" else "lvis_on_val2017"
                    cols[col][tgt] += 1
        notes.append(f"LVIS {split}: counted (all images; COCO selection subsamples train2017, so "
                     "the LVIS-on-train2017 figure is an upper bound).")

    flag = cfg["flag_min_instances"]
    L = ["# Per-class plan (before bulk download)", "",
         "Counts are from annotation files (scripts), projections are marked. NOT counted here "
         "(counted during the Colab build, so a 0 below is 'not counted yet', not 'no data'): "
         "Objects365, RDD2022, CDSet, Roboflow, LVIS train json.", ""]
    L += [f"- {n}" for n in notes]
    L += ["", "| id | class | tier | COCO train2017 (all) | COCO train selected (proj.) | COCO val2017 "
          "| OI usable boxes available | OI selected (proj.) | LVIS on train2017 (upper bound) "
          "| LVIS on val2017 | projected train (COCO+OI only) | flag |",
          "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for c in load_classes():
        proj = cols["coco_train_selected"][c.name] + cols["oi_projected"][c.name]
        fl = f"**< {flag}** - needs other sources" if c.tier in "SA" and proj < flag else ""
        L.append(f"| {c.id} | {c.name} | {c.tier} | {cols['coco_train_all'][c.name]} | "
                 f"{cols['coco_train_selected'][c.name]} | {cols['coco_val2017'][c.name]} | "
                 f"{cols['oi_available_boxes'][c.name]} | {cols['oi_projected'][c.name]} | "
                 f"{cols['lvis_on_train2017'][c.name]} | {cols['lvis_on_val2017'][c.name]} | {proj} | {fl} |")
    out = path("reports_dir") / "class_plan.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
