"""Detector v3 data build ("approve B", Omar 2026-10-15): a delta on top of the v2 overlay (47 classes).

    <awps venv>/python -m tools.build_v3 all        # unattended; stages resume from their markers
    <awps venv>/python -m tools.build_v3 <stage>    # select | fetch | truck | plan | dedup | fill | write | sample

Work dir C:/AWPS_cache/phase3/v3_build/ (build.log, <stage>.done, DONE / FAILED). Laptop only, 0 CU.
Omar's points (2026-10-15):
  1 v1 replay: every v1 train image (manifests4 train) is listed twice in list_train.txt (O1/O2 protection).
  2 F2 truck relabel on COCO train images (val / tests untouched): COCO truck box -> car when its LVIS
    fine label (IoU >= 0.7) is car-like, or (no LVIS match) when v2_cont calls it car AND CLIP ViT-L/14
    p(car) >= 0.8; COCO car box -> truck when its LVIS fine label is truck-like. Everything else kept.
  3 real data to ~5k train boxes for dog, sofa, bed, cat, toilet. Dog first from dog_extra
    dataset_v1 train + valid (its own test split is left out): Roboflow street dogs, then COCO, then OI;
    their dog-free images are dog negatives only (no dog box is ever added to them; the other classes get
    their real COCO labels + teacher fill). Then COCO / OI per image, as tools/v3_data_plan.py.
  4 hole / door stay targets: door gets OI Door images (up to +2,500 real boxes); hole has no public
    per-image source on the laptop -> reported, ship:false with a documented limitation if it fails.
  5 lamp / plate teacher fill: higher operating conf (class_pilot curves), applied to the v2 fills too.
  6-8 targets / gates / thresholds: docs only (D76); nothing here changes val or the locked tests.
New images: pHash vs every locked split (test, test_T2, test_text, test_banknote, test_banknote_comp,
test_vidvip) and vs val / train -> dropped on any hit (Hamming <= 8); image keys of every v2 split excluded.
Output: C:/AWPS_cache/phase3/v3_overlay (all labels, new images hard-linked, lists, data_v3.yaml); on Colab it
is unzipped on top of the v2 overlay. Reports: reports/data/v3_build.{md,json}, C:/AWPS_cache/phase3/review/.
"""
from __future__ import annotations

import csv
import json
import os
import random
import shutil
import sys
import traceback
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tools.v2b_common as V  # noqa: E402
from tools import build_v2 as B  # noqa: E402
from tools.v2b_common import (  # noqa: E402
    MAN4, N2I, NAMES47, P2A, P2B, RAW, TEACHER, HashIndex, box_iou, fetch_many, jdump, log, phash_file,
    read_lines, to_xyxy, write_lf, yline,
)

P3 = Path("C:/AWPS_cache/phase3")
W3 = P3 / "v3_build"
OUT = P3 / "v3_overlay"
REVIEW = P3 / "review"
V2OUT = P2B / "v2_overlay"
V2WORK = P2B / "build"
DOG = Path("datasets/dog_extra/data")   # extra dog images (Roboflow street dogs + COCO)
V2CONT = "C:/AWPS_cache/v2/v2_cont/best.pt"
TARGET = 5000
BALANCE = ("dog", "sofa", "bed", "cat", "toilet")
DOOR_ADD = 2500
NEW_THR = {"lamp": 0.50, "plate": 0.30}     # class_pilot: lamp YOLOE P 0.97 / R 0.66 @0.5 (was 0.10: P 0.80);
#                                             plate OWLv2-B P 0.94 / R 0.33 @0.3 (was 0.25: P 0.83)
CAR_LIKE = {"car_(automobile)", "minivan", "jeep", "cab_(taxi)", "police_cruiser"}
TRUCK_LIKE = {"pickup_truck", "truck", "trailer_truck", "garbage_truck", "tow_truck"}
CLIP_THR = 0.8
CAR, TRUCK, DOGI = N2I["car"], N2I["truck"], N2I["dog"]
LOCKED = B.LOCKED
OI_V1 = None   # filled lazily (tools.class_table.cmap)

V.WORK = W3    # v2b_common.log writes here
assert len(NAMES47) == 47, "AWPS_CLASSES must not be set: names() + banknote/text + NEW is the v2 list"
os.environ.setdefault("AWPS_CLASSES", "config/classes_v2.yaml")   # only for tools.class_table / v3_data_plan (lazy)


def done(s):
    return (W3 / f"{s}.done").exists()


def mark(s, info=None):
    jdump(info or {}, W3 / f"{s}.done")


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def oi_map():
    from tools.class_table import cmap
    return cmap("openimages_v7") | B.OI_NEW


def v2_records():
    return jload(V2WORK / "records_dedup.json")


def used_keys(recs) -> set[str]:
    """source keys (COCO 'train2017_000000000042' / OI id) of every image in any v2 split."""
    out = set()
    for r in recs:
        out.add(r["iid"].split("__", 1)[-1])
    return out


# ==== stage: select ===============================================================================
def dog_items(used):
    """dog_extra dataset_v1 train + valid -> candidate items (its test split is left out)."""
    items = []
    for r in csv.DictReader(open(DOG / "dataset_v1/split_manifest.csv", encoding="utf-8")):
        if r["split"] not in ("train", "valid"):
            continue
        sp = r["split"]
        f = DOG / "dataset_v1" / sp / "images" / r["filename"]
        stem = Path(r["filename"]).stem
        src = r["source"]
        if src == "coco":
            cid = int(stem.split("_")[1])
            key, kind = f"train2017_{cid:012d}", "coco"
        elif src == "openimages":
            key, kind = stem.split("_", 1)[1], "oi"
        else:
            key, kind = stem, "roboflow"
        if key in used:
            continue
        items.append({"key": key, "kind": kind, "file": str(f), "dog_src": src, "dog_kind": r["kind"],
                      "dog_label": str(DOG / "dataset_v1" / sp / "labels" / f"{stem}.txt"),
                      "n_dog": int(r["n_boxes"] or 0)})
    return items


def st_select():
    from tools.v3_data_plan import coco_images
    recs = v2_records()
    used = used_keys(recs)
    cnt = jload(Path("reports/eval/class_table_counts.json"))
    real = Counter({n: v["real"] for n, v in cnt["train"].items()})
    st = Counter()
    chosen = {}                                   # key -> item
    # ---- 1. dog: dog_extra (roboflow street dogs, then COCO, then OI) + all its dog-free images
    di = dog_items(used)
    order = {"roboflow": 0, "coco": 1, "oi": 2}
    coco_cnt = coco_images(used)                  # 'coco2017:train2017_...' -> Counter of mapped classes
    oim = oi_map()
    oi_cnt = oi_counts(used, oim)
    added = Counter()
    for it in sorted(di, key=lambda x: (x["dog_kind"] != "negative", order[x["kind"]])):
        if it["dog_kind"] == "negative":
            c = coco_cnt.get("coco2017:" + it["key"], Counter()) if it["kind"] == "coco" else Counter()
            c = Counter({k: v for k, v in c.items() if k != "dog"})
        else:
            if real["dog"] + added["dog"] >= TARGET:
                st["dog_extra_skipped_target_reached"] += 1
                continue
            if it["kind"] == "coco":
                c = coco_cnt.get("coco2017:" + it["key"], Counter({"dog": it["n_dog"]}))
            elif it["kind"] == "oi":
                c = oi_cnt.get(it["key"], Counter({"dog": it["n_dog"]}))
            else:
                c = Counter({"dog": it["n_dog"]})
        chosen[it["key"]] = {**it, "counts": dict(c), "why": "dog_extra_" + it["dog_kind"]}
        added.update(c)
        st[f"dog_extra_{it['kind']}_{it['dog_kind']}"] += 1
    # ---- 2. COCO / OI per image for the balance classes (largest deficit first, COCO before OI)
    cand = {**{k.split(":", 1)[1]: ("coco", v) for k, v in coco_cnt.items()},
            **{k: ("oi", v) for k, v in oi_cnt.items()}}
    deficit = lambda c: TARGET - real[c] - added[c]
    for c in sorted(BALANCE, key=lambda n: -deficit(n)):
        if deficit(c) <= 0:
            continue
        pool = sorted((k for k, (_, v) in cand.items() if v.get(c) and k not in chosen),
                      key=lambda k: (cand[k][0] != "coco", -sum(n for x, n in cand[k][1].items()
                                                               if x in BALANCE and deficit(x) > 0), k))
        for k in pool:
            if deficit(c) <= 0:
                break
            kind, v = cand[k]
            chosen[k] = {"key": k, "kind": kind, "counts": dict(v), "why": f"balance_{c}"}
            added.update(v)
    # ---- 3. door (hole: no public per-image source)
    rng = random.Random(0)
    pool = sorted(k for k, (kind, v) in cand.items() if kind == "oi" and v.get("door") and k not in chosen)
    rng.shuffle(pool)
    door0 = added["door"]
    for k in pool:
        if added["door"] - door0 >= DOOR_ADD:
            break
        chosen[k] = {"key": k, "kind": "oi", "counts": dict(cand[k][1]), "why": "door"}
        added.update(cand[k][1])
    res = {"real_v2": dict(real), "added_planned": dict(added), "images": dict(Counter(v["kind"] for v in chosen.values())),
           "why": dict(Counter(v["why"] for v in chosen.values())), "stats": dict(st),
           "door_pool_left": len(pool) - sum(1 for v in chosen.values() if v["why"] == "door"),
           "hole": "no public per-image source on the laptop (COCO / OI / LVIS have no hole / pothole class; "
                   "rdd2022 + VIDVIP are already in v2) -> no hole data added"}
    jdump(list(chosen.values()), W3 / "selected.json")
    mark("select", res)
    log(f"select: {len(chosen)} images {res['images']} why {res['why']}")


def oi_counts(used, oim):
    mid = {}
    for row in csv.reader(open(RAW / "oi" / "oidv7-class-descriptions-boxable.csv", encoding="utf-8")):
        if len(row) == 2 and row[1] in oim:
            mid[row[0]] = oim[row[1]]
    per = defaultdict(Counter)
    with open(RAW / "oi" / "oidv6-train-annotations-bbox.csv", encoding="utf-8") as f:
        hdr = f.readline().strip().split(",")
        ii, li, gi, di = (hdr.index(k) for k in ("ImageID", "LabelName", "IsGroupOf", "IsDepiction"))
        for line in f:
            p = line.rstrip("\n").split(",")
            c = mid.get(p[li])
            if c and p[gi] != "1" and p[di] != "1":
                per[p[ii]][c] += 1
    want = set(BALANCE) | {"door"}
    return {k: v for k, v in per.items() if k not in used and want & set(v)}


# ==== stage: fetch ================================================================================
def img_path(it) -> Path:
    if it.get("file"):
        return Path(it["file"])                          # dog_extra local copy
    if it["kind"] == "coco":
        return B.IMG / "coco" / f"{int(it['key'].split('_')[1]):012d}.jpg"
    return B.IMG / "oi" / f"{it['key']}.jpg"


def st_fetch():
    sel = jload(W3 / "selected.json")
    jobs = []
    for it in sel:
        if it.get("file"):
            continue
        if it["kind"] == "coco":
            part, i = it["key"].split("_")
            jobs.append((f"http://images.cocodataset.org/{part}/{i}.jpg", img_path(it)))
        else:
            jobs.append((f"https://s3.amazonaws.com/open-images-dataset/train/{it['key']}.jpg", img_path(it)))
    log(f"fetch: {len(jobs)} images ({sum(1 for it in sel if it.get('file'))} local dog_extra files)")
    failed = fetch_many(jobs, desc="v3")
    jdump(failed, W3 / "fetch_failed.json")
    mark("fetch", {"jobs": len(jobs), "failed": len(failed)})


# ==== stage: plan (records for the new images) ======================================================
def st_plan():
    sel = jload(W3 / "selected.json")
    st = Counter()
    coco_ids = {int(it["key"].split("_")[1]) for it in sel if it["kind"] == "coco"}
    cb, ccrowd, csize = B.load_coco(coco_ids)
    lb, lexh = B.load_lvis(coco_ids)
    oim = oi_map()
    desc = dict(r for r in csv.reader(open(RAW / "oi/oidv7-class-descriptions-boxable.csv", encoding="utf-8")) if len(r) == 2)
    rev = {m: oim[n] for m, n in desc.items() if n in oim}
    oi_ids = {it["key"] for it in sel if it["kind"] == "oi"}
    oib, oinx = defaultdict(list), defaultdict(set)
    with open(RAW / "oi/oidv6-train-annotations-bbox.csv", encoding="utf-8") as f:
        rd = csv.reader(f)
        ix = {k: i for i, k in enumerate(next(rd))}
        for r in rd:
            if r[ix["ImageID"]] in oi_ids and r[ix["LabelName"]] in rev:
                c = rev[r[ix["LabelName"]]]
                if r[ix["IsGroupOf"]] == "1" or r[ix["IsDepiction"]] == "1":
                    oinx[r[ix["ImageID"]]].add(c)
                else:
                    oib[r[ix["ImageID"]]].append((c, [float(r[ix[k]]) for k in ("XMin", "YMin", "XMax", "YMax")]))
    coco_exh = set(B.COCO_V1.values()) | set(B.COCO_NEW.values())
    lvis_map = {n: n for n in ("plate", "lamp", "pole", "barrier", "trash_bin", "traffic_sign")}
    recs = []
    for it in sel:
        f = img_path(it)
        if not f.exists():
            st["missing_image_" + it["kind"]] += 1
            continue
        neg = it.get("dog_kind") == "negative"
        if it["kind"] == "coco":
            k = int(it["key"].split("_")[1])
            if k not in csize:
                st["coco_not_in_json"] += 1
                continue
            W, H = csize[k]
            lab = B.coco_lines(cb[k], W, H, B.COCO_V1) + B.coco_lines(cb[k], W, H, B.COCO_NEW)
            lab += B.coco_lines(lb[k], W, H, lvis_map)
            crowd = {B.COCO_V1.get(n) or B.COCO_NEW.get(n) for n in ccrowd[k]} - {None}
            exh = (coco_exh | (lexh[k] & {"plate", "lamp"})) - crowd
            iid, src_name = f"coco2017__{it['key']}", "coco2017_v3"
            fill_new = {c for c in ("plate", "lamp") if c not in exh}
        elif it["kind"] == "oi":
            lab = [l for l in (V.nline(N2I[c], *b) for c, b in oib[it["key"]]) if l]
            exh = {c for c, _ in oib[it["key"]]} - oinx[it["key"]]
            iid, src_name = f"openimages_v7__{it['key']}", "openimages_v7_v3"
            fill_new = {c for c in TEACHER if c not in exh}
        else:
            lab = []
            for l in read_lines(Path(it["dog_label"])):
                v = l.split()
                lab.append(" ".join([str(DOGI)] + v[1:5]))
            exh = {"dog"}
            iid, src_name = f"dogextra__{it['key']}", "dog_extra_rf"
            fill_new = set(TEACHER)
        if it.get("dog_src"):
            src_name = f"dog_extra_{it['kind']}"
            exh.add("dog")                                  # dog labels are exhaustive in that dataset
        if neg:
            lab = [l for l in lab if int(l.split()[0]) != DOGI]
        notes = ["dog negative (dog_extra): no dog box added"] if neg else []
        x = B.rec(iid, "train", src_name, f"images/train/{iid}.jpg", lab, exh, src=f, fimg=f, fill_v1=True,
                  fill_new=fill_new, new_image=True, group=f"v3_{it['key']}", notes=notes)
        x["why"] = it["why"]
        recs.append(x)
        st[f"records_{src_name}"] += 1
    jdump(recs, W3 / "records_new.json")
    mark("plan", dict(st))
    log(f"plan: {len(recs)} new records {dict(st)}")


# ==== stage: dedup ================================================================================
def _ph(p):
    return p, phash_file(p)


def locked_and_existing_index(v2):
    """HashIndex over every v2 record with a known pHash, tagged '<split>|<source>'."""
    m4 = {}
    for s in ("train", "val", "test", "test_T2"):
        for r in csv.DictReader(open(MAN4 / f"{s}.csv", encoding="utf-8")):
            m4[r["image_id"]] = r.get("phash")
    ev = {r["image_id"]: r["phash"] for r in csv.DictReader(open(P2A / "evarest/manifest.csv", encoding="utf-8"))}
    bt = {r["image_id"]: r["phash"] for r in csv.DictReader(open(P2A / "banknote_test/manifest.csv", encoding="utf-8"))}
    cache = jload(V2WORK / "phash_cache.json")
    idx, st = HashIndex(), Counter()
    for r in v2:
        h = r.get("phash") or m4.get(r["iid"]) or ev.get(r["iid"]) or bt.get(r["iid"]) or (cache.get(r["src"]) if r["src"] else None)
        if not h and r["split"] in LOCKED and r.get("src") and Path(r["src"]).exists():
            v = phash_file(r["src"])
            h = f"{v:016x}" if v is not None else None
        if h:
            idx.add(int(h, 16), f"{r['split']}|{r['source']}|{r['iid']}")
            st["hashed_" + r["split"]] += 1
        else:
            st["no_hash_" + r["split"]] += 1
    return idx, st


def st_dedup():
    from multiprocessing import Pool
    recs = jload(W3 / "records_new.json")
    v2 = v2_records()
    cache_p = W3 / "phash_cache.json"
    cache = jload(cache_p) if cache_p.exists() else {}
    todo = [r["src"] for r in recs if r["src"] not in cache]
    log(f"dedup: hashing {len(todo)} new images")
    with Pool(8) as pool:
        for p, h in pool.imap_unordered(_ph, todo, chunksize=64):
            cache[p] = f"{h:016x}" if h is not None else None
    jdump(cache, cache_p)
    idx, cov = locked_and_existing_index(v2)
    st = Counter()
    locked_keys = {r["iid"].split("__", 1)[-1] for r in v2 if r["split"] in LOCKED}
    keep, hits_log = [], []
    for r in recs:
        r["phash"] = cache.get(r["src"])
        if not r["phash"]:
            st["dropped_unreadable"] += 1
            continue
        if r["iid"].split("__", 1)[-1] in locked_keys:
            st["dropped_key_in_locked"] += 1
            continue
        h = int(r["phash"], 16)
        hits = [idx.tag[k] for k in idx.query(h)]
        if hits:
            sp = sorted({t.split("|")[0] for t in hits}, key=lambda s: (s not in LOCKED, s))
            st[f"dropped_vs_{sp[0]}"] += 1
            hits_log.append({"iid": r["iid"], "hits": hits[:5]})
            continue
        idx.add(h, f"train|{r['source']}|{r['iid']}")
        keep.append(r)
    # verification pass: every kept image vs every locked hash (must be 0)
    lk = HashIndex()
    for h, t in zip(idx.h, idx.tag):
        if t.split("|")[0] in LOCKED:
            lk.add(h, t)
    verify = Counter()
    for r in keep:
        for k in lk.query(int(r["phash"], 16)):
            verify[lk.tag[k].split("|")[0]] += 1
    st["kept"] = len(keep)
    jdump(keep, W3 / "records_new_dedup.json")
    jdump(hits_log, W3 / "dedup_hits.json")
    info = {"stats": dict(st), "hash_coverage_v2": dict(cov), "verify_kept_vs_locked": {s: verify.get(s, 0) for s in LOCKED},
            "locked_images": {s: sum(1 for r in v2 if r["split"] == s) for s in LOCKED}}
    mark("dedup", info)
    log(f"dedup: {json.dumps(info)}")
    assert sum(verify.values()) == 0, verify


# ==== stage: truck (F2) ===========================================================================
def coco_key(r):
    s = r["iid"].split("__", 1)[-1]                       # train2017_000000042086
    if not s.startswith(("train2017_", "val2017_")):
        return None
    return int(s.split("_")[1])


def st_truck():
    """decisions per COCO truck / car label line of every COCO train record -> truck_decisions.json"""
    v2 = [r for r in v2_records() if r["split"] == "train" and r["source"] in ("coco2017", "coco2017_topup")]
    new = [r for r in jload(W3 / "records_new_dedup.json") if r["source"] in ("coco2017_v3", "dog_extra_coco")]
    recs = v2 + new
    ids = {coco_key(r) for r in recs} - {None}
    log(f"truck: {len(recs)} COCO train records")
    cb, _, csize = B.load_coco(ids)
    # LVIS vehicle fine labels
    lv = defaultdict(list)
    for part in ("train", "val"):
        z = zipfile.ZipFile(RAW / f"lvis/lvis_v1_{part}.json.zip")
        d = json.load(z.open(z.namelist()[0]))
        cats = {c["id"]: c["name"] for c in d["categories"]}
        for a in d["annotations"]:
            n = cats[a["category_id"]]
            if a["image_id"] in ids and (n in CAR_LIKE or n in TRUCK_LIKE):
                x, y, w, h = a["bbox"]
                lv[a["image_id"]].append((n, [x, y, x + w, y + h]))
        del d
    v2lab = {}
    out, cand = [], []
    for r in recs:
        k = coco_key(r)
        if k is None or k not in csize:
            continue
        W, H = csize[k]
        lab = label_lines_v2(r) if not r["new_image"] else r["labels"]
        v2lab[r["iid"]] = lab
        boxes = to_xyxy(lab, W, H)
        lvb = lv.get(k, [])
        for j, (c, b) in enumerate(boxes):
            if c not in (CAR, TRUCK):
                continue
            m = None
            if lvb:
                iou = box_iou([b], [x[1] for x in lvb])[0]
                if iou.max() >= 0.7:
                    m = lvb[int(iou.argmax())][0]
            d = {"iid": r["iid"], "j": j, "line": lab[j], "cls": NAMES47[c], "box": [round(v, 1) for v in b],
                 "lvis": m, "img": r["fimg"] or r["src"], "W": W, "H": H}
            if c == TRUCK and m in CAR_LIKE:
                d["new"], d["rule"] = "car", "lvis"
            elif c == CAR and m in TRUCK_LIKE:
                d["new"], d["rule"] = "truck", "lvis"
            elif c == TRUCK and m is None:
                d["new"], d["rule"] = None, "candidate"
                cand.append(d)
            else:
                d["new"], d["rule"] = None, "keep"
            out.append(d)
    log(f"truck: {len(out)} car/truck boxes, {len(cand)} unmatched COCO trucks -> v2_cont + CLIP")
    # v2_cont on the candidate images
    imgs = sorted({d["img"] for d in cand if d["img"] and Path(d["img"]).exists()})
    (W3 / "preds").mkdir(parents=True, exist_ok=True)
    B._predict_ultra(V2CONT, imgs, W3 / "preds" / "v2cont_vehicle.jsonl", lambda x: x[5] in ("car", "truck"), 0.1)
    pr = B._load_preds(W3 / "preds" / "v2cont_vehicle.jsonl")
    clip_todo = []
    for d in cand:
        p = [x for x in (pr.get(d["img"]) or []) if x[0] != "_size"]
        d["v2cont"] = None
        if p:
            iou = box_iou([d["box"]], [x[:4] for x in p])[0]
            if iou.max() >= 0.5:
                best = p[int(iou.argmax())]
                d["v2cont"] = [best[5], best[4]]
        if d["v2cont"] and d["v2cont"][0] == "car":
            clip_todo.append(d)
        else:
            d["rule"] = "keep_model_truck_or_none"
    log(f"truck: {len(clip_todo)} boxes the model calls car -> CLIP")
    clip_scores(clip_todo)
    for d in clip_todo:
        if d["p_car"] >= CLIP_THR:
            d["new"], d["rule"] = "car", "model+clip"
        else:
            d["rule"] = "keep_clip_unsure_or_truck"
    jdump(out, W3 / "truck_decisions.json")
    c = Counter((d["cls"], d["new"], d["rule"]) for d in out)
    info = {"boxes_checked": len(out), "by_rule": {f"{a}->{b or 'same'} [{r}]": n for (a, b, r), n in sorted(c.items(), key=str)},
            "truck_to_car": sum(1 for d in out if d["cls"] == "truck" and d["new"] == "car"),
            "car_to_truck": sum(1 for d in out if d["cls"] == "car" and d["new"] == "truck"),
            "images_changed": len({d["iid"] for d in out if d["new"]})}
    mark("truck", info)
    log(f"truck: {json.dumps(info)}")


def clip_scores(rows):
    import torch
    from transformers import CLIPModel, CLIPProcessor
    from tools.truck_clip_pilot import PROMPTS, crop
    name = "openai/clip-vit-large-patch14"
    model = CLIPModel.from_pretrained(name).to("cuda:0").eval()
    proc = CLIPProcessor.from_pretrained(name)
    texts = [f"a photo of {p}." for k in ("car", "truck") for p in PROMPTS[k]]
    n_car = len(PROMPTS["car"])
    with torch.no_grad():
        t = model.get_text_features(**proc(text=texts, return_tensors="pt", padding=True).to("cuda:0"))
        t = t / t.norm(dim=-1, keepdim=True)
    for i, d in enumerate(rows):
        try:
            with torch.no_grad():
                f = model.get_image_features(**proc(images=crop(d["img"], d["box"]), return_tensors="pt").to("cuda:0"))
                f = f / f.norm(dim=-1, keepdim=True)
                prob = (model.logit_scale.exp() * f @ t.T).softmax(-1)[0]
            d["p_car"] = round(float(prob[:n_car].sum()), 4)
        except Exception as e:  # noqa: BLE001
            d["p_car"] = 0.5
            log(f"  clip failed on {d['img']}: {e!r}")
        if i % 1000 == 999:
            log(f"  clip {i + 1}/{len(rows)}")


def label_path_v2(r) -> Path:
    stem = Path(r["img_rel"]).stem
    sub = str(Path(r["img_rel"]).parent)[len("images"):].replace("\\", "/")
    return V2OUT / f"labels{sub}/{stem}.txt"


def label_lines_v2(r):
    return read_lines(label_path_v2(r))


# ==== stage: fill (new images) ===================================================================
def st_fill():
    recs = jload(W3 / "records_new_dedup.json")
    P = W3 / "preds"
    P.mkdir(parents=True, exist_ok=True)
    v1_imgs = sorted({r["fimg"] for r in recs if r["fill_v1"]})
    new_imgs = sorted({r["fimg"] for r in recs if r["fill_new"]})
    lamp_imgs = sorted({r["fimg"] for r in recs if "lamp" in r["fill_new"]})
    coco80 = set(V.COCO_NAME.values()) | B.PREFILTER
    B._predict_ultra(B.BASELINE_A, v1_imgs, P / "baselineA.jsonl", lambda x: True, 0.1)
    B._predict_ultra(B.YOLO11X, new_imgs, P / "yolo11x.jsonl", lambda x: x[5] in coco80, 0.05)
    B._predict_ultra(B.YOLOE, lamp_imgs, P / "yoloe_lamp.jsonl", lambda x: True, 0.05, yoloe_names=["lamp"])
    y = B._load_preds(P / "yolo11x.jsonl")
    plate_imgs = sorted({r["fimg"] for r in recs if "plate" in r["fill_new"]})
    passed = [p for p in plate_imgs if y.get(p) and any(x[0] != "_size" and x[5] in B.PREFILTER and x[4] >= B.PREFILTER_CONF for x in y[p])]
    B._predict_owl(passed, P / "owlv2b_plate.jsonl")
    mark("fill", {"v1_fill_images": len(v1_imgs), "new_fill_images": len(new_imgs), "lamp_images": len(lamp_imgs),
                  "plate_images": len(plate_imgs), "plate_prefilter_kept": len(passed)})


# ==== stage: write ================================================================================
def merge(r, preds, pcfg, floor, st, teacher):
    old = dict(TEACHER)
    TEACHER.update(teacher)
    try:
        return B.merge_fill(r, preds, pcfg, floor, st)
    finally:
        TEACHER.clear()
        TEACHER.update(old)


def st_write():
    from pipeline.common import pipeline_config
    pcfg = pipeline_config()["pseudo_label"]
    floor = dict(pcfg.get("per_class_conf") or {})
    st = Counter()
    v2 = v2_records()
    new = jload(W3 / "records_new_dedup.json")
    m4_train = {r["image_id"] for r in csv.DictReader(open(MAN4 / "train.csv", encoding="utf-8"))}
    man2 = {r["image_id"]: r for r in csv.DictReader(open(V2OUT / "manifests_v2/train.csv", encoding="utf-8"))}
    trucks = defaultdict(dict)
    for d in jload(W3 / "truck_decisions.json"):
        if d["new"]:
            trucks[d["iid"]][d["j"]] = d
    thr_new = {c: (TEACHER[c][0], NEW_THR[c]) for c in NEW_THR}
    # ---- v2 records: lamp / plate re-threshold (train), truck relabel (train), unchanged elsewhere
    log("write: re-thresholding lamp / plate fills on v2 train")
    p2 = {k: B._load_preds(V2WORK / "preds" / f"{k}.jsonl") for k in ("baselineA", "yolo11x", "yoloe_lamp", "owlv2b_plate")}
    lp = {N2I["lamp"], N2I["plate"]}
    # nline bug (v2b_common, fixed 2026-10-15): v2 OI records lost every real new-class box although the class
    # is in their exhaustive set -> restore them on train (val / locked tests stay as gated)
    oi_tr = {r["iid"].split("__", 1)[1] for r in v2 if r["split"] == "train" and r["source"] == "openimages_v7"}
    oib, _ = B.load_oi(oi_tr)
    for r in v2:
        lab = label_lines_v2(r)
        r["labels_v2file"], r["labels_v3"], r["_new"] = lab, lab, False
        if r["split"] != "train":
            continue
        if r["source"] in B.NO_FILL and r["fill_new"]:
            r["fill_new"] = [c for c in r["fill_new"] if c not in B.NO_FILL[r["source"]]]
        if r["fimg"] and set(r["fill_new"]) & set(NEW_THR):
            s_old, s_new = Counter(), Counter()
            old = merge(r, p2, pcfg, floor, s_old, {})
            newp = merge(r, p2, pcfg, floor, s_new, thr_new)
            drop = Counter(l for l in old if int(l.split()[0]) in lp) - Counter(newp)
            if drop:
                have = Counter(lab)
                if any(have[l] < n for l, n in drop.items()):
                    st["rethreshold_label_mismatch"] += 1
                else:
                    lab = list((Counter(lab) - drop).elements())
                    for l, n in drop.items():
                        st[f"pseudo_removed_{NAMES47[int(l.split()[0])]}"] += n
            r["labels_v3"] = lab
        if r["source"] == "openimages_v7":
            k = r["iid"].split("__", 1)[1]
            add = [l for l in (V.nline(N2I[c], *b) for c, b in oib.get(k, []) if c in r["exh"]) if l]
            r["labels_v3"] = r["labels_v3"] + add
            st["oi_real_restored_images"] += bool(add)
            for l in add:
                st[f"oi_real_restored_{NAMES47[int(l.split()[0])]}"] += 1
        if r["iid"] in trucks:
            r["labels_v3"] = relabel(r["labels_v3"], trucks[r["iid"]], st)
    # ---- new records: fills with the v3 thresholds
    p3 = {k: B._load_preds(W3 / "preds" / f"{k}.jsonl") for k in ("baselineA", "yolo11x", "yoloe_lamp", "owlv2b_plate")}
    sf = Counter()
    for r in new:
        r["_new"] = True
        r["pseudo"] = merge(r, p3, pcfg, floor, sf, thr_new) if (r["fill_v1"] or r["fill_new"]) else []
        if "dog" in r["exh"]:
            r["pseudo"] = [l for l in r["pseudo"] if int(l.split()[0]) != DOGI]
        r["labels_v3"] = r["labels"] + r["pseudo"]
        if r["iid"] in trucks:
            r["labels_v3"] = relabel(r["labels_v3"], trucks[r["iid"]], st)
    # ---- write overlay
    if OUT.exists():
        shutil.rmtree(OUT)
    lists, man = defaultdict(list), defaultdict(list)
    inst = {k: defaultdict(Counter) for k in ("v2", "v3")}
    lines_w = defaultdict(Counter)                        # train boxes weighted by list repeats
    for r in v2 + new:
        lab = r["labels_v3"]
        write_lf(OUT / label_path_v2(r).relative_to(V2OUT), "\n".join(lab) + ("\n" if lab else ""))
        if r["_new"]:
            dst = OUT / r["img_rel"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(r["src"], dst)
            except OSError:
                shutil.copy2(r["src"], dst)
        rep = int(man2[r["iid"]]["repeat"]) if r["iid"] in man2 else 1
        v1 = r["split"] == "train" and r["iid"] in m4_train
        if v1:
            rep = max(rep, 2)
        r["repeat_v3"] = rep
        for _ in range(rep):
            lists[r["split"]].append("./" + r["img_rel"])
        n_real = len(r["labels"]) if r["_new"] else None
        for i, l in enumerate(lab):
            c = int(l.split()[0])
            inst["v3"][c][r["split"]] += 1
            if r["split"] == "train":
                lines_w[c]["v3"] += rep
        if not r["_new"]:
            for l in r["labels_v2file"]:
                c = int(l.split()[0])
                inst["v2"][c][r["split"]] += 1
                if r["split"] == "train":
                    lines_w[c]["v2"] += int(man2[r["iid"]]["repeat"]) if r["iid"] in man2 else 1
        if r["split"] == "train":
            man["train"].append({"image_id": r["iid"], "source": r["source"], "split": "train", "image": r["img_rel"],
                                 "exhaustive_classes": "|".join(r["exh"]), "n_boxes": len(lab),
                                 "n_real": n_real if n_real is not None else "", "v1": int(v1), "repeat": rep,
                                 "why": r.get("why", ""), "notes": "; ".join(r["notes"])})
    for sp, L in lists.items():
        write_lf(OUT / f"list_{sp}.txt", "\n".join(L) + "\n")
    (OUT / "manifests_v3").mkdir(parents=True, exist_ok=True)
    with open(OUT / "manifests_v3" / "train.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(man["train"][0]))
        w.writeheader()
        w.writerows(man["train"])
    names_y = [f"  {i}: {n}" for i, n in enumerate(NAMES47)]
    write_lf(OUT / "data_v3.yaml", "\n".join(["# detector v3 (approve B 2026-10-15, D76), 47 classes. Unzip on top of the v2 overlay.",
                                              "train: list_train.txt", "val: list_val.txt", "test: list_test.txt", "names:"] + names_y) + "\n")
    # ---- real vs pseudo per class (train): v2 manifest n_pseudo is per image; recount from the fills
    real_new = Counter(int(l.split()[0]) for r in new for l in r["labels"])
    pseudo_new = Counter(int(l.split()[0]) for r in new for l in r["pseudo"])
    v1_lines = sum(r["repeat_v3"] for r in v2 if r["split"] == "train" and r["iid"] in m4_train)
    rep = {"list_lines": {sp: len(L) for sp, L in lists.items()},
           "list_lines_v2": {"train": sum(int(m["repeat"]) for m in man2.values())},
           "v1_train_images": sum(1 for r in v2 if r["split"] == "train" and r["iid"] in m4_train),
           "v1_lines": v1_lines, "v1_line_share": round(v1_lines / len(lists["train"]), 4),
           "v1_line_share_v2": round(sum(1 for r in v2 if r["split"] == "train" and r["iid"] in m4_train) /
                                     sum(int(m["repeat"]) for m in man2.values()), 4),
           "new_images": dict(Counter(r["source"] for r in new)), "new_why": dict(Counter(r["why"] for r in new)),
           "instances": {NAMES47[c]: {"v2": dict(inst["v2"][c]), "v3": dict(inst["v3"][c]),
                                      "train_weighted_v2": lines_w[c]["v2"], "train_weighted_v3": lines_w[c]["v3"],
                                      "new_real": real_new[c], "new_pseudo": pseudo_new[c]} for c in range(len(NAMES47))},
           "label_edits": dict(st), "fill_new_images": dict(sf),
           "stages": {s: jload(W3 / f"{s}.done") for s in ("select", "fetch", "plan", "dedup", "truck", "fill") if done(s)},
           "thresholds": {"lamp": [TEACHER["lamp"][1], NEW_THR["lamp"]], "plate": [TEACHER["plate"][1], NEW_THR["plate"]]}}
    jdump(rep, Path("reports/data/v3_build.json"))
    write_md(rep)
    jdump([{k: r[k] for k in ("iid", "source", "fimg", "labels", "pseudo", "labels_v3")} for r in new], W3 / "records_new_final.json")
    mark("write", {"overlay": str(OUT), "train_lines": len(lists["train"])})
    log(f"write: {len(lists['train'])} train lines; reports/data/v3_build.md")


def relabel(lab, dec, st):
    """decisions point at label lines by content (lamp / plate removal shifts indices)."""
    lab = list(lab)
    for d in dec.values():
        if d["line"] in lab:
            lab[lab.index(d["line"])] = " ".join([str(N2I[d["new"]])] + d["line"].split()[1:])
            st[f"relabel_{d['cls']}_to_{d['new']}"] += 1
        else:
            st["relabel_line_mismatch"] += 1
    return lab


def write_md(r):
    f = lambda x: f"{x:,}"
    L = ["# Detector v3 data build (approve B 2026-10-15, D76) - result", "",
         "Generated by `python -m tools.build_v3 write`. Overlay `C:\\AWPS_cache\\phase3\\v3_overlay\\` (not in git), "
         "unzipped on top of the v2 overlay. Laptop only, 0 CU. Val and locked tests unchanged.", "",
         "## Train list", "",
         f"- lines v2 {f(r['list_lines_v2']['train'])} -> v3 **{f(r['list_lines']['train'])}**",
         f"- v1 train images {f(r['v1_train_images'])}, listed x2 -> {f(r['v1_lines'])} lines; "
         f"v1 share of train lines {r['v1_line_share_v2']:.1%} (v2) -> **{r['v1_line_share']:.1%}** (v3)",
         f"- new images: {json.dumps(r['new_images'])}; why: {json.dumps(r['new_why'])}", "",
         "## Boxes per class", "",
         "train = boxes in label files (real + pseudo, each image once); weighted = x list repeats; new = added images.", "",
         "| id | class | train v2 | train v3 | weighted v2 | weighted v3 | new real | new pseudo | val |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for i, n in enumerate(NAMES47):
        x = r["instances"][n]
        L.append(f"| {i} | {n} | {f(x['v2'].get('train', 0))} | {f(x['v3'].get('train', 0))} | {f(x['train_weighted_v2'])} | "
                 f"{f(x['train_weighted_v3'])} | {f(x['new_real'])} | {f(x['new_pseudo'])} | {f(x['v3'].get('val', 0))} |")
    L += ["", "## Label edits (train)", "", ", ".join(f"{k} {f(v)}" for k, v in sorted(r["label_edits"].items())), "",
          f"Teacher thresholds lamp {r['thresholds']['lamp'][0]} -> {r['thresholds']['lamp'][1]}, "
          f"plate {r['thresholds']['plate'][0]} -> {r['thresholds']['plate'][1]}.", "",
          "## Stages", ""] + [f"- **{k}**: {json.dumps(v)}" for k, v in r["stages"].items()]
    Path("reports/data/v3_build.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# ==== stage: sample (review sheet for Omar) =====================================================
def st_sample():
    from PIL import Image, ImageDraw
    rng = random.Random(15)
    REVIEW.mkdir(parents=True, exist_ok=True)
    tr = [d for d in jload(W3 / "truck_decisions.json") if d["new"] == "car" and d["cls"] == "truck"
          and d["img"] and Path(d["img"]).exists()]
    fills = [(r, l) for r in jload(W3 / "records_new_final.json") for l in r["pseudo"]]
    picks = {"truck_to_car": rng.sample(tr, min(30, len(tr))), "teacher_fill": rng.sample(fills, min(30, len(fills)))}
    rows = []

    def tile(img, box, cls, out):
        im = Image.open(img).convert("RGB")
        x1, y1, x2, y2 = box
        m = 0.25 * max(x2 - x1, y2 - y1, 32)
        c = im.crop((max(0, x1 - m), max(0, y1 - m), min(im.width, x2 + m), min(im.height, y2 + m)))
        d = ImageDraw.Draw(c)
        ox, oy = max(0, x1 - m), max(0, y1 - m)
        d.rectangle([x1 - ox, y1 - oy, x2 - ox, y2 - oy], outline=(255, 0, 0), width=3)
        c.thumbnail((320, 320))
        c.save(out, quality=88)

    for k, d in enumerate(picks["truck_to_car"]):
        fn = f"truck_{k:02d}.jpg"
        tile(d["img"], d["box"], "car", REVIEW / fn)
        rows.append(("truck_to_car", fn, d["iid"], f"COCO truck -> car ({d['rule']}; LVIS {d['lvis']}; v2_cont {d.get('v2cont')}; CLIP p_car {d.get('p_car')})"))
    for k, (r, l) in enumerate(picks["teacher_fill"]):
        im = Image.open(r["fimg"])
        (c, b), = to_xyxy([l], *im.size)
        fn = f"fill_{k:02d}.jpg"
        tile(r["fimg"], b, NAMES47[c], REVIEW / fn)
        rows.append(("teacher_fill", fn, r["iid"], f"pseudo {NAMES47[c]} ({r['source']})"))
    html = ["<!doctype html><meta charset=utf-8><title>v3 review sheet</title>",
            "<style>body{font:14px sans-serif;margin:16px}div{display:inline-block;width:330px;margin:6px;vertical-align:top}"
            "img{max-width:320px}</style>",
            "<h1>v3 review sheet: 30 truck->car relabels + 30 teacher-filled boxes</h1>"
            "<p>Red box = the label. Mark wrong ones by number in chat.</p>"]
    for grp in ("truck_to_car", "teacher_fill"):
        html.append(f"<h2>{grp}</h2>")
        for g, fn, iid, note in rows:
            if g == grp:
                html.append(f"<div><img src='{fn}'><br><b>{fn}</b> {iid}<br>{note}</div>")
    (REVIEW / "review_sheet.html").write_text("\n".join(html), encoding="utf-8")
    with open(REVIEW / "review_sheet.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group", "file", "image_id", "note", "omar_ok (y/n)"])
        for row in rows:
            w.writerow(list(row) + [""])
    mark("sample", {"truck_to_car": len(picks["truck_to_car"]), "teacher_fill": len(picks["teacher_fill"]),
                    "fill_pool": len(fills), "truck_pool": len(tr)})


STAGES = {"select": st_select, "fetch": st_fetch, "plan": st_plan, "dedup": st_dedup, "truck": st_truck,
          "fill": st_fill, "write": st_write, "sample": st_sample}


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    W3.mkdir(parents=True, exist_ok=True)
    for m in ("DONE", "FAILED"):
        (W3 / m).unlink(missing_ok=True)
    try:
        for name, fn in STAGES.items():
            if which not in ("all", name):
                continue
            if which == "all" and done(name):
                log(f"stage {name}: already done")
                continue
            log(f"stage {name}: start")
            fn()
            log(f"stage {name}: done")
        if which == "all":
            (W3 / "DONE").write_text("ok\n")
    except BaseException:  # noqa: BLE001
        log("FAILED\n" + traceback.format_exc())
        (W3 / "FAILED").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
