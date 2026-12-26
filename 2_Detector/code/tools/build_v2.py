"""Phase 2b data build v2 (D63 plan, approved D64): 47 classes, overlay on the v1 dataset.

    <awps venv>/python -m tools.build_v2 all        # unattended; stages resume from their markers
    <awps venv>/python -m tools.build_v2 <stage>    # fetch | hiertext | vidvip | banknote | plan | dedup | fill | write

Work dir C:/AWPS_cache/phase2b/build/ (build.log, <stage>.done, DONE / FAILED marker). Laptop only, 0 CU.
Stages
  fetch     COCO train2017 images (our COCO train for plate/lamp fill + cat mining, + the 6,804 D63
            top-up ids) and our OI train images (new-class fill), singly from the public hosts.
  hiertext  HierText train/validation tgz (public S3, ~3.4 GB) -> jpgs re-encoded, max side 1280.
  vidvip    tools/v2b_vidvip.py (mapping, duplicates, group split -> train / val / test_vidvip).
  banknote  tools/banknote_real.py (Roboflow train originals, leak rule, -> train / val_banknote_real).
  plan      one record per image: labels (v2p labels + new-class real boxes + legible-only text),
            exhaustive set, which classes the teachers may fill, image source.
  dedup     pHash (Hamming <= 8) of every new image vs every locked split (test, test_T2, test_text,
            test_banknote, test_banknote_comp, test_vidvip) and vs our other splits -> dropped.
  fill      laptop GPU (D64): Baseline A B2 fill of v1 classes on the new train images; new-class
            teachers (YOLO11x COCO classes; OWLv2-B plate only on YOLO11x-pre-filtered images, D64-A;
            YOLOE-11L lamp); v2p cat mining (cat >= 0.25 on cat-free cat-exhaustive COCO train -> x2).
  write     overlay C:/AWPS_cache/phase2b/v2_overlay (images hard-linked, labels, lists, manifests_v2,
            LOCK_v2.json, data_v2*.yaml) + reports/data/v2_build.{md,json}.
Safe choices (logged in the report): images not on the laptop (O365, rf_autorickshaw, cdset, rdd2022)
get no new-class fill (masked); test / test_T2 / test_text get real new-class labels and legible-only
text from the annotation files only (images never opened).
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import os
import shutil
import sys
import tarfile
import traceback
import zipfile
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.v2b_common import (  # noqa: E402
    BASELINE_A, COCO_NAME, MAN4, N2I, NAMES47, NC_V1, NEW, P2A, P2B, RAW, TEACHER, TEXT, V2P, V2P_BEST,
    WORK, YOLO11X, YOLOE, HashIndex, box_iou, fetch_many, jdump, log, nline, phash_file, read_lines,
    to_xyxy, write_lf, yline,
)

IMG = P2B / "img"
OUT = P2B / "v2_overlay"
DRY = P2B / "v2_dry_run_ids.json"          # tools/build_v2_dryrun output with the top-up ids (= D63)
LOCKED = ("test", "test_T2", "test_text", "test_banknote", "test_banknote_comp", "test_vidvip")
SPLITS = ("train", "val", "test", "test_T2", "test_banknote", "test_banknote_comp", "test_text",
          "test_vidvip", "val_banknote_real")
COCO_V1 = {"person": "person", "bicycle": "bicycle", "car": "car", "motorcycle": "motorcycle", "bus": "bus",
           "truck": "truck", "dog": "dog", "cat": "cat", "traffic light": "traffic_light",
           "fire hydrant": "fire_hydrant", "stop sign": "traffic_sign", "bench": "bench", "chair": "chair",
           "couch": "sofa", "bed": "bed", "dining table": "table", "toilet": "toilet", "sink": "sink",
           "refrigerator": "refrigerator", "microwave": "microwave", "tv": "tv", "bottle": "bottle",
           "cup": "cup", "cell phone": "cell_phone", "laptop": "laptop", "backpack": "bag",
           "handbag": "bag", "suitcase": "bag"}
COCO_NEW = {v: k for k, v in COCO_NAME.items()}
LVIS_NEW = {"plate": "plate", "paper_plate": "plate", "lamp": "lamp", "table_lamp": "lamp"}
LVIS_V1 = {"pole": "pole", "lamppost": "pole", "telephone_pole": "pole", "cone": "barrier",
           "trash_can": "trash_bin", "dumpster": "trash_bin", "street_sign": "traffic_sign", "stop_sign": "traffic_sign"}
O365_NEW = {"Book": "book", "Plate": "plate", "Remote": "remote", "Keyboard": "keyboard", "Potted Plant": "potted_plant",
            "Clock": "clock", "Umbrella": "umbrella", "Lamp": "lamp", "Vase": "vase", "Mouse": "mouse"}
OI_NEW = {"Bowl": "bowl", "Mixing bowl": "bowl", "Plate": "plate", "Remote control": "remote",
          "Computer keyboard": "keyboard", "Houseplant": "potted_plant", "Clock": "clock", "Wall clock": "clock",
          "Alarm clock": "clock", "Digital clock": "clock", "Umbrella": "umbrella", "Lamp": "lamp", "Vase": "vase",
          "Computer mouse": "mouse"}
PREFILTER = {"dining table", "bowl", "cup", "fork", "knife", "spoon", "wine glass", "bottle", "oven", "microwave",
             "sink", "refrigerator", "toaster", "chair", "couch", "tv", "potted plant", "vase", "bed", "book", "clock",
             "laptop", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut",
             "cake"}   # D64-A pilot (reports/pseudo/plate_prefilter): set S4 @ 0.05
PREFILTER_CONF = 0.05
NO_IMAGE_SOURCES = {"objects365_v2", "rf_autorickshaw_4gzak", "cdset", "rdd2022"}
# safe option after the build (D64): teachers were piloted on COCO/OI only; on VIDVIP street images
# YOLOE "lamp" fires on street-lamp heads (lamppost = pole in our mapping) and YOLO11x "potted plant" on
# shrubs/planters (VIDVIP has its own `shrubs` class) -> no fill there, class stays masked
NO_FILL = {"vidvip": {"lamp", "potted_plant"}}


def done(stage: str) -> bool:
    return (WORK / f"{stage}.done").exists()


def mark(stage: str, info=None) -> None:
    jdump(info or {}, WORK / f"{stage}.done")


def coco_file(i: int) -> Path:
    return IMG / "coco" / f"{i:012d}.jpg"


# ==== loaders ======================================================================================
def v2p_rows():
    orig = {}
    for s in ("train", "val", "test", "test_T2"):
        for r in csv.DictReader(open(MAN4 / f"{s}.csv", encoding="utf-8")):
            orig[r["image_id"]] = r
    rows = []
    for s in ("train", "val", "test", "test_T2", "test_banknote", "test_banknote_comp", "test_text"):
        for r in csv.DictReader(open(V2P / "manifests_v2p" / f"{s}.csv", encoding="utf-8")):
            m = orig.get(r["image_id"])
            p = Path(m["original_path"]) if m else Path(r["image"])
            key = {"coco2017": lambda: int(p.stem), "objects365_v2": lambda: p.name,
                   "openimages_v7": lambda: p.stem}.get(r["source"], lambda: None)()
            rows.append({**r, "key": key, "m4": m})
    return rows


def load_coco(ids: set):
    z = zipfile.ZipFile(RAW / "coco/annotations_trainval2017.zip")
    boxes, crowd, size = defaultdict(list), defaultdict(set), {}
    for part in ("train2017", "val2017"):
        d = json.load(z.open(f"annotations/instances_{part}.json"))
        cats = {c["id"]: c["name"] for c in d["categories"]}
        for i in d["images"]:
            if i["id"] in ids:
                size[i["id"]] = (i["width"], i["height"])
        for a in d["annotations"]:
            if a["image_id"] in ids:
                n = cats[a["category_id"]]
                if a.get("iscrowd"):
                    crowd[a["image_id"]].add(n)
                else:
                    boxes[a["image_id"]].append((n, a["bbox"]))
        del d
    return boxes, crowd, size


def load_lvis(ids: set):
    want = LVIS_NEW | LVIS_V1
    boxes, exh = defaultdict(list), defaultdict(set)
    for part in ("train", "val"):
        z = zipfile.ZipFile(RAW / f"lvis/lvis_v1_{part}.json.zip")
        d = json.load(z.open(z.namelist()[0]))
        cats = {c["id"]: c["name"] for c in d["categories"]}
        cid = defaultdict(set)
        for k, v in cats.items():
            if v in want:
                cid[want[v]].add(k)
        pos = defaultdict(set)
        for a in d["annotations"]:
            pos[a["image_id"]].add(a["category_id"])
            if a["image_id"] in ids and cats[a["category_id"]] in want:
                boxes[a["image_id"]].append((want[cats[a["category_id"]]], a["bbox"]))
        for im in d["images"]:
            if im["id"] not in ids:
                continue
            ne = set(im.get("not_exhaustive_category_ids", []))
            known = pos[im["id"]] | set(im.get("neg_category_ids", []))
            for c, s in cid.items():
                if s & known and not s & ne:
                    exh[im["id"]].add(c)
        del d
    return boxes, exh


def load_o365(files: set):
    d = json.load(open(RAW / "o365/zhiyuan_objv2_val.json", encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in d["categories"]}
    info = {i["id"]: (Path(i["file_name"]).name, i["width"], i["height"]) for i in d["images"]}
    boxes, size = defaultdict(list), {}
    for f, w, h in info.values():
        if f in files:
            size[f] = (w, h)
    for a in d["annotations"]:
        f = info[a["image_id"]][0]
        if f in files and cats[a["category_id"]] in O365_NEW and not a.get("iscrowd"):
            boxes[f].append((O365_NEW[cats[a["category_id"]]], a["bbox"]))
    return boxes, size


def load_oi(ids: set):
    desc = dict(csv.reader(open(RAW / "oi/oidv7-class-descriptions-boxable.csv", encoding="utf-8")))
    rev = {mid: OI_NEW[n] for mid, n in desc.items() if n in OI_NEW}
    boxes, group = defaultdict(list), defaultdict(set)
    with open(RAW / "oi/oidv6-train-annotations-bbox.csv", encoding="utf-8") as f:
        rd = csv.reader(f)
        ix = {k: i for i, k in enumerate(next(rd))}
        for r in rd:
            if r[ix["LabelName"]] in rev and r[ix["ImageID"]] in ids:
                c = rev[r[ix["LabelName"]]]
                if r[ix["IsGroupOf"]] == "1":
                    group[r[ix["ImageID"]]].add(c)
                else:
                    boxes[r[ix["ImageID"]]].append((c, [float(r[ix[k]]) for k in ("XMin", "YMin", "XMax", "YMax")]))
    return boxes, group


def cocotext_legible():
    from pipeline.text_blocks import merge_blocks, poly_to_box
    d = json.load(open(P2A / "cocotext/cocotext.v2.json", encoding="utf-8"))
    out = {}
    for iid, img in d["imgs"].items():
        anns = [d["anns"][str(k)] for k in d["imgToAnns"].get(iid, [])]
        w = np.array([poly_to_box(x["mask"]) if x.get("mask") else
                      [x["bbox"][0], x["bbox"][1], x["bbox"][0] + x["bbox"][2], x["bbox"][1] + x["bbox"][3]]
                      for x in anns]).reshape(-1, 4)
        leg = np.array([x["legibility"] == "legible" for x in anns], bool)
        b = merge_blocks(w[leg]) if leg.any() else np.zeros((0, 4))
        out[int(iid)] = (img["width"], img["height"], np.asarray(b).reshape(-1, 4).tolist())
    return out


def evarest_legible():
    from PIL import Image
    from pipeline.text_blocks import merge_blocks, poly_to_box
    raw = P2A / "evarest_raw/evarest"
    out = {}
    for line in open(raw / "train.txt", encoding="utf-8"):
        p, ann = line.rstrip("\n").split("\t")
        ann = json.loads(ann)
        with Image.open(raw / "images" / Path(p).name) as im:
            from PIL import ImageOps
            W0, H0 = ImageOps.exif_transpose(im).size
        w = np.array([poly_to_box([c for xy in x["points"] for c in xy]) for x in ann]).reshape(-1, 4)
        leg = np.array([x["transcription"] not in ("###", "*", "") for x in ann], bool)
        b = merge_blocks(w[leg]) if leg.any() else np.zeros((0, 4))
        out[f"evarest_det__{Path(p).stem}"] = (W0, H0, np.asarray(b).reshape(-1, 4).tolist())
    return out


def hiertext_ann():
    tv = set(json.load(open(RAW / "textocr/TextOCR_0.1_val.json", encoding="utf-8"))["imgs"])
    out = {}
    for part in ("train", "validation"):
        d = json.loads(gzip.open(RAW / f"hiertext/{part}.jsonl.gz", "rt", encoding="utf-8").read())
        for a in d["annotations"]:
            W, H = a["image_width"], a["image_height"]
            lines = []
            for p in a["paragraphs"]:
                lh = [max(v[1] for v in l["vertices"]) - min(v[1] for v in l["vertices"]) for l in p["lines"]]
                if not (p["legible"] and lh and max(lh) >= 0.01 * H):
                    continue
                xs = [v[0] for l in p["lines"] for v in l["vertices"]] + [v[0] for v in p["vertices"]]
                ys = [v[1] for l in p["lines"] for v in l["vertices"]] + [v[1] for v in p["vertices"]]
                ln = yline(TEXT, min(xs), min(ys), max(xs), max(ys), W, H)
                if ln:
                    lines.append(ln)
            out[(part, a["image_id"])] = {"labels": lines, "textocr_val": a["image_id"] in tv}
    return out


# ==== stage: fetch ================================================================================
def st_fetch():
    rows = v2p_rows()
    coco_train = sorted({r["key"] for r in rows if r["source"] == "coco2017" and r["split"] == "train"})
    oi_train = sorted({r["key"] for r in rows if r["source"] == "openimages_v7" and r["split"] == "train"})
    dry = json.load(open(DRY))
    top = dry["topup"]["ids"] + dry["topup"]["cat_negative_ids"]
    jobs = [(f"http://images.cocodataset.org/train2017/{i:012d}.jpg", coco_file(i)) for i in sorted(set(coco_train) | set(top))]
    log(f"fetch: COCO {len(jobs)} images")
    fc = fetch_many(jobs, desc="coco")
    jobs = [(f"https://s3.amazonaws.com/open-images-dataset/train/{i}.jpg", IMG / "oi" / f"{i}.jpg") for i in oi_train]
    log(f"fetch: OI {len(jobs)} images")
    fo = fetch_many(jobs, desc="oi")
    jdump({"coco_failed": fc, "oi_failed": fo}, WORK / "fetch_failed.json")
    mark("fetch", {"coco": len(coco_train), "topup": len(top), "oi": len(oi_train),
                   "coco_failed": len(fc), "oi_failed": len(fo)})


# ==== stage: hiertext =============================================================================
def st_hiertext():
    import requests
    from PIL import Image, ImageOps
    st = Counter()
    for part in ("train", "validation"):
        dst = IMG / "hiertext" / part
        dst.mkdir(parents=True, exist_ok=True)
        if (dst / "_complete").exists():
            continue
        for attempt in range(4):
            try:
                with requests.get(f"https://s3.amazonaws.com/open-images-dataset/ocr/{part}.tgz", stream=True, timeout=120) as r:
                    r.raise_for_status()
                    r.raw.decode_content = True
                    with tarfile.open(fileobj=r.raw, mode="r|gz") as tf:
                        for m in tf:
                            name = Path(m.name).name          # basename only: no path from the archive is used
                            if not m.isfile() or not name.lower().endswith(".jpg"):
                                continue
                            out = dst / name
                            if out.exists():
                                tf.members = []
                                continue
                            data = tf.extractfile(m).read()
                            try:
                                im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
                            except Exception:  # noqa: BLE001
                                st["unreadable_" + part] += 1
                                continue
                            im.thumbnail((1280, 1280))
                            im.save(out.with_suffix(".part"), "JPEG", quality=92)
                            out.with_suffix(".part").replace(out)
                            st[part] += 1
                            tf.members = []                    # streaming mode: keep memory flat
                (dst / "_complete").write_text("ok")
                break
            except Exception as e:  # noqa: BLE001
                log(f"hiertext {part}: attempt {attempt} failed: {e!r}")
        if not (dst / "_complete").exists():
            raise RuntimeError(f"hiertext {part} download failed")
        log(f"hiertext {part}: {len(list(dst.glob('*.jpg')))} images")
    mark("hiertext", dict(st))


# ==== stage: plan =================================================================================
def rec(iid, split, source, img_rel, labels, exh, *, src=None, fimg=None, fill_v1=False, fill_new=(),
        phash=None, group="", new_image=False, notes=()):
    return {"iid": iid, "split": split, "source": source, "img_rel": img_rel, "labels": list(labels),
            "exh": sorted(set(exh)), "src": str(src) if src else None, "fimg": str(fimg) if fimg else None,
            "fill_v1": fill_v1, "fill_new": sorted(set(fill_new)), "phash": phash, "group": group,
            "new_image": new_image, "notes": list(notes), "repeat": 1}


def coco_lines(boxes, W, H, mapping):
    out = []
    for n, (x, y, w, h) in boxes:
        if n in mapping:
            l = yline(N2I[mapping[n]], x, y, x + w, y + h, W, H)
            if l:
                out.append(l)
    return out


def st_plan():
    st = Counter()
    rows = v2p_rows()
    dry = json.load(open(DRY))
    top = dry["topup"]["ids"]
    catneg = dry["topup"]["cat_negative_ids"]
    coco_ids = {r["key"] for r in rows if r["source"] == "coco2017"} | set(top) | set(catneg)
    log("plan: loading annotations ...")
    cb, ccrowd, csize = load_coco(coco_ids)
    lb, lexh = load_lvis(coco_ids)
    ob, osize = load_o365({r["key"] for r in rows if r["source"] == "objects365_v2"})
    oib, oig = load_oi({r["key"] for r in rows if r["source"] == "openimages_v7"})
    ct = cocotext_legible()
    ev = evarest_legible()
    ht = hiertext_ann()
    coco_exh_v1 = Counter(r["m4"]["exhaustive_classes"] for r in rows if r["source"] == "coco2017" and r["m4"]).most_common(1)[0][0]
    coco_exh_v1 = set(coco_exh_v1.split("|"))
    oi_all = {r["key"] for r in rows if r["source"] == "openimages_v7"}
    oi_train = {r["key"] for r in rows if r["source"] == "openimages_v7" and r["split"] == "train"}
    ht_in_our_oi = {iid for (part, iid) in ht if part == "train"} & oi_train
    recs = []
    # ---- v2p images --------------------------------------------------------------------------------
    for r in rows:
        s, src, k = r["split"], r["source"], r["key"]
        img_rel = r["image"]
        lbl = V2P / ("labels" + img_rel[len("images"):]).rsplit(".", 1)[0]
        labels = read_lines(Path(str(lbl) + ".txt"))
        exh = set(x for x in r["exhaustive_classes"].split("|") if x)
        new_lines, fill_new, fimg, notes = [], set(), None, []
        if src == "coco2017":
            W, H = csize[k]
            new_lines += coco_lines(cb[k], W, H, COCO_NEW)
            new_lines += coco_lines([(n, b) for n, b in lb[k] if n in ("plate", "lamp")], W, H, {"plate": "plate", "lamp": "lamp"})
            crowd_new = {COCO_NEW[n] for n in ccrowd[k] if n in COCO_NEW}
            exh |= set(COCO_NEW.values()) - crowd_new
            exh |= lexh[k] & {"plate", "lamp"}
            if s == "train":
                fill_new = {c for c in ("plate", "lamp") if c not in exh}
                fimg = coco_file(k)
            if "text" in exh and k in ct:                         # legible-only text (D62/D64)
                W0, H0, blocks = ct[k]
                labels = [l for l in labels if int(l.split()[0]) != TEXT]
                for x1, y1, x2, y2 in blocks:
                    l = yline(TEXT, x1, y1, x2, y2, W0, H0)
                    if l:
                        labels.append(l)
                st[f"text_rebuilt_cocotext_{s}"] += 1
        elif src == "objects365_v2" and k in osize:
            W, H = osize[k]
            new_lines += coco_lines(ob[k], W, H, {c: c for c in NEW})
            exh |= set(O365_NEW.values())                        # bowl not mapped -> masked (no image here)
        elif src == "objects365_v2":
            st["o365_not_in_val_json"] += 1
        elif src == "openimages_v7":
            for c, b in oib[k]:
                l = nline(N2I[c], *b)
                if l:
                    new_lines.append(l)
            exh |= {c for c, _ in oib[k]} - oig[k]
            if s == "train":
                fill_new = {c for c in TEACHER if c not in exh}
                fimg = IMG / "oi" / f"{k}.jpg"
            if k in ht_in_our_oi and s == "train":               # 4 HierText images = our OI images
                labels = [l for l in labels if int(l.split()[0]) != TEXT] + ht[("train", k)]["labels"]
                exh.add("text")
                st["hiertext_labels_on_our_oi"] += 1
        elif src in ("rf_egp_currency", "evarest_det") and s == "train":
            fill_new = {c for c in TEACHER if c not in exh}
            fimg = V2P / img_rel
        if src == "evarest_det":
            W0, H0, blocks = ev[r["image_id"]]
            from PIL import Image
            with Image.open(V2P / img_rel) as im:
                W, H = im.size
            labels = [l for l in labels if int(l.split()[0]) != TEXT]
            for x1, y1, x2, y2 in blocks:
                l = yline(TEXT, x1 * W / W0, y1 * H / H0, x2 * W / W0, y2 * H / H0, W, H)
                if l:
                    labels.append(l)
            st[f"text_rebuilt_evarest_{s}"] += 1
        if src in NO_IMAGE_SOURCES and s == "train":
            notes.append("new classes masked: image not on laptop")
            st["masked_no_image_" + src] += 1
        if fimg is not None and not Path(fimg).exists():
            notes.append("fill image missing")
            st["fill_image_missing_" + src] += 1
            fimg, fill_new = None, set()
        new_src = V2P / img_rel if src in ("rf_egp_currency", "evarest_det") or s in ("test_banknote", "test_banknote_comp") else None
        x = rec(r["image_id"], s, src, img_rel, labels + new_lines, exh, src=new_src, fimg=fimg,
                fill_new=fill_new, group=(r["m4"] or {}).get("group_id", ""), notes=notes)
        x["v2p_pseudo"] = int(r["n_pseudo"] or 0)
        recs.append(x)
    # ---- COCO top-up (train) -------------------------------------------------------------------------
    for k in top + catneg:
        W, H = csize[k]
        iid = f"coco2017__train2017_{k:012d}"
        lab = coco_lines(cb[k], W, H, COCO_V1) + coco_lines(cb[k], W, H, COCO_NEW)
        lab += coco_lines(lb[k], W, H, {n: n for n in ("plate", "lamp", "pole", "barrier", "trash_bin", "traffic_sign")})
        crowd = {COCO_V1.get(n) or COCO_NEW.get(n) for n in ccrowd[k]} - {None}
        exh = (coco_exh_v1 | set(COCO_NEW.values()) | (lexh[k] & {"plate", "lamp"})) - crowd
        if k in ct:
            W0, H0, blocks = ct[k]
            lab += [l for l in (yline(TEXT, *b, W0, H0) for b in blocks) if l]
            exh.add("text")
        f = coco_file(k)
        if not f.exists():
            st["topup_missing_image"] += 1
            continue
        x = rec(iid, "train", "coco2017_topup", f"images/train/{iid}.jpg", lab, exh, src=f, fimg=f,
                fill_v1=True, fill_new={c for c in ("plate", "lamp") if c not in exh}, new_image=True,
                notes=["cat-free indoor hard negative"] if k in catneg else [])
        recs.append(x)
    # ---- HierText -----------------------------------------------------------------------------------
    for (part, k), a in ht.items():
        split = "train" if part == "train" else "val"
        if part == "validation" and a["textocr_val"]:
            st["hiertext_val_excluded_textocr"] += 1
            continue
        if k in oi_all and not (part == "train" and k in ht_in_our_oi):
            st[f"hiertext_{part}_excluded_in_our_oi"] += 1
            continue
        if part == "train" and k in ht_in_our_oi:
            continue                                             # labels went onto our OI image
        f = IMG / "hiertext" / part / f"{k}.jpg"
        if not f.exists():
            st[f"hiertext_missing_{part}"] += 1
            continue
        iid = f"hiertext__{k}"
        recs.append(rec(iid, split, "hiertext", f"images/{split}/{iid}.jpg", a["labels"], {"text"}, src=f,
                        fimg=f if split == "train" else None, fill_v1=split == "train",
                        fill_new=set(TEACHER) if split == "train" else (), new_image=True, group=f"ht_{k}"))
    # ---- VIDVIP ---------------------------------------------------------------------------------------
    for v in json.loads((WORK / "vidvip_records.json").read_text()):
        tr = v["split"] == "train"
        recs.append(rec(v["iid"], v["split"], "vidvip", f"images/{v['split']}/{v['iid']}.jpg", v["labels"], v["exh"],
                        src=v["src"], fimg=v["src"] if tr else None, fill_v1=tr, fill_new=set(TEACHER) if tr else (),
                        phash=v["phash"], group=v["group"], new_image=True))
    # ---- real banknotes ---------------------------------------------------------------------------------
    bn = P2B / "banknote_real"
    if (bn / "manifest.csv").exists():
        for r in csv.DictReader(open(bn / "manifest.csv", encoding="utf-8")):
            f = bn / "images" / f"{r['image_id']}.jpg"
            tr = r["split"] == "train"
            recs.append(rec(r["image_id"], r["split"], "banknote_real", f"images/{r['split']}/{r['image_id']}.jpg",
                            read_lines(bn / "labels" / f"{r['image_id']}.txt"), {"banknote"}, src=f,
                            fimg=f if tr else None, fill_v1=tr, fill_new=set(TEACHER) if tr else (),
                            phash=r["phash"], group=r["group_id"], new_image=True))
    else:
        st["banknote_real_missing"] = 1
    st.update(Counter(f"records_{r['split']}_{r['source']}" for r in recs))
    jdump(recs, WORK / "records.json")
    mark("plan", dict(st))
    log(f"plan: {len(recs)} records")


# ==== stage: dedup ================================================================================
def _ph(p):
    return p, phash_file(p)


def st_dedup():
    recs = json.loads((WORK / "records.json").read_text())
    need = [r["src"] for r in recs if r["new_image"] and not r["phash"]]
    cache_p = WORK / "phash_cache.json"
    cache = json.loads(cache_p.read_text()) if cache_p.exists() else {}
    todo = [p for p in need if p not in cache]
    log(f"dedup: hashing {len(todo)} images")
    with Pool(8) as pool:
        for k, (p, h) in enumerate(pool.imap_unordered(_ph, todo, chunksize=64)):
            cache[p] = f"{h:016x}" if h is not None else None
            if k % 5000 == 4999:
                jdump(cache, cache_p)
    jdump(cache, cache_p)
    for r in recs:
        if r["new_image"] and not r["phash"]:
            r["phash"] = cache.get(r["src"])
    idx = HashIndex()
    # locks: v1 test/test_T2 + COCO test_text from manifests4; evarest test_text; banknote tests; test_vidvip
    m4 = {}
    for s in ("train", "val", "test", "test_T2"):
        for r in csv.DictReader(open(MAN4 / f"{s}.csv", encoding="utf-8")):
            m4[r["image_id"]] = r.get("phash")
    ev = {r["image_id"]: r["phash"] for r in csv.DictReader(open(P2A / "evarest/manifest.csv", encoding="utf-8"))}
    bt = {r["image_id"]: r["phash"] for r in csv.DictReader(open(P2A / "banknote_test/manifest.csv", encoding="utf-8"))}
    st = Counter()
    for r in recs:
        if r["new_image"]:
            continue
        h = m4.get(r["iid"]) or ev.get(r["iid"]) or bt.get(r["iid"])
        if not h and r["src"]:
            if r["src"] not in cache:
                v = phash_file(r["src"])
                cache[r["src"]] = f"{v:016x}" if v is not None else None
            h = cache[r["src"]]
        if h:
            idx.add(int(h, 16), f"{r['split']}|{r['source']}")
        else:
            st["existing_without_hash_" + r["split"]] += 1
    for r in recs:
        if r["new_image"] and r["split"] == "test_vidvip" and r["phash"]:
            idx.add(int(r["phash"], 16), f"test_vidvip|vidvip")
    order = {"val_banknote_real": 0, "val": 1, "train": 2}
    keep = []
    for r in sorted(recs, key=lambda r: order.get(r["split"], -1)):
        if not r["new_image"] or r["split"] == "test_vidvip":
            keep.append(r)
            continue
        if not r["phash"]:
            st["dropped_unreadable_" + r["source"]] += 1
            continue
        h = int(r["phash"], 16)
        hits = [idx.tag[k] for k in idx.query(h)]
        bad = [t for t in hits if t.split("|")[0] in LOCKED or t != f"{r['split']}|{r['source']}"]
        if bad:
            locked_hit = [t for t in bad if t.split("|")[0] in LOCKED]
            st[f"dropped_{r['source']}_{r['split']}_vs_{(locked_hit or bad)[0].split('|')[0]}"] += 1
            continue
        idx.add(h, f"{r['split']}|{r['source']}")
        keep.append(r)
    jdump(cache, cache_p)
    jdump(keep, WORK / "records_dedup.json")
    st["kept"] = len(keep)
    st["dropped_total"] = len(recs) - len(keep)
    mark("dedup", dict(st))
    log(f"dedup: {dict(st)}")


# ==== stage: fill =================================================================================
def _predict_ultra(model_path, paths, out_p, keep_fn, conf, yoloe_names=None, batch=16):
    """cached per-image predictions -> jsonl {path: [[x1,y1,x2,y2,conf,name],...]}; resumes."""
    done_ = set()
    if out_p.exists():
        for l in open(out_p, encoding="utf-8"):
            try:
                done_.add(next(iter(json.loads(l))))
            except Exception:  # noqa: BLE001
                pass
    todo = [p for p in paths if p not in done_]
    log(f"fill: {out_p.stem}: {len(todo)} of {len(paths)} images to run")
    if not todo:
        return
    if yoloe_names:
        from ultralytics import YOLOE
        cwd = os.getcwd()
        os.chdir(Path(model_path).parent)            # text encoder mobileclip_blt.ts is cached there
        try:
            m = YOLOE(model_path)
            m.set_classes(yoloe_names, m.get_text_pe(yoloe_names))
        finally:
            os.chdir(cwd)
    else:
        from ultralytics import YOLO
        m = YOLO(model_path)
    with open(out_p, "a", encoding="utf-8") as f:
        for s in range(0, len(todo), batch):
            chunk = todo[s:s + batch]
            try:
                res = m.predict(chunk, conf=conf, device=0, verbose=False, max_det=300, imgsz=640)
            except Exception as e:  # noqa: BLE001  (one bad file must not stop the run)
                log(f"  batch failed ({e!r}); single images")
                res = []
                for p in chunk:
                    try:
                        res += m.predict(p, conf=conf, device=0, verbose=False, max_det=300, imgsz=640)
                    except Exception:  # noqa: BLE001
                        res.append(None)
            for p, r in zip(chunk, res):
                if r is None:
                    f.write(json.dumps({p: None}) + "\n")
                    continue
                nm = yoloe_names or r.names
                b = [[*map(lambda v: round(v, 1), xy), round(c, 3), nm[int(k)]]
                     for xy, c, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]
                f.write(json.dumps({p: [x for x in b if keep_fn(x)] + [["_size", r.orig_shape[1], r.orig_shape[0]]]}) + "\n")
            if s % (batch * 250) == 0:
                f.flush()
                log(f"  {out_p.stem}: {s + len(chunk)}/{len(todo)}")


def _predict_owl(paths, out_p):
    import torch
    from PIL import Image
    from transformers import Owlv2ForObjectDetection, Owlv2Processor
    from tools.class_teacher_pilot import nms_per_class
    done_ = set()
    if out_p.exists():
        done_ = {next(iter(json.loads(l))) for l in open(out_p, encoding="utf-8") if l.strip()}
    todo = [p for p in paths if p not in done_]
    log(f"fill: owlv2b_plate: {len(todo)} of {len(paths)} images to run")
    if not todo:
        return
    name = "google/owlv2-base-patch16-ensemble"
    proc = Owlv2Processor.from_pretrained(name)
    model = Owlv2ForObjectDetection.from_pretrained(name).to("cuda:0").eval()
    with open(out_p, "a", encoding="utf-8") as f:
        for k, p in enumerate(todo):
            try:
                im = Image.open(p).convert("RGB")
                inp = proc(text=[["a photo of a plate"]], images=im, return_tensors="pt").to("cuda:0")
                with torch.no_grad():
                    o = model(**inp)
                side = max(im.size)
                res = proc.post_process_object_detection(o, threshold=0.2, target_sizes=[(side, side)])[0]
                b = nms_per_class([[*bb, sc, "plate"] for bb, sc in zip(res["boxes"].tolist(), res["scores"].tolist())])
                f.write(json.dumps({p: [[*map(lambda v: round(v, 1), x[:4]), round(x[4], 3), "plate"] for x in b]
                                    + [["_size", im.width, im.height]]}) + "\n")
            except Exception as e:  # noqa: BLE001
                log(f"  owl failed on {p}: {e!r}")
                f.write(json.dumps({p: None}) + "\n")
            if k % 500 == 499:
                f.flush()
                log(f"  owlv2b_plate: {k + 1}/{len(todo)}")


def _load_preds(p: Path) -> dict:
    out = {}
    if p.exists():
        for l in open(p, encoding="utf-8"):
            if l.strip():
                out.update(json.loads(l))
    return out


def st_fill():
    recs = json.loads((WORK / "records_dedup.json").read_text())
    P = WORK / "preds"
    P.mkdir(exist_ok=True)
    train = [r for r in recs if r["split"] == "train" and r["fimg"]]
    v1_imgs = sorted({r["fimg"] for r in train if r["fill_v1"]})
    new_imgs = sorted({r["fimg"] for r in train if r["fill_new"]})
    lamp_imgs = sorted({r["fimg"] for r in train if "lamp" in r["fill_new"]})
    coco80 = set(COCO_NAME.values()) | PREFILTER
    # cat mining: our COCO train images (cat exhaustive, no cat box)
    cat_imgs = sorted({r["fimg"] for r in train if r["source"] == "coco2017" and "cat" in r["exh"]
                       and not any(int(l.split()[0]) == N2I["cat"] for l in r["labels"])})
    _predict_ultra(BASELINE_A, v1_imgs, P / "baselineA.jsonl", lambda x: True, 0.1)
    _predict_ultra(YOLO11X, new_imgs, P / "yolo11x.jsonl", lambda x: x[5] in coco80, 0.05)
    _predict_ultra(YOLOE, lamp_imgs, P / "yoloe_lamp.jsonl", lambda x: True, 0.05, yoloe_names=["lamp"])
    y = _load_preds(P / "yolo11x.jsonl")
    plate_imgs = sorted({r["fimg"] for r in train if "plate" in r["fill_new"]})
    passed = [p for p in plate_imgs if y.get(p) and any(x[0] != "_size" and x[5] in PREFILTER and x[4] >= PREFILTER_CONF for x in y[p])]
    log(f"fill: plate pre-filter keeps {len(passed)} of {len(plate_imgs)} images")
    _predict_owl(passed, P / "owlv2b_plate.jsonl")
    _predict_ultra(V2P_BEST, cat_imgs, P / "v2p_cat.jsonl", lambda x: x[5] == "cat", 0.25)
    mark("fill", {"v1_fill_images": len(v1_imgs), "new_fill_images": len(new_imgs), "lamp_images": len(lamp_imgs),
                  "plate_images": len(plate_imgs), "plate_prefilter_kept": len(passed), "cat_mining_images": len(cat_imgs)})


# ==== stage: write ================================================================================
def merge_fill(r, preds, pcfg, floor, st):
    """returns pseudo lines for one train record (B2 rules: conf floors, same-class / cross-class
    suppression vs real boxes, duplicate suppression)."""
    size = None
    cand = []                                   # (cls_id, xyxy, conf)
    exh = set(r["exh"])
    v1_names = NAMES47[:NC_V1]
    if r["fill_v1"]:
        b = preds["baselineA"].get(r["fimg"])
        if b:
            for x in b:
                if x[0] == "_size":
                    size = x[1:]
                    continue
                n = x[5]
                if n in v1_names and n not in exh and x[4] >= max(pcfg["conf"], floor.get(n, 0)):
                    cand.append((N2I[n], x[:4], x[4]))
    for cls in r["fill_new"]:
        t, cf = TEACHER[cls]
        src = {"yolo11x": "yolo11x", "owlv2b": "owlv2b_plate", "yoloe11l": "yoloe_lamp"}[t]
        b = preds[src].get(r["fimg"])
        if not b:
            continue
        name = COCO_NAME.get(cls, cls) if t == "yolo11x" else cls
        for x in b:
            if x[0] == "_size":
                size = size or x[1:]
                continue
            if x[5] == name and x[4] >= cf:
                cand.append((N2I[cls], x[:4], x[4]))
    if not cand:
        return []
    if size is None:
        for k in ("baselineA", "yolo11x", "yoloe_lamp", "owlv2b_plate"):
            sz = [x for x in (preds[k].get(r["fimg"]) or []) if x[0] == "_size"]
            if sz:
                size = sz[0][1:]
                break
    W, H = size
    real = to_xyxy(r["labels"], W, H)
    rb = np.array([b for _, b in real]).reshape(-1, 4)
    rc = np.array([c for c, _ in real], int)
    kept = []
    for c, b, p in sorted(cand, key=lambda t: -t[2]):
        bb = np.array([b])
        if len(rb):
            iou = box_iou(bb, rb)[0]
            if ((rc == c) & (iou >= pcfg["iou_suppress"])).any():
                st["drop_same_class_real"] += 1
                continue
            if ((rc != c) & (iou >= pcfg["cross_class_iou"])).any():
                st["drop_cross_class_real"] += 1
                continue
        if any(k == c and box_iou(bb, np.array([kb]))[0, 0] >= pcfg["iou_suppress"] for k, kb, _ in kept):
            st["drop_dup"] += 1
            continue
        kept.append((c, b, p))
    out = []
    for c, (x1, y1, x2, y2), _ in kept:
        l = yline(c, x1, y1, x2, y2, W, H)
        if l:
            out.append(l)
            st[f"pseudo_{NAMES47[c]}"] += 1
    return out


def st_write():
    from pipeline.common import pipeline_config
    recs = json.loads((WORK / "records_dedup.json").read_text())
    P = WORK / "preds"
    preds = {k: _load_preds(P / f"{k}.jsonl") for k in ("baselineA", "yolo11x", "yoloe_lamp", "owlv2b_plate", "v2p_cat")}
    pcfg = pipeline_config()["pseudo_label"]
    floor = dict(pcfg.get("per_class_conf") or {})
    st = Counter()
    cat_neg = {p for p, b in preds["v2p_cat"].items() if b and any(x[0] != "_size" and x[4] >= 0.25 for x in b)}
    for r in recs:
        r["n_real"] = len(r["labels"])
        r["pseudo"] = []
        if r["source"] in NO_FILL and r["fill_new"]:
            r["fill_new"] = [c for c in r["fill_new"] if c not in NO_FILL[r["source"]]]
            r["notes"].append("no fill: " + ",".join(sorted(NO_FILL[r["source"]])) + " (not piloted on this domain)")
        if r["split"] == "train" and r["fimg"] and (r["fill_v1"] or r["fill_new"]):
            r["pseudo"] = merge_fill(r, preds, pcfg, floor, st)
        if r["fimg"] in cat_neg:
            r["repeat"] = 2
            r["notes"].append("cat hard negative (v2p cat >= 0.25), repeated x2")
            st["cat_hard_negatives_mined"] += 1
    if OUT.exists():
        shutil.rmtree(OUT)
    lists, man = defaultdict(list), defaultdict(list)
    inst = defaultdict(Counter)
    for r in recs:
        stem = Path(r["img_rel"]).stem
        lbl_rel = "labels" + str(Path(r["img_rel"]).parent)[len("images"):].replace("\\", "/") + f"/{stem}.txt"
        lab = r["labels"] + r["pseudo"]
        write_lf(OUT / lbl_rel, "\n".join(lab) + ("\n" if lab else ""))
        if r["src"]:
            dst = OUT / r["img_rel"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(r["src"], dst)
            except OSError:
                shutil.copy2(r["src"], dst)
        for _ in range(r["repeat"]):
            lists[r["split"]].append("./" + r["img_rel"])
        for l in lab:
            inst[int(l.split()[0])][r["split"]] += 1
        man[r["split"]].append({"image_id": r["iid"], "source": r["source"], "split": r["split"], "image": r["img_rel"],
                                "exhaustive_classes": "|".join(r["exh"]), "filled_classes":
                                "|".join(sorted(set((["v1_B2"] if r["fill_v1"] and r["pseudo"] else []) + r["fill_new"]))),
                                "n_boxes": len(lab), "n_pseudo": len(r["pseudo"]) + r.get("v2p_pseudo", 0),
                                "group_id": r["group"], "repeat": r["repeat"], "notes": "; ".join(r["notes"])})
    (OUT / "manifests_v2").mkdir(parents=True, exist_ok=True)
    for sp, L in lists.items():
        write_lf(OUT / f"list_{sp}.txt", "\n".join(L) + "\n")
        with open(OUT / "manifests_v2" / f"{sp}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(man[sp][0]))
            w.writeheader()
            w.writerows(man[sp])
    names_y = [f"  {i}: {n}" for i, n in enumerate(NAMES47)]
    write_lf(OUT / "data_v2.yaml", "\n".join(["# detector v2 final (D63/D64), 47 classes. Paths relative to the dataset root.",
                                              "train: list_train.txt", "val: list_val.txt", "test: list_test.txt", "names:"] + names_y) + "\n")
    for sp in LOCKED + ("val_banknote_real",):
        write_lf(OUT / f"data_v2_{sp}.yaml", "\n".join(
            [f"# {'locked eval split' if sp in LOCKED else 'dev set (never trained on)'} {sp} (D64)",
             "train: list_train.txt", f"val: list_{sp}.txt", "names:"] + names_y) + "\n")
    lock = {"created": "2026-10-12", "note": "D64: locked v2 eval splits; never train on them, final eval only",
            "splits": {sp: sorted(m["image_id"] for m in man[sp]) for sp in LOCKED}}
    write_lf(OUT / "manifests_v2" / "LOCK_v2.json", json.dumps(lock, indent=1))
    rep = {"images": {sp: dict(Counter(m["source"] for m in man[sp])) for sp in SPLITS},
           "list_lines": {sp: len(L) for sp, L in lists.items()},
           "instances": {NAMES47[c]: dict(inst[c]) for c in range(len(NAMES47))},
           "fill": dict(st), "stages": {s: json.loads((WORK / f"{s}.done").read_text()) for s in
                                        ("fetch", "hiertext", "plan", "dedup", "fill") if done(s)}}
    for extra in ("vidvip_report.json",):
        if (WORK / extra).exists():
            rep["vidvip"] = json.loads((WORK / extra).read_text())
    bnr = P2B / "banknote_real/report.json"
    if bnr.exists():
        rep["banknote_real"] = json.loads(bnr.read_text())
    Path("reports/data").mkdir(parents=True, exist_ok=True)
    Path("reports/data/v2_build.json").write_text(json.dumps(rep, indent=1))
    write_md(rep)
    mark("write", {"overlay": str(OUT)})
    log("write: overlay + reports/data/v2_build.md written")


def write_md(r):
    f = lambda x: f"{x:,}"
    sp = [s for s in SPLITS if r["images"].get(s)]
    srcs = sorted({s for d in r["images"].values() for s in d})
    L = ["# Detector v2 data build (D64) - result", "",
         "Generated by `python -m tools.build_v2 write`. Overlay: `C:\\AWPS_cache\\phase2b\\v2_overlay\\` "
         "(not in git). Laptop only, 0 CU.", "", "## Images per split x source", "",
         "| source | " + " | ".join(sp) + " |", "|---|" + "---:|" * len(sp)]
    for s in srcs:
        L.append(f"| {s} | " + " | ".join(f(r['images'][x].get(s, 0)) for x in sp) + " |")
    L.append("| **total** | " + " | ".join(f"**{f(sum(r['images'][x].values()))}**" for x in sp) + " |")
    L += ["", f"Train list lines (cat hard negatives x2): {f(r['list_lines'].get('train', 0))}", "",
          "## Boxes per class (train = real + pseudo)", "", "| id | class | " + " | ".join(sp) + " |",
          "|---|---|" + "---:|" * len(sp)]
    for i, n in enumerate(NAMES47):
        L.append(f"| {i} | {n} | " + " | ".join(f(r['instances'][n].get(x, 0)) for x in sp) + " |")
    L += ["", "## Teacher fill (train)", "", ", ".join(f"{k} {f(v)}" for k, v in sorted(r["fill"].items())), "",
          "## Stages", ""] + [f"- **{k}**: {json.dumps(v)}" for k, v in r["stages"].items()]
    if "vidvip" in r:
        L.append("- **vidvip**: " + json.dumps({k: v for k, v in r["vidvip"].items() if not k.startswith("src_")}))
    if "banknote_real" in r:
        L.append("- **banknote_real**: " + json.dumps(r["banknote_real"]))
    Path("reports/data/v2_build.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# ==== driver ======================================================================================
def st_vidvip():
    from tools.v2b_vidvip import run
    recs = run()
    mark("vidvip", {"images": len(recs)})


def st_banknote():
    from tools.banknote_real import main as bn
    bn(["--out", str(P2B / "banknote_real")])
    mark("banknote", json.loads((P2B / "banknote_real/report.json").read_text()))


STAGES = {"fetch": st_fetch, "hiertext": st_hiertext, "vidvip": st_vidvip, "banknote": st_banknote,
          "plan": st_plan, "dedup": st_dedup, "fill": st_fill, "write": st_write}


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    WORK.mkdir(parents=True, exist_ok=True)
    for m in ("DONE", "FAILED"):
        (WORK / m).unlink(missing_ok=True)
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
            (WORK / "DONE").write_text("ok\n")
    except BaseException:  # noqa: BLE001
        tb = traceback.format_exc()
        log("FAILED\n" + tb)
        (WORK / "FAILED").write_text(tb)
        raise


if __name__ == "__main__":
    main()
