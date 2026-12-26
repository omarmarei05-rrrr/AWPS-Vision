"""Pseudo-label missing classes on TRAIN images with stronger teachers.

    python -m pipeline.pseudo_label --limit 50 --device cpu      # CPU test + timing
    python -m pipeline.pseudo_label --device 0 --batch 16 --pilot --examples 10   # L4 pilot (D45)
    python -m pipeline.pseudo_label --device 0 --batch 16        # full run (Colab L4, approved)

Why: most sources do not label every AWPS class (Open Images, Roboflow, RDD...). Unlabeled
doors / poles / people in those images would teach the model "this is background".

Rules
  * only rows with split == train (after pipeline/split.py); val/test/test_T2 are refused
  * B2 (fill): for each image only classes NOT in its exhaustive_classes are filled, and never
    a crowd-blocked class of a `crowd_no_fill` source (D46)
  * B1 (relabel, D45): on images of the reject strata kept by D44 (pseudo_label.relabel.strata)
    the stratum class is replaced: a real box is kept if the stratum's teacher has a same-class
    box with IoU >= keep_iou at conf >= keep_conf, else dropped; teacher boxes >= add_conf that
    match no kept real box are added. A teacher never relabels its own training source.
  * teachers (config/pipeline.yaml -> pseudo_label.teachers):
      coco  yolo26x.pt             -> COCO names, mapped with class_mapping/coco2017.yaml
      o365  yolo26x-objv1-150.pt   -> Objects365 names, mapped with objects365_v2.yaml
      yoloe yoloe-26x-seg.pt       -> open-vocabulary text prompts (pseudo_label.yoloe_prompts)
    a teacher is only run on an image if it can produce at least one needed class
  * a pseudo box is dropped if it overlaps a real box of the same class (IoU >= iou_suppress)
    or a real box of another class (IoU >= cross_class_iou); overlapping pseudo boxes of the same
    class from different teachers keep the most confident
  * each teacher runs in its own subprocess and writes work_dir/pseudo/raw_<teacher>.csv, which
    doubles as a checkpoint (an interrupted run resumes with the missing teachers only)
  * --pilot (D45): seeded sample (per stratum + fill images), report + example images only; it
    writes no label files and never touches the manifest
  * with PSEUDO_MIRROR_DIR set (Drive), the run ends with a DONE (summary) or FAILED (traceback)
    marker there, next to the report, examples and log
Outputs: work_dir/pseudo/labels/<image_id>.txt (pseudo boxes only), work_dir/pseudo/real_kept/
<image_id>.txt (real boxes left after B1 drops, B1 images only), work_dir/pseudo/boxes.csv,
report.json/.md, manifest has_pseudo_labels, logs/pseudo_label_timing.json.
The real labels are never modified; build.py merges both for train only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import time
import traceback
from collections import defaultdict
from pathlib import Path

from awps_od.utils.classes import name_to_id, names
from awps_od.utils.config import path
from pipeline.common import (
    MANIFEST_COLUMNS, Box, harmonized_dir, pipeline_config, read_csv, read_yolo, setup_logging,
    split_list, write_csv, write_yolo,
)
from pipeline.harmonize import Mapping, iou
from pipeline.validate import image_path

log = setup_logging("pseudo_label")


def pseudo_dir() -> Path:
    return path("work_dir") / "pseudo"


class Teacher:
    def __init__(self, key: str, spec: dict, pcfg: dict, weights_dir: Path, device: str):
        from ultralytics import YOLO, YOLOE

        self.key = key
        self.imgsz = spec.get("imgsz", 640)
        w = weights_dir / spec["weights"]
        if not w.exists():  # download into the teacher cache, never into the project folder
            import os

            from ultralytics.utils.downloads import attempt_download_asset
            weights_dir.mkdir(parents=True, exist_ok=True)
            cwd = os.getcwd()
            try:
                os.chdir(weights_dir)
                attempt_download_asset(spec["weights"])
            finally:
                os.chdir(cwd)
        weights = str(w)
        n2i = name_to_id()
        if key == "yoloe":
            self.model = YOLOE(weights)
            prompts, self.to_awps = [], {}
            for awps, texts in pcfg["yoloe_prompts"].items():
                for t in texts:
                    self.to_awps[len(prompts)] = n2i[awps]
                    prompts.append(t)
            # set_classes loads the text encoder (mobileclip2_b.ts, 253 MB) from / downloads it
            # into the CURRENT directory: run it inside the teacher weights dir so the cached copy
            # is reused and nothing lands in the project (OneDrive).
            import os
            weights_dir.mkdir(parents=True, exist_ok=True)
            cwd = os.getcwd()
            try:
                os.chdir(weights_dir)
                self.model.set_classes(prompts)
            finally:
                os.chdir(cwd)
        else:
            self.model = YOLO(weights)
            m = Mapping(pcfg["coco_map"] if key == "coco" else pcfg["o365_map"])
            self.to_awps = {i: n2i[m.target(n)] for i, n in self.model.names.items()
                            if m.target(n) is not None}
        self.covers = set(self.to_awps.values())
        self.device = device
        self.seconds = 0.0
        self.images = 0

    def predict(self, files: list[str], conf: float, batch: int):
        """Yields results one by one (never holds a batch: YOLOE-seg results carry masks).
        ultralytics 8.4 runs a list of files as ONE batch and ignores `batch=` (pilot: 200 files
        -> CUDA OOM; laptop torch-CPU crash > 10 files), so files go in `batch`-sized lists.
        Only time spent inside the model/generator is counted."""
        for s in range(0, len(files), max(1, batch)):
            part = files[s:s + max(1, batch)]
            gen = self.model.predict(part, imgsz=self.imgsz, conf=conf, device=self.device,
                                     batch=len(part), verbose=False, stream=True,
                                     retina_masks=False)
            while True:
                t0 = time.perf_counter()
                try:
                    r = next(gen)
                except StopIteration:
                    self.seconds += time.perf_counter() - t0
                    break
                self.seconds += time.perf_counter() - t0
                self.images += 1
                yield r


RAW_COLS = ["image_id", "cls", "conf", "cx", "cy", "w", "h"]


def relabel_strata(pcfg: dict) -> list[dict]:
    """D45 strata, validated: known class/teacher, add_conf >= keep_conf, and no teacher
    relabels a source it was trained on."""
    rcfg, n2i = pcfg["relabel"], name_to_id()
    out = []
    for s in rcfg["strata"]:
        c, src, tk = s["class"], s["source"], s["teacher"]
        if c not in n2i or tk not in pcfg["teachers"]:
            raise ValueError(f"relabel stratum {s}: unknown class or teacher")
        if src in pcfg["teacher_sources"][tk]:
            raise ValueError(f"relabel stratum {c}/{src}: teacher {tk} was trained on {src}")
        if rcfg["add_conf"][c] < rcfg["keep_conf"]:
            raise ValueError(f"relabel add_conf[{c}] < keep_conf")
        out.append({"cls": n2i[c], "source": src, "teacher": tk, "key": f"{c}/{src}"})
    return out


def merge_config(pcfg: dict) -> dict:
    n2i, rcfg = name_to_id(), pcfg["relabel"]
    return {"keep_iou": rcfg["keep_iou"], "keep_conf": rcfg["keep_conf"],
            "add_conf": {n2i[k]: v for k, v in rcfg["add_conf"].items()},
            "iou_suppress": pcfg["iou_suppress"], "cross_class_iou": pcfg["cross_class_iou"],
            "per_class_conf": {n2i[k]: v for k, v in pcfg.get("per_class_conf", {}).items()},
            "fill_conf": {k: t.get("conf", pcfg["conf"]) for k, t in pcfg["teachers"].items()}}


def merge_image(real: list[Box], preds: list[tuple[Box, str]], strata: dict[int, str], c: dict):
    """One image. strata: stratum class -> its teacher (B1); every other class is B2 fill.
    Returns (kept_real, dropped_real, added [(box, teacher, 'b1'|'b2')], suppressed, cross)."""
    kept, dropped = [], []
    for q in real:
        tk = strata.get(q.cls)
        if tk is None or any(t == tk and b.cls == q.cls and b.conf >= c["keep_conf"]
                             and iou(q, b) >= c["keep_iou"] for b, t in preds):
            kept.append(q)
        else:
            dropped.append(q)
    cands = []
    for b, t in preds:
        if b.cls in strata:
            if t == strata[b.cls] and b.conf >= c["add_conf"][b.cls]:
                cands.append((b, t, "b1"))
        elif b.conf >= max(c["fill_conf"][t], c["per_class_conf"].get(b.cls, 0.0)):
            cands.append((b, t, "b2"))
    added, suppressed, cross = [], 0, 0
    for b, t, m in sorted(cands, key=lambda x: -x[0].conf):
        same_real = c["keep_iou"] if m == "b1" else c["iou_suppress"]
        if any(q.cls == b.cls and iou(q, b) >= same_real for q in kept) or \
           any(a.cls == b.cls and iou(a, b) >= c["iou_suppress"] for a, _, _ in added):
            suppressed += 1
        elif any(q.cls != b.cls and iou(q, b) >= c["cross_class_iou"] for q in kept):
            cross += 1
        else:
            added.append((b, t, m))
    return kept, dropped, added, suppressed, cross


def train_image(r: dict) -> Path:
    """Raw cache image if present (CPU build runtime), else the built dataset copy (the GPU
    runtime only has the processed dataset unzipped from Drive)."""
    p = image_path(r)
    if p.exists():
        return p
    built = path("processed_dir") / "images" / "train"
    hits = list(built.glob(f"{r['image_id']}.*"))
    if not hits:
        raise FileNotFoundError(f"{r['image_id']}: not in raw cache nor in {built}")
    return hits[0]


def real_labels(r: dict) -> list[Box]:
    h = harmonized_dir() / "labels" / f"{r['image_id']}.txt"
    if h.exists():
        return read_yolo(h)
    return read_yolo(path("processed_dir") / "labels_real" / "train" / f"{r['image_id']}.txt")


def mirror_dir() -> Path | None:
    """PSEUDO_MIRROR_DIR (e.g. on Drive): finished teachers' raw outputs are copied there and
    restored from there, so a Colab disconnect only loses the teacher that was running."""
    import os
    d = os.environ.get("PSEUDO_MIRROR_DIR", "")
    return Path(d) if d else None


def load_train(limit: int) -> tuple[list[dict], list[dict]]:
    rows = read_csv(path("manifests_dir") / "all.csv")
    train = [r for r in rows if r["split"] == "train" and r["status"] == "ok"]
    if not train:
        raise SystemExit("no train rows - run pipeline/split.py first")
    train = train[:limit] if limit else train
    assert all(r["split"] == "train" for r in train), "pseudo-labels are train-only"
    return rows, train


def needed_classes(train: list[dict], pcfg: dict) -> dict[str, set[int]]:
    """Classes B2 may fill per image: not exhaustive. D46: on `crowd_no_fill` sources a class of
    the source's fixed exhaustive list is never filled - it is non-exhaustive there only because
    an iscrowd region was dropped (convert_coco), and the source labels it fully elsewhere."""
    n2i, all_ids = name_to_id(), set(range(len(names())))
    no_fill = {}
    for src in pcfg.get("crowd_no_fill", []):
        m = Mapping(src)
        no_fill[src] = {n2i[c] for c in m.fixed - m.never}
    return {r["image_id"]: all_ids - {n2i[c] for c in split_list(r["exhaustive_classes"])}
            - no_fill.get(r["source"], set()) for r in train}


def make_plan(train: list[dict], pcfg: dict, a) -> dict:
    """Which train images to process and which of them are B1 stratum images (an image is in a
    stratum if its source matches and it has >= 1 real box of the class, as in D44)."""
    strata = relabel_strata(pcfg)
    of: dict[str, list] = {}
    members: dict[str, list[str]] = {s["key"]: [] for s in strata}
    for r in train:
        mine = [s for s in strata if s["source"] == r["source"]]
        if not mine:
            continue
        classes = {b.cls for b in real_labels(r)}
        hit = [s for s in mine if s["cls"] in classes]
        if hit:
            of[r["image_id"]] = [[s["cls"], s["teacher"], s["key"]] for s in hit]
            for s in hit:
                members[s["key"]].append(r["image_id"])
    ids = [r["image_id"] for r in train]
    sel = f"limit{a.limit}" if a.limit else "all"
    if a.pilot:
        rng, chosen = random.Random(a.seed), []
        for k in members:
            pool = sorted(set(members[k]) - set(chosen))
            chosen += rng.sample(pool, min(a.pilot_per_stratum, len(pool)))
        rest = sorted(set(ids) - set(of))
        chosen += rng.sample(rest, min(a.pilot_fill, len(rest)))
        ids = sorted(chosen)
        sel = f"pilot{a.pilot_per_stratum}x{a.pilot_fill}s{a.seed}"
    fp = hashlib.sha1(json.dumps([pcfg["relabel"], pcfg["teachers"], pcfg["yoloe_prompts"],
                                  pcfg.get("crowd_no_fill", [])],
                                 sort_keys=True).encode()).hexdigest()[:8]
    keep = set(ids)
    return {"tag": f"{sel}-{fp}", "pilot": bool(a.pilot), "images": ids,
            "strata": {i: v for i, v in of.items() if i in keep},
            "stratum_sizes": {k: len(v) for k, v in members.items()}}


def run_teacher(key: str, a) -> None:
    """Child process: one teacher over the planned train images -> raw_<key>.csv + timing.
    Stores B2 classes at the teacher conf and its B1 stratum classes down to keep_conf."""
    pcfg = pipeline_config()["pseudo_label"]
    spec = pcfg["teachers"][key]
    plan = json.loads((pseudo_dir() / "plan.json").read_text())
    _, train = load_train(0)
    wanted = set(plan["images"])
    train = [r for r in train if r["image_id"] in wanted]
    need = needed_classes(train, pcfg)
    stratum_cls = {i: {c for c, _, _ in v} for i, v in plan["strata"].items()}
    relabel = {i: {c for c, tk, _ in v if tk == key} for i, v in plan["strata"].items()}
    t = Teacher(key, spec, pcfg, path("teacher_dir") / "weights", a.device)
    fill = {i: need[i] - stratum_cls.get(i, set()) for i in need}
    missing = set().union(*relabel.values()) - t.covers if relabel else set()
    if missing:
        raise SystemExit(f"teacher {key} cannot produce its relabel classes {missing}")
    todo = [r for r in train if (fill[r["image_id"]] & t.covers) or relabel.get(r["image_id"])]
    log.info("teacher %s: %d images need it (%d B1)", key, len(todo),
             sum(bool(relabel.get(r["image_id"])) for r in todo))
    spec_conf = spec.get("conf", pcfg["conf"])
    keep_conf = pcfg["relabel"]["keep_conf"]
    conf = min(spec_conf, keep_conf) if any(relabel.values()) else spec_conf
    out = []
    for r, res in zip(todo, t.predict([str(train_image(r)) for r in todo], conf, a.batch)):
        if res.boxes is None:
            continue
        iid = r["image_id"]
        for (cx, cy, w, h), c, p in zip(res.boxes.xywhn.tolist(), res.boxes.cls.tolist(),
                                        res.boxes.conf.tolist()):
            awps = t.to_awps.get(int(c))
            if (awps in fill[iid] and p >= spec_conf) or \
               (awps in relabel.get(iid, ()) and p >= keep_conf):
                out.append({"image_id": iid, "cls": awps, "conf": f"{p:.4f}",
                            "cx": f"{cx:.6f}", "cy": f"{cy:.6f}", "w": f"{w:.6f}", "h": f"{h:.6f}"})
    pseudo_dir().mkdir(parents=True, exist_ok=True)
    write_csv(pseudo_dir() / f"raw_{key}.csv", out, RAW_COLS)
    (pseudo_dir() / f"timing_{key}.json").write_text(json.dumps(
        {"images": t.images, "seconds": round(t.seconds, 2), "conf": conf, "tag": plan["tag"],
         "sec_per_image": round(t.seconds / max(1, t.images), 3), "raw_boxes": len(out)}))


COLORS = {"kept": (0, 200, 0), "dropped": (230, 0, 0), "b1": (30, 110, 255), "b2": (255, 150, 0)}


def draw_example(img: Path, dest: Path, title: str, kept, dropped, added) -> None:
    """kept real = green, dropped real = red, B1 teacher = blue, B2 fill = orange."""
    from PIL import Image, ImageDraw

    im = Image.open(img).convert("RGB")
    im.thumbnail((960, 960))
    W, H = im.size
    d = ImageDraw.Draw(im)
    items = [(b, "kept", "") for b in kept] + [(b, "dropped", "") for b in dropped] + \
            [(b, m, f" {b.conf:.2f} {t}") for b, t, m in added]
    for b, kind, extra in items:
        x1, y1 = (b.cx - b.w / 2) * W, (b.cy - b.h / 2) * H
        d.rectangle([x1, y1, (b.cx + b.w / 2) * W, (b.cy + b.h / 2) * H],
                    outline=COLORS[kind], width=3 if kind == "dropped" else 2)
        d.text((x1 + 3, y1 + 2), f"{names()[b.cls]}{extra}", fill=COLORS[kind])
    d.rectangle([0, 0, W, 30], fill=(0, 0, 0))
    d.text((4, 2), title, fill=(255, 255, 255))
    d.text((4, 16), "green kept, red dropped, blue B1, orange B2", fill=(255, 255, 255))
    dest.parent.mkdir(parents=True, exist_ok=True)
    im.save(dest, quality=88)


def report_md(rep: dict) -> str:
    lines = [f"# Pseudo-label report ({rep['tag']})", "",
             f"images {rep['images']}, pseudo boxes added {rep['added']}, suppressed "
             f"{rep['suppressed']}, cross-class dropped {rep['cross_class']}", "",
             "## B1 relabel per stratum", "",
             "| stratum | teacher | images | real boxes | kept | dropped | % dropped | added | "
             "images left empty | flag |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k, s in rep["b1"].items():
        lines.append(f"| {k} | {s['teacher']} | {s['images']} | {s['real']} | {s['kept']} | "
                     f"{s['dropped']} | {s['pct_dropped']} | {s['added']} | {s['emptied']} | "
                     f"{'**> ' + str(rep['flag_drop_pct']) + '%**' if s['flag'] else ''} |")
    lines += ["", "## B2 fill: added boxes per class x teacher x image source", "",
              "| class | teacher | source | boxes | mean conf |", "|---|---|---|---|---|"]
    for k, v in sorted(rep["b2"].items(), key=lambda x: -x[1]["n"]):
        c, t, src = k.split("|")
        lines.append(f"| {c} | {t} | {src} | {v['n']} | {v['mean_conf']} |")
    return "\n".join(lines) + "\n"


def merge_all(rows: list[dict], train: list[dict], plan: dict, pcfg: dict, keys: list[str],
              a) -> dict:
    c = merge_config(pcfg)
    wanted = set(plan["images"])
    pseudo: dict[str, list[tuple[Box, str]]] = defaultdict(list)
    for key in keys:
        for p in read_csv(pseudo_dir() / f"raw_{key}.csv"):
            if p["image_id"] in wanted:
                pseudo[p["image_id"]].append((Box(int(p["cls"]), float(p["cx"]), float(p["cy"]),
                                                  float(p["w"]), float(p["h"]), True,
                                                  float(p["conf"])), key))
    pilot = plan["pilot"]
    out_dir, kept_dir = pseudo_dir() / "labels", pseudo_dir() / "real_kept"
    if not pilot:   # a full run replaces every earlier output (pilot outputs included)
        for d in (out_dir, kept_dir):
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True)
    by_id = {r["image_id"]: r for r in rows}
    b1 = {s["key"]: {"teacher": s["teacher"], "images": 0, "real": 0, "kept": 0, "dropped": 0,
                     "added": 0, "emptied": 0} for s in relabel_strata(pcfg)}
    b2: dict[str, list[float]] = defaultdict(list)
    csv_rows, suppressed, cross_n, examples = [], 0, 0, []
    need = needed_classes(train, pcfg)
    for r in (r for r in train if r["image_id"] in wanted):
        iid = r["image_id"]
        st = plan["strata"].get(iid, [])
        strata = {cl: tk for cl, tk, _ in st}
        real = real_labels(r)
        kept, dropped, added, sup, cross = merge_image(real, pseudo.get(iid, []), strata, c)
        suppressed, cross_n = suppressed + sup, cross_n + cross
        for cl, _, key in st:
            s = b1[key]
            s["images"] += 1
            s["real"] += sum(q.cls == cl for q in real)
            s["kept"] += sum(q.cls == cl for q in kept)
            s["dropped"] += sum(q.cls == cl for q in dropped)
            s["added"] += sum(b.cls == cl and m == "b1" for b, _, m in added)
            s["emptied"] += not kept and not added   # now a background image (D19 cap)
        for b, tk, m in added:
            if m == "b2":   # D46 guard: B2 only fills classes needed_classes allows
                if b.cls not in need[iid]:
                    raise RuntimeError(f"{iid}: B2 {names()[b.cls]} ({tk}) on a class that "
                                       f"must not be filled for this image")
                b2[f"{names()[b.cls]}|{tk}|{r['source']}"].append(b.conf)
            csv_rows.append({"image_id": iid, "source": r["source"], "class": names()[b.cls],
                             "conf": f"{b.conf:.3f}", "teacher": tk, "mode": m, "cx": f"{b.cx:.6f}", "cy": f"{b.cy:.6f}",
                             "w": f"{b.w:.6f}", "h": f"{b.h:.6f}"})
        examples.append((r, [k for _, _, k in st], kept, dropped, added))
        if pilot:
            continue
        write_yolo(out_dir / f"{iid}.txt", [b for b, _, _ in added])
        if dropped:
            write_yolo(kept_dir / f"{iid}.txt", kept)
        by_id[iid]["has_pseudo_labels"] = int(bool(added))
    flag = pcfg["relabel"]["flag_drop_pct"]
    for s in b1.values():
        s["pct_dropped"] = round(100 * s["dropped"] / s["real"], 1) if s["real"] else 0.0
        s["flag"] = s["pct_dropped"] > flag
    rep = {"tag": plan["tag"], "pilot": pilot, "images": len(wanted), "added": len(csv_rows),
           "suppressed": suppressed, "cross_class": cross_n, "flag_drop_pct": flag,
           "stratum_sizes_in_train": plan["stratum_sizes"], "b1": b1,
           "b2": {k: {"n": len(v), "mean_conf": round(sum(v) / len(v), 3)} for k, v in b2.items()}}
    write_csv(pseudo_dir() / "boxes.csv", csv_rows,
              ["image_id", "source", "class", "conf", "teacher", "mode", "cx", "cy", "w", "h"])
    (pseudo_dir() / "report.json").write_text(json.dumps(rep, indent=2))
    (pseudo_dir() / "report.md").write_text(report_md(rep), encoding="utf-8")
    if not pilot:
        write_csv(path("manifests_dir") / "all.csv", rows, MANIFEST_COLUMNS)
    if a.examples:
        pick_examples(examples, a)
    return rep


def pick_examples(examples: list, a) -> None:
    """Seeded: one changed image per stratum, the rest from B2 images with added boxes."""
    rng, ex_dir = random.Random(a.seed), pseudo_dir() / "examples"
    shutil.rmtree(ex_dir, ignore_errors=True)
    chosen, seen = [], set()
    by_key: dict[str, list] = defaultdict(list)
    fill = []
    for e in examples:
        r, keys, kept, dropped, added = e
        if keys and (dropped or any(m == "b1" for _, _, m in added)):
            for k in keys:
                by_key[k].append(e)
        elif not keys and added:
            fill.append(e)
    for k in sorted(by_key):
        pool = [e for e in by_key[k] if e[0]["image_id"] not in seen]
        if pool and len(chosen) < a.examples:
            e = rng.choice(sorted(pool, key=lambda e: e[0]["image_id"]))
            chosen.append((k, e))
            seen.add(e[0]["image_id"])
    fill.sort(key=lambda e: e[0]["image_id"])
    for e in rng.sample(fill, min(len(fill), a.examples - len(chosen))):
        chosen.append(("b2 fill", e))
    for n, (title, (r, _, kept, dropped, added)) in enumerate(chosen, 1):
        draw_example(train_image(r), ex_dir / f"{n:02d}_{title.replace('/', '_').replace(' ', '_')}.jpg",
                     f"{title} | {r['image_id']}", kept, dropped, added)
    log.info("wrote %d example images to %s", len(chosen), ex_dir)


def write_marker(mirror: Path | None, name: str, body: str) -> None:
    if mirror:
        mirror.mkdir(parents=True, exist_ok=True)
        (mirror / name).write_text(body, encoding="utf-8")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--limit", type=int, default=0, help="process only N train images (test)")
    ap.add_argument("--pilot", action="store_true", help="D45 pilot: seeded sample, report only")
    ap.add_argument("--pilot-per-stratum", type=int, default=25)
    ap.add_argument("--pilot-fill", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--examples", type=int, default=0, help="draw N example images (<= 10)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--teachers", nargs="*", help="subset of teacher keys (default: all)")
    ap.add_argument("--redo", action="store_true", help="re-run teachers whose raw csv exists")
    ap.add_argument("--run-teacher", help=argparse.SUPPRESS)   # internal: child process mode
    a = ap.parse_args(argv)
    if a.examples > 10:
        raise SystemExit("--examples: at most 10 (CLAUDE.md rule 3)")
    from pipeline.review_gate import require_review_approval, require_full_b_approval

    require_review_approval("Pseudo-labelling (section B)")
    if a.run_teacher:
        return run_teacher(a.run_teacher, a)
    if not (a.pilot or a.limit):
        require_full_b_approval()

    mirror = mirror_dir()
    for d in [pseudo_dir()] + ([mirror] if mirror else []):   # no stale report next to a marker
        for f in ("DONE", "FAILED", "report.md", "report.json", "boxes.csv"):
            (d / f).unlink(missing_ok=True)
        shutil.rmtree(d / "examples", ignore_errors=True)
    try:
        rep = run(a, mirror)
    except BaseException:
        write_marker(mirror, "FAILED", traceback.format_exc())
        copy_outputs(mirror)
        raise
    write_marker(mirror, "DONE", json.dumps(
        {"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "tag": rep["tag"],
         "images": rep["images"], "added": rep["added"],
         "flagged_strata": [k for k, s in rep["b1"].items() if s["flag"]]}, indent=2))
    copy_outputs(mirror)


def copy_outputs(mirror: Path | None) -> None:
    if not mirror:
        return
    mirror.mkdir(parents=True, exist_ok=True)
    for f in ("report.md", "report.json", "boxes.csv", "plan.json"):
        if (pseudo_dir() / f).exists():
            shutil.copy2(pseudo_dir() / f, mirror / f)
    if (pseudo_dir() / "examples").exists():
        shutil.copytree(pseudo_dir() / "examples", mirror / "examples", dirs_exist_ok=True)
    for f in ("pseudo_label.log", "pseudo_label_timing.json"):
        if (path("logs_dir") / f).exists():
            shutil.copy2(path("logs_dir") / f, mirror / f)


def run(a, mirror: Path | None) -> dict:
    import subprocess
    import sys

    pcfg = pipeline_config()["pseudo_label"]
    keys = a.teachers or list(pcfg["teachers"])
    rows, train = load_train(a.limit)
    plan = make_plan(train, pcfg, a)
    pseudo_dir().mkdir(parents=True, exist_ok=True)
    (pseudo_dir() / "plan.json").write_text(json.dumps(plan))
    log.info("plan %s: %d images, %d B1 stratum images", plan["tag"], len(plan["images"]),
             len(plan["strata"]))
    # Each teacher runs in its own process: YOLOE segfaulted (exit 139) on the laptop when it
    # ran after the other teachers in the same process, and one-process-per-teacher also makes a
    # long Colab run resumable per teacher (raw_<key>.csv acts as a checkpoint for this plan tag).
    def same_tag(f: Path) -> bool:
        return f.exists() and json.loads(f.read_text()).get("tag") == plan["tag"]

    for key in keys:
        files = [f"raw_{key}.csv", f"timing_{key}.json"]
        if mirror and not a.redo and (mirror / files[0]).exists() and same_tag(mirror / files[1]) \
                and not same_tag(pseudo_dir() / files[1]):
            for f in files:
                shutil.copy2(mirror / f, pseudo_dir() / f)
            log.info("teacher %s: restored raw predictions from %s", key, mirror)
        if (pseudo_dir() / files[0]).exists() and not a.redo and same_tag(pseudo_dir() / files[1]):
            log.info("teacher %s: raw predictions exist, skipping (use --redo)", key)
            continue
        cmd = [sys.executable, "-m", "pipeline.pseudo_label", "--run-teacher", key,
               "--device", a.device, "--batch", str(a.batch)]
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            raise SystemExit(f"teacher {key} failed with exit code {rc}")
        if mirror:
            mirror.mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.copy2(pseudo_dir() / f, mirror / f)

    rep = merge_all(rows, train, plan, pcfg, keys, a)
    timing = {k: json.loads((pseudo_dir() / f"timing_{k}.json").read_text()) for k in keys}
    timing.update({"device": a.device, "batch": a.batch, "tag": plan["tag"],
                   "train_images_processed": len(plan["images"]), "pseudo_boxes": rep["added"],
                   "suppressed": rep["suppressed"], "cross_class": rep["cross_class"]})
    (path("logs_dir") / "pseudo_label_timing.json").write_text(json.dumps(timing, indent=2))
    log.info("pseudo-labels: %s", json.dumps(timing))
    log.info("report:\n%s", report_md(rep))
    return rep


if __name__ == "__main__":
    main()
