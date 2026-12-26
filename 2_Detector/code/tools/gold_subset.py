"""Gold val subset: 300 val images, 3 packs of 100 pre-filled with the dataset labels (D52, D53).

    python -m tools.gold_subset --data-dir C:/AWPS_cache/val_pack \
        --preds reports/eval/preds_B_baselineA_val.npz --out C:/AWPS_cache/gold

Selection (seed 0, deterministic, one image per manifest group_id):
  1. priority classes truck, traffic_sign, pole, car: GOLD_PER_PRIORITY images each, half with a
     real GT box of the class, half "suspect" (Baseline A predicts the class at conf >= 0.35 on an
     image where the class is not exhaustive and no GT overlaps -> maybe unlabelled), sources
     round-robin so no single source dominates;
  2. the rest: random, stratified by source in proportion to val.
Packs A/B/C get the same mix (round-robin over the selection order), then shuffled. Images are
renamed gold_<nnn>.<ext>: reviewers see no source, image id or model prediction.
Pre-fill (D53): the EXISTING dataset labels (val labels = real labels, never predictions) as YOLO
txt (labels/, makesense.ai import) and as labels_<X>_prefill.csv (SCHEMA, origin=dataset).
Reviewers correct wrong boxes and add missing ones (docs/GOLD_REVIEW_GUIDE.md, copied as GUIDE.md).
Sampling weights: selection is stratified by (stratum, source) with stratum = <class>:suspect,
<class>:gt or random, drawn in that order without reusing a group. weight = candidate groups still
available in that (stratum, source) cell / images drawn from it (= 1 / inclusion probability), so
gold estimates can be re-weighted to all of val. Written to the key.
The key (gold id -> image id, source, stratum, weight) stays in reports/gold/ and is NOT sent.
Nothing is sent by this script.
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from awps_od.utils.classes import load_classes, name_to_id
from awps_od.utils.config import path, resolve_path
from evaluation.class_masked_eval import box_iou, load_split, split_flat

PRIORITY = ("truck", "traffic_sign", "pole", "car")
N_TOTAL, GOLD_PER_PRIORITY, SUSPECT_CONF = 300, 50, 0.35
PACKS = ("A", "B", "C")
SCHEMA = ["pack", "gold_id", "image_file", "img_w", "img_h", "box_id", "class_name",
          "x1", "y1", "x2", "y2", "occluded", "truncated", "unsure", "annotator", "notes", "origin"]

GUIDE = Path(__file__).resolve().parents[1] / "docs" / "GOLD_REVIEW_GUIDE.md"


def pick_round_robin(cands: list[dict], n: int, taken: set, rng: random.Random,
                     pools: dict | None = None) -> list[dict]:
    """Round-robin over sources, random within a source. pools[source] receives the number of
    candidate groups still available (not taken) before drawing - for the sampling weights."""
    by_src = defaultdict(list)
    for r in cands:
        by_src[r["source"]].append(r)
    if pools is not None:
        for s, v in by_src.items():
            pools[s] = len({r["_group"] for r in v if r["_group"] not in taken})
    for v in by_src.values():
        rng.shuffle(v)
    out, srcs = [], sorted(by_src)
    while len(out) < n and any(by_src.values()):
        for s in srcs:
            while by_src[s]:
                r = by_src[s].pop()
                if r["_group"] not in taken:
                    out.append(r)
                    taken.add(r["_group"])
                    break
            if len(out) >= n:
                break
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--preds", required=True, help="Baseline A prediction cache (.npz)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    from PIL import Image

    rng = random.Random(a.seed)
    n2i, cls = name_to_id(), load_classes()
    rows = load_split(resolve_path(a.data_dir), "val")
    z = np.load(resolve_path(a.preds), allow_pickle=False)
    pred = split_flat(z["ids"].tolist(), z["boxes"])
    for r in rows:
        r["_group"] = r.get("group_id") or r["image_id"]
        with Image.open(r["_img"]) as im:
            W, H = im.size
        r["_wh"] = (W, H)
        gt = defaultdict(list)
        if r["_lbl"].exists():
            for line in r["_lbl"].read_text().splitlines():
                if line.split():
                    c, cx, cy, w, h = (float(x) for x in line.split()[:5])
                    gt[int(c)].append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
        r["_has"], r["_suspect"] = set(gt), set()
        p = pred.get(r["image_id"], np.zeros((0, 6)))
        for c in {int(x) for x in p[p[:, 4] >= SUSPECT_CONF][:, 5]}:
            if c in r["_exhaustive"]:
                continue
            pc = p[(p[:, 5] == c) & (p[:, 4] >= SUSPECT_CONF)][:, :4]
            g = np.array(gt.get(c, []), float).reshape(-1, 4)
            if len(g) == 0 or (box_iou(pc, g).max(1) < 0.5).any():
                r["_suspect"].add(c)
    taken: set = set()
    sel = []
    pool: dict[tuple[str, str], int] = {}       # (stratum, source) -> available groups

    def draw(stratum: str, cands: list[dict], n: int) -> list[dict]:
        pools: dict[str, int] = {}
        got = pick_round_robin(cands, n, taken, rng, pools)
        for s, v in pools.items():
            # max, not sum: the random fallback draw re-counts the same pool (D54)
            pool[(stratum, s)] = max(pool.get((stratum, s), 0), v)
        for r in got:
            r["_why"] = stratum
        return got

    for name in PRIORITY:
        c = n2i[name]
        half = GOLD_PER_PRIORITY // 2
        got = draw(f"{name}:suspect", [r for r in rows if c in r["_suspect"]], half)
        got += draw(f"{name}:gt", [r for r in rows if c in r["_has"]], GOLD_PER_PRIORITY - len(got))
        sel += got
    rest = [r for r in rows if r["_group"] not in taken]
    share = defaultdict(int)
    for r in rows:
        share[r["source"]] += 1
    need = N_TOTAL - len(sel)
    for s, n in sorted(share.items()):
        k = round(need * n / len(rows))
        sel += draw("random", [r for r in rest if r["source"] == s], k)
    if len(sel) < N_TOTAL:
        sel += draw("random", [r for r in rows if r["_group"] not in taken], N_TOTAL - len(sel))
    sel = sel[:N_TOTAL]
    drawn: dict[tuple[str, str], int] = defaultdict(int)
    for r in sel:
        drawn[(r["_why"], r["source"])] += 1
    out, keyd = resolve_path(a.out), path("reports_dir") / "gold"
    keyd.mkdir(parents=True, exist_ok=True)
    key = []
    packs = {p: [] for p in PACKS}
    for k, r in enumerate(sel):
        packs[PACKS[k % 3]].append(r)
    gid = 0
    for p in PACKS:
        rng.shuffle(packs[p])
        d = out / f"pack_{p}"
        shutil.rmtree(d, ignore_errors=True)
        (d / "images").mkdir(parents=True)
        (d / "labels").mkdir()
        names_txt = "\n".join(c.name for c in cls) + "\n"   # YOLO id order = class id
        (d / "labels.txt").write_text(names_txt, encoding="utf-8")
        (d / "labels" / "labels.txt").write_text(names_txt, encoding="utf-8")
        tmpl = []
        for r in packs[p]:
            gid += 1
            g = f"gold_{gid:03d}"
            f = f"{g}{r['_img'].suffix.lower()}"
            shutil.copy2(r["_img"], d / "images" / f)
            W, H = r["_wh"]
            lines = [x for x in (r["_lbl"].read_text().splitlines() if r["_lbl"].exists() else [])
                     if x.split()]
            (d / "labels" / f"{g}.txt").write_text("".join(x.strip() + "\n" for x in lines))
            base = {"pack": p, "gold_id": g, "image_file": f, "img_w": W, "img_h": H}
            for b, x in enumerate(lines):
                c, cx, cy, w, h = (float(v) for v in x.split()[:5])
                tmpl.append({**base, "box_id": b, "class_name": cls[int(c)].name,
                             "x1": round((cx - w / 2) * W, 1), "y1": round((cy - h / 2) * H, 1),
                             "x2": round((cx + w / 2) * W, 1), "y2": round((cy + h / 2) * H, 1),
                             **{k: "" for k in SCHEMA[11:-1]}, "origin": "dataset"})
            if not lines:
                tmpl.append({**base, **{k: "" for k in SCHEMA[5:-1]}, "class_name": "__none__",
                             "origin": "dataset"})
            k_ = (r["_why"], r["source"])
            key.append({"gold_id": g, "pack": p, "image_id": r["image_id"], "source": r["source"],
                        "why": r["_why"], "group_id": r["_group"], "n_prefill_boxes": len(lines),
                        "stratum_pool": pool[k_], "stratum_drawn": drawn[k_],
                        "weight": round(pool[k_] / drawn[k_], 4)})
        with open(d / f"labels_{p}_prefill.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=SCHEMA)
            w.writeheader()
            w.writerows(tmpl)
        shutil.copy2(GUIDE, d / "GUIDE.md")
        with open(d / f"checklist_{p}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["gold_id", "image_file", "done", "notes"])
            w.writerows([[t["gold_id"], t["image_file"], "", ""] for t in
                         {t["gold_id"]: t for t in tmpl}.values()])
    with open(keyd / "gold_key.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(key[0]))
        w.writeheader()
        w.writerows(key)
    summ = defaultdict(lambda: defaultdict(int))
    for k in key:
        summ[k["pack"]][k["why"].split(":")[0] if k["why"] != "random" else "random"] += 1
        summ[k["pack"]]["src:" + k["source"]] += 1
    L = ["# Gold val subset - selection summary", "",
         f"{len(key)} images, {len({k['group_id'] for k in key})} groups, seed {a.seed}.", "",
         "| item | " + " | ".join(PACKS) + " |", "|---|" + "---:|" * len(PACKS)]
    for item in sorted({i for v in summ.values() for i in v}):
        L.append(f"| {item} | " + " | ".join(str(summ[p][item]) for p in PACKS) + " |")
    why = defaultdict(int)
    for k in key:
        why[k["why"]] += 1
    L += ["", "Selection reason: " + ", ".join(f"{k} {v}" for k, v in sorted(why.items())),
          "", "## Sampling weights (weight = available groups / drawn, per stratum x source)", "",
          "| stratum | source | available | drawn | weight |", "|---|---|---:|---:|---:|"]
    for (st, s), n in sorted(drawn.items()):
        L.append(f"| {st} | {s} | {pool[(st, s)]} | {n} | {pool[(st, s)] / n:.2f} |")
    L += ["", f"Pre-filled dataset boxes: {sum(k['n_prefill_boxes'] for k in key)} "
          f"({sum(k['n_prefill_boxes'] == 0 for k in key)} images with none)."]
    (keyd / "gold_selection.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
