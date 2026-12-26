"""Collect one returned gold pack: makesense.ai YOLO export -> labels_<X>.csv (D53).

    python -m tools.gold_collect --pack C:/AWPS_cache/phase1/gold/pack_A \
        --zip C:/AWPS_cache/phase1/gold/returned/pack_A_name.zip --annotator name

Reads the reviewer's YOLO export (one <gold_id>.txt per image, class ids = labels.txt order) and
the pack's pre-fill (labels/). Writes <pack>/labels_<X>.csv (tools.gold_subset.SCHEMA) where each
box has origin = dataset (unchanged), edited (same object as a pre-filled box, IoU >= 0.5, but
class or coordinates changed), added (no pre-filled match); deleted pre-filled boxes are listed in
reports/gold/review_<X>.md with the per-class counts. Images missing from the export but listed
as done in checklist_<X>.csv are taken as "no objects"; missing and not done -> reported, not
counted as reviewed. The zip is untrusted input: only *.txt members are read, as text.
"""

from __future__ import annotations

import argparse
import csv
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from awps_od.utils.config import path, resolve_path
from evaluation.class_masked_eval import box_iou
from tools.gold_subset import SCHEMA


def read_yolo_text(text: str, W: int, H: int, nc: int) -> list[tuple[int, list[float]]]:
    out = []
    for line in text.splitlines():
        v = line.split()
        if len(v) < 5:
            continue
        c, cx, cy, w, h = int(float(v[0])), *(float(x) for x in v[1:5])
        if not 0 <= c < nc:
            raise SystemExit(f"class id {c} outside labels.txt")
        out.append((c, [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pack", required=True)
    ap.add_argument("--zip", required=True)
    ap.add_argument("--annotator", required=True)
    a = ap.parse_args(argv)
    pack = resolve_path(a.pack)
    X = pack.name.split("_")[-1]
    names = (pack / "labels.txt").read_text(encoding="utf-8").split()
    pre_rows = list(csv.DictReader(open(pack / f"labels_{X}_prefill.csv", encoding="utf-8")))
    images = {r["gold_id"]: r for r in pre_rows}
    done = {r["gold_id"] for r in csv.DictReader(open(pack / f"checklist_{X}.csv", encoding="utf-8"))
            if r["done"].strip()}
    with zipfile.ZipFile(resolve_path(a.zip)) as z:
        ret = {Path(m).stem: z.read(m).decode("utf-8", "replace") for m in z.namelist()
               if m.lower().endswith(".txt") and Path(m).stem.startswith("gold_")}
    rows, deleted, missing = [], [], []
    count = Counter()
    for g, im in images.items():
        W, H = int(im["img_w"]), int(im["img_h"])
        base = {k: im[k] for k in ("pack", "gold_id", "image_file", "img_w", "img_h")}
        pre = read_yolo_text((pack / "labels" / f"{g}.txt").read_text(), W, H, len(names))
        if g not in ret and g not in done:
            missing.append(g)
            continue
        new = read_yolo_text(ret.get(g, ""), W, H, len(names))
        iou = box_iou(np.array([b for _, b in new]).reshape(-1, 4), np.array([b for _, b in pre]).reshape(-1, 4))
        used = set()
        for i, (c, b) in enumerate(new):
            j = int(iou[i].argmax()) if len(pre) else -1
            if j >= 0 and iou[i, j] >= 0.5 and j not in used:
                used.add(j)
                same = pre[j][0] == c and iou[i, j] > 0.98
                origin = "dataset" if same else "edited"
            else:
                origin = "added"
            count[(origin, names[c])] += 1
            rows.append({**base, "box_id": i, "class_name": names[c],
                         **{k: round(v, 1) for k, v in zip(("x1", "y1", "x2", "y2"), b)},
                         "occluded": "", "truncated": "", "unsure": "", "annotator": a.annotator,
                         "notes": "", "origin": origin})
        for j, (c, _) in enumerate(pre):
            if j not in used:
                deleted.append((g, names[c]))
                count[("deleted", names[c])] += 1
        if not new:
            rows.append({**base, **{k: "" for k in SCHEMA[5:]}, "class_name": "__none__",
                         "annotator": a.annotator, "origin": "reviewed_empty"})
    with open(pack / f"labels_{X}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=SCHEMA)
        w.writeheader()
        w.writerows(rows)
    out = path("reports_dir") / "gold"
    out.mkdir(parents=True, exist_ok=True)
    cl = sorted({n for _, n in count})
    L = [f"# Gold pack {X} - review by {a.annotator}", "",
         f"Images reviewed {len(images) - len(missing)}/{len(images)}; missing (not exported, not done): "
         f"{', '.join(missing) or 'none'}.", "",
         "| class | kept | edited | added | deleted |", "|---|---:|---:|---:|---:|"]
    for n in cl:
        L.append(f"| {n} | " + " | ".join(str(count[(o, n)]) for o in ("dataset", "edited", "added", "deleted")) + " |")
    (out / f"review_{X}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
