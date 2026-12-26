"""Convert the Open Images subset -> work_dir/openimages_v7 (YOLO, source class ids).

    python -m pipeline.convert_openimages

* IsGroupOf boxes are dropped and their class is marked non-exhaustive for that image, except
  classes in keep_groupof_for (Stairs: the group box is the staircase itself).
* IsDepiction boxes are dropped when skip_depictions is set (same non-exhaustive marking).
* Per-image license and original URL come from the Open Images image metadata.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict

from PIL import Image

from pipeline.common import (
    Box, Record, RecordWriter, make_image_id, pipeline_config, raw_dir, require_verified,
    setup_logging,
)

log = setup_logging("convert_openimages")
SOURCE = "openimages_v7"


def main(argv=None) -> None:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args(argv)
    require_verified(SOURCE)
    oc = pipeline_config()["sources"][SOURCE]
    keep_groupof = set(oc.get("keep_groupof_for", []))
    root = raw_dir(SOURCE)
    with open(root / "oidv7-class-descriptions-boxable.csv", newline="", encoding="utf-8") as f:
        mid_name = {r[0]: r[1] for r in csv.reader(f)}
    names = sorted(set(mid_name.values()))
    idx = {n: i for i, n in enumerate(names)}
    meta = {}
    with open(root / "selected_meta.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            meta[r["ImageID"]] = r
    rows = defaultdict(list)
    with open(root / "selected_bbox.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[r["ImageID"]].append(r)
    stats = defaultdict(int)
    with RecordWriter(SOURCE, names) as w:
        for iid, anns in sorted(rows.items()):
            p = root / "train" / f"{iid}.jpg"
            if not p.exists():
                stats["missing_image"] += 1
                continue
            try:
                with Image.open(p) as im:
                    W, H = im.size
            except Exception:  # noqa: BLE001 - corrupt files are counted, validate.py reports
                stats["unreadable"] += 1
                continue
            boxes, non_ex = [], set()
            for a in anns:
                n = mid_name[a["LabelName"]]
                group_drop = a["IsGroupOf"] == "1" and n not in keep_groupof
                if group_drop or (oc.get("skip_depictions") and a["IsDepiction"] == "1"):
                    non_ex.add(n)
                    stats["dropped_groupof_or_depiction"] += 1
                    continue
                x1, x2, y1, y2 = (float(a[k]) for k in ("XMin", "XMax", "YMin", "YMax"))
                if x2 <= x1 or y2 <= y1:
                    stats["degenerate"] += 1
                    continue
                boxes.append(Box(idx[n], (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
            m = meta.get(iid, {})
            w.add(Record(
                image_id=make_image_id(SOURCE, iid), original_path=f"train/{iid}.jpg",
                width=W, height=H, boxes=boxes, license=m.get("License", ""),
                extra={"url": m.get("OriginalURL", ""), "author": m.get("Author", ""),
                       "non_exhaustive_source_labels": sorted(non_ex)},
            ))
            stats["images"] += 1
    log.info("openimages stats: %s", dict(stats))


if __name__ == "__main__":
    main()
