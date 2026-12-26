"""Convert Objects365 (COCO-style json) -> work_dir/objects365_v2 for downloaded images only.

    python -m pipeline.convert_objects365

Image files are located by basename anywhere under raw_dir/objects365_v2/images/ (the tarballs
nest them as images/v1|v2/patchN/). iscrowd boxes are dropped and mark their class as
non-exhaustive for the image.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from pipeline.common import (
    Record, RecordWriter, make_image_id, pipeline_config, raw_dir, require_verified,
    setup_logging, xyxy_to_box,
)

log = setup_logging("convert_objects365")
SOURCE = "objects365_v2"


def main(argv=None) -> None:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args(argv)
    require_verified(SOURCE)
    split = pipeline_config()["sources"][SOURCE].get("split", "val")
    root = raw_dir(SOURCE)
    on_disk = {p.name: p for p in (root / "images").rglob("*.jpg")}
    log.info("%d image files on disk", len(on_disk))
    data = json.loads((root / f"zhiyuan_objv2_{split}.json").read_text(encoding="utf-8"))
    cats = sorted(data["categories"], key=lambda c: c["id"])
    names = [c["name"] for c in cats]
    cidx = {c["id"]: i for i, c in enumerate(cats)}
    by_img = defaultdict(list)
    for a in data["annotations"]:
        by_img[a["image_id"]].append(a)
    stats = defaultdict(int)
    with RecordWriter(SOURCE, names) as w:
        for im in data["images"]:
            p = on_disk.get(Path(im["file_name"]).name)
            if p is None:
                continue
            W, H = im["width"], im["height"]
            boxes, non_ex = [], set()
            for a in by_img.get(im["id"], []):
                if a.get("iscrowd"):
                    non_ex.add(names[cidx[a["category_id"]]])
                    stats["crowd_boxes"] += 1
                    continue
                x, y, bw, bh = a["bbox"]
                b = xyxy_to_box(cidx[a["category_id"]], x, y, x + bw, y + bh, W, H)
                if b is None:
                    stats["degenerate"] += 1
                    continue
                boxes.append(b)
            w.add(Record(
                image_id=make_image_id(SOURCE, p.stem),
                original_path=p.relative_to(root).as_posix(), width=W, height=H, boxes=boxes,
                license="Flickr terms (Objects365: academic use only)",
                extra={"o365_id": im["id"], "non_exhaustive_source_labels": sorted(non_ex)},
            ))
            stats["images"] += 1
    log.info("objects365 stats: %s", dict(stats))


if __name__ == "__main__":
    main()
