"""Convert COCO 2017 instances json -> work_dir/coco2017 (YOLO, source class ids).

    python -m pipeline.convert_coco [--subsets train2017 val2017] [--only-present]

* iscrowd=1 boxes are dropped; if crowd regions cover more than crowd_area_drop_fraction of the
  image, the whole image is dropped (it would teach "crowd = background").
* split_hint = coco_train2017 / coco_val2017: yolo26n.pt was pretrained on COCO train2017, so
  train2017 images may only go to our train split (enforced in split.py).
* Per-image Flickr license name is kept (COCO images carry their own licenses).
* --only-present converts only images whose file exists (laptop sample runs).
"""

from __future__ import annotations

import argparse

from collections import defaultdict
from pathlib import Path

from pipeline.common import (
    Record, RecordWriter, make_image_id, pipeline_config, raw_dir, require_verified,
    setup_logging, xyxy_to_box,
)

log = setup_logging("convert_coco")
SOURCE = "coco2017"


def _items(f: Path, prefix: str):
    import ijson

    with open(f, "rb") as fh:
        yield from ijson.items(fh, prefix, use_float=True)


def convert(subsets: list[str], only_present: bool) -> None:
    require_verified(SOURCE)
    cfg = pipeline_config()["sources"][SOURCE]
    crowd_max = cfg["crowd_area_drop_fraction"]
    root = raw_dir(SOURCE)
    class_names: list[str] | None = None
    cat_index: dict[int, int] = {}
    stats = defaultdict(int)
    writer = None
    for subset in subsets:
        f = root / "annotations" / f"instances_{subset}.json"
        # streamed with ijson: train2017 json is 448 MB (too big for json.load on the laptop)
        cats = sorted(_items(f, "categories.item"), key=lambda c: c["id"])
        if class_names is None:
            class_names = [c["name"] for c in cats]
            cat_index = {c["id"]: i for i, c in enumerate(cats)}
            writer = RecordWriter(SOURCE, class_names)
        licenses = {l["id"]: l["name"] for l in _items(f, "licenses.item")}
        images = [im for im in _items(f, "images.item")
                  if not only_present or (root / subset / im["file_name"]).exists()]
        wanted = {im["id"] for im in images}
        by_img = defaultdict(list)
        for a in _items(f, "annotations.item"):
            if a["image_id"] in wanted:
                by_img[a["image_id"]].append(
                    {"bbox": a["bbox"], "category_id": a["category_id"], "iscrowd": a["iscrowd"]})
        for im in images:
            rel_path = f"{subset}/{im['file_name']}"
            W, H = im["width"], im["height"]
            anns = by_img.get(im["id"], [])
            crowd_area = sum(a["bbox"][2] * a["bbox"][3] for a in anns if a.get("iscrowd"))
            if crowd_area / (W * H) > crowd_max:
                stats["dropped_crowd_images"] += 1
                continue
            boxes = []
            for a in anns:
                if a.get("iscrowd"):
                    stats["dropped_crowd_boxes"] += 1
                    continue
                x, y, w, h = a["bbox"]
                b = xyxy_to_box(cat_index[a["category_id"]], x, y, x + w, y + h, W, H)
                if b is None:
                    stats["degenerate_boxes"] += 1
                    continue
                boxes.append(b)
            if not boxes:
                stats["images_without_boxes"] += 1
            writer.add(Record(
                image_id=make_image_id(SOURCE, f"{subset}_{Path(im['file_name']).stem}"),
                original_path=rel_path, width=W, height=H, boxes=boxes,
                split_hint=f"coco_{subset}", license=licenses.get(im.get("license"), ""),
                # a dropped crowd region means that class is no longer fully labeled here
                extra={"coco_id": im["id"], "non_exhaustive_source_labels": sorted(
                    {class_names[cat_index[a["category_id"]]] for a in anns if a.get("iscrowd")})},
            ))
            stats[f"images_{subset}"] += 1
    writer.__exit__(None, None, None)
    log.info("coco stats: %s", dict(stats))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--subsets", nargs="*", default=["train2017", "val2017"])
    ap.add_argument("--only-present", action="store_true")
    a = ap.parse_args(argv)
    convert(a.subsets, a.only_present)


if __name__ == "__main__":
    main()
