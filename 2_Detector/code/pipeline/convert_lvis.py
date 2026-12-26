"""Convert LVIS v1 -> work_dir/lvis_v1 as an OVERLAY on COCO 2017 images.

    python -m pipeline.convert_lvis [--splits val train] [--only-present]

Only LVIS categories listed in config/class_mapping/lvis_v1.yaml are kept (everything else is
already covered by COCO or not wanted). The COCO split is taken from each image's coco_url,
because LVIS v1 *val* also contains COCO *train2017* images (pretraining overlap).
Per image, a mapped LVIS category counts as exhaustively labeled when it is annotated in the
image or listed in neg_category_ids, and is NOT in not_exhaustive_category_ids.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from awps_od.utils.config import load_yaml, path
from pipeline.common import (
    Record, RecordWriter, make_image_id, raw_dir, require_verified, setup_logging, xyxy_to_box,
)

log = setup_logging("convert_lvis")
SOURCE = "lvis_v1"


def _items(f: Path, prefix: str):
    import ijson

    with open(f, "rb") as fh:
        yield from ijson.items(fh, prefix, use_float=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--splits", nargs="*", default=["val", "train"])
    ap.add_argument("--only-present", action="store_true",
                    help="only images whose COCO file exists in raw_dir/coco2017")
    a = ap.parse_args(argv)
    require_verified(SOURCE)
    wanted = list((load_yaml(path("class_mapping_dir") / f"{SOURCE}.yaml")["map"]).keys())
    coco_root = raw_dir("coco2017")
    writer = RecordWriter(SOURCE, wanted)
    idx = {n: i for i, n in enumerate(wanted)}
    stats = defaultdict(int)
    for split in a.splits:
        f = raw_dir(SOURCE) / f"lvis_v1_{split}.json"
        # streamed (ijson): the train json is ~1 GB
        cat_name = {c["id"]: c["name"] for c in _items(f, "categories.item")}
        # LVIS "cone" synset is traffic cone; guard against silent renames between versions
        missing = set(wanted) - set(cat_name.values())
        if missing:
            raise ValueError(f"LVIS categories not found: {sorted(missing)}")
        by_img = defaultdict(list)
        for ann in _items(f, "annotations.item"):
            if cat_name[ann["category_id"]] in idx:
                by_img[ann["image_id"]].append({"bbox": ann["bbox"],
                                                "category_id": ann["category_id"]})
        for im in _items(f, "images.item"):
            coco_split, fname = im["coco_url"].rstrip("/").split("/")[-2:]
            if a.only_present and not (coco_root / coco_split / fname).exists():
                continue
            W, H = im["width"], im["height"]
            anns = by_img.get(im["id"], [])
            boxes = []
            for ann in anns:
                x, y, w, h = ann["bbox"]
                b = xyxy_to_box(idx[cat_name[ann["category_id"]]], x, y, x + w, y + h, W, H)
                if b is not None:
                    boxes.append(b)
            annotated = {cat_name[ann["category_id"]] for ann in anns}
            negative = {cat_name[c] for c in im.get("neg_category_ids", [])}
            not_ex = {cat_name[c] for c in im.get("not_exhaustive_category_ids", [])}
            exhaustive = sorted(((annotated | negative) - not_ex) & set(wanted))
            if not boxes and not exhaustive:
                continue
            stats[f"{split}_images"] += 1
            stats["boxes"] += len(boxes)
            coco_iid = make_image_id("coco2017", f"{coco_split}_{Path(fname).stem}")
            writer.add(Record(
                image_id=make_image_id(SOURCE, f"{coco_split}_{Path(fname).stem}"),
                original_path=f"../coco2017/{coco_split}/{fname}", width=W, height=H,
                boxes=boxes, split_hint=f"coco_{coco_split}", license="",
                exhaustive_source_labels=exhaustive,
                extra={"target_image_id": coco_iid, "lvis_split": split},
            ))
    writer.__exit__(None, None, None)
    log.info("lvis stats: %s", dict(stats))


if __name__ == "__main__":
    main()
