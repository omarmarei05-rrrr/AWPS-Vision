"""Convert segments/sidewalk-semantic (semantic masks) -> boxes, work_dir/hf_sidewalk_semantic.

    python -m pipeline.convert_hf_sidewalk

Mask -> box method (documented in docs/DATASET.md, parameters in config/pipeline.yaml ->
sources.hf_sidewalk_semantic):
  1. for every source class that config/class_mapping/hf_sidewalk_semantic.yaml maps to AWPS,
     take the binary mask (label == class id)
  2. morphological opening with an open_kernel x open_kernel square (removes 1-2 px speckle
     and thin bridges between neighbouring blobs)
  3. 8-connected components; each component with area >= max(min_area_px,
     min_area_frac * W * H) becomes one axis-aligned box (its tight bounding rectangle)
Known limitation: semantic masks carry no instance ids, so touching/overlapping instances of
the same class (e.g. two people side by side) become ONE box, and an instance split by an
occluder becomes TWO boxes. T2 is therefore reported per sub-source and class-masked; metrics
on crowded classes are pessimistic.
Images are written to raw_dir/hf_sidewalk_semantic/images/ so the rest of the pipeline can read
them like any other source. All rows are split_hint T2 (held out entirely).
"""

from __future__ import annotations

import argparse
import io
import json
from collections import Counter

import numpy as np

from awps_od.utils.config import load_yaml, path
from pipeline.common import (
    Record, RecordWriter, make_image_id, pipeline_config, raw_dir, require_verified,
    setup_logging, xyxy_to_box,
)

log = setup_logging("convert_hf_sidewalk")
SOURCE = "hf_sidewalk_semantic"


def mask_to_boxes(label: np.ndarray, class_id: int, open_kernel: int, min_area: int):
    """Yield (x1, y1, x2, y2) pixel boxes of the connected components of one class."""
    import cv2

    m = (label == class_id).astype(np.uint8)
    if open_kernel > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((open_kernel, open_kernel), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    for i in range(1, n):  # 0 = background
        x, y, w, h, area = stats[i]
        if area >= min_area:
            yield int(x), int(y), int(x + w), int(y + h)


def _bytes(cell):
    """HF image columns are stored as {'bytes': ..., 'path': ...} structs or raw bytes."""
    if isinstance(cell, dict):
        return cell.get("bytes")
    return cell


def main(argv=None) -> None:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args(argv)
    import polars as pl
    from PIL import Image

    entry = require_verified(SOURCE)
    cfg = pipeline_config()["sources"][SOURCE]
    root = raw_dir(SOURCE)
    id2label = {int(k): v for k, v in json.loads((root / "id2label.json").read_text()).items()}
    mapping = load_yaml(path("class_mapping_dir") / f"{SOURCE}.yaml")["map"]
    unknown = set(mapping) - set(id2label.values())
    if unknown:
        raise SystemExit(f"mapping names not in id2label.json: {sorted(unknown)}; "
                         f"available: {sorted(id2label.values())}")
    names = [id2label.get(i, f"id{i}") for i in range(max(id2label) + 1)]
    wanted_ids = [i for i, n in id2label.items() if n in mapping]

    df = pl.read_parquet(root / "data" / "train-00000-of-00001.parquet")
    img_col = next(c for c in df.columns if c in ("pixel_values", "image"))
    lab_col = next(c for c in df.columns if c in ("label", "labels", "mask"))
    log.info("%d rows, columns %s (image=%s, label=%s)", len(df), df.columns, img_col, lab_col)
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    with RecordWriter(SOURCE, names) as w:
        for i, row in enumerate(df.iter_rows(named=True)):
            im = Image.open(io.BytesIO(_bytes(row[img_col]))).convert("RGB")
            lab = np.array(Image.open(io.BytesIO(_bytes(row[lab_col]))))
            if lab.ndim == 3:
                lab = lab[..., 0]
            W, H = im.size
            if lab.shape != (H, W):
                stats["size_mismatch_skipped"] += 1
                continue
            p = img_dir / f"{i:05d}.jpg"
            if not p.exists():
                im.save(p, quality=95)
            min_area = max(cfg["min_area_px"], int(cfg["min_area_frac"] * W * H))
            boxes = []
            for cid in wanted_ids:
                for x1, y1, x2, y2 in mask_to_boxes(lab, cid, cfg["open_kernel"], min_area):
                    b = xyxy_to_box(cid, x1, y1, x2, y2, W, H)
                    if b is not None:
                        boxes.append(b)
                        stats[f"boxes:{id2label[cid]}"] += 1
            w.add(Record(image_id=make_image_id(SOURCE, f"{i:05d}"),
                         original_path=f"images/{i:05d}.jpg", width=W, height=H, boxes=boxes,
                         split_hint="T2", license=entry["license"],
                         tags=["outdoor"], extra={"row": i, "mask_to_box": True}))
            stats["images"] += 1
    log.info("sidewalk stats: %s", dict(stats))


if __name__ == "__main__":
    main()
