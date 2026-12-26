"""Convert RDD2022 Pascal-VOC xml (pothole images only) -> work_dir/rdd2022.

    python -m pipeline.convert_rdd2022

All RDD labels are written with their source names; harmonize keeps only D40 -> hole.
The country is kept as a tag (domain analysis) and the image's own directory as its group.
"""

from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from collections import defaultdict

from pipeline.common import (
    Record, RecordWriter, make_image_id, raw_dir, require_verified, setup_logging, xyxy_to_box,
)

log = setup_logging("convert_rdd2022")
SOURCE = "rdd2022"


def main(argv=None) -> None:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args(argv)
    require_verified(SOURCE)
    root = raw_dir(SOURCE) / "extracted"
    xmls = sorted(root.rglob("*.xml"))
    parsed = []
    labels = set()
    for x in xmls:
        t = ET.parse(x).getroot()
        objs = [(o.findtext("name", "").strip(), o.find("bndbox")) for o in t.iter("object")]
        labels.update(n for n, _ in objs)
        parsed.append((x, t, objs))
    names = sorted(labels)
    idx = {n: i for i, n in enumerate(names)}
    stats = defaultdict(int)
    with RecordWriter(SOURCE, names) as w:
        for x, t, objs in parsed:
            # fetch_rdd2022 layout: extracted/<country>/{xmls,images}/<stem>.{xml,jpg}
            img = x.parent.parent / "images" / f"{x.stem}.jpg"
            if not img.exists():
                stats["missing_image"] += 1
                continue
            W = int(float(t.findtext("size/width", "0")))
            H = int(float(t.findtext("size/height", "0")))
            if not W or not H:
                from PIL import Image
                with Image.open(img) as im:
                    W, H = im.size
            boxes = []
            for n, bb in objs:
                if bb is None:
                    continue
                c = [float(bb.findtext(k, "0")) for k in ("xmin", "ymin", "xmax", "ymax")]
                b = xyxy_to_box(idx[n], *c, W, H)
                if b is not None:
                    boxes.append(b)
            rel = img.relative_to(raw_dir(SOURCE)).as_posix()
            country = x.parent.parent.name
            w.add(Record(image_id=make_image_id(SOURCE, f"{country}_{img.stem}"),
                         original_path=rel, width=W, height=H, boxes=boxes,
                         license="CC BY-SA 4.0", tags=["outdoor", f"country:{country}"],
                         extra={"viewpoint": "vehicle"}))
            stats["images"] += 1
    log.info("rdd2022 stats: %s", dict(stats))


if __name__ == "__main__":
    main()
