"""Convert any YOLO-format folder source (Roboflow exports, VIDVIP, CDSet, Kaggle YOLO sets)
-> work_dir/<source>.

    python -m pipeline.convert_yolo_folder --source rf_escalator_ih3jv
    python -m pipeline.convert_yolo_folder --source vidvip --names-file names_c39.txt --split-hint T2

Finds every image under raw_dir/<source> that has a same-stem .txt label (either next to it,
or in the sibling labels/ folder of an images/ folder). Class names come from data.yaml
(Roboflow) or --names-file. The source's own train/valid/test split is IGNORED on purpose:
we re-split by group across all sources. Polygon label lines (segmentation exports) are
converted to their bounding box.
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

import yaml
from PIL import Image

from pipeline.common import (
    Box, Record, RecordWriter, load_registry, make_image_id, raw_dir, require_verified,
    setup_logging,
)

log = setup_logging("convert_yolo_folder")
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_names(root: Path, names_file: str | None) -> list[str]:
    if names_file:
        p = next(root.rglob(names_file), None)
        if p is None:
            raise FileNotFoundError(f"{names_file} not found under {root}")
        # accept both "name" and "<index> name" lines (CDSet's labels.txt uses "0 crosswalk")
        return [re.sub(r"^\d+\s+", "", l.strip()) for l in p.read_text(encoding="utf-8").splitlines()
                if l.strip()]
    y = next(root.rglob("data.yaml"), None)
    if y is None:
        raise FileNotFoundError(f"no data.yaml under {root}; pass --names-file")
    names = yaml.safe_load(y.read_text(encoding="utf-8"))["names"]
    return list(names.values()) if isinstance(names, dict) else list(names)


def label_for(img: Path) -> Path | None:
    cands = [img.with_suffix(".txt")]
    parts = img.parts
    if "images" in parts:  # .../images/<sub>/x.jpg -> .../labels/<sub>/x.txt (any depth)
        i = len(parts) - 1 - parts[::-1].index("images")
        cands.append(img.parents[len(parts) - 1 - i].joinpath(
            "labels", *parts[i + 1:-1], f"{img.stem}.txt"))
    return next((c for c in cands if c.exists()), None)


def parse_line(parts: list[str]) -> Box | None:
    c = int(float(parts[0]))
    vals = [float(v) for v in parts[1:]]
    if len(vals) == 4:
        return Box(c, *vals)
    if len(vals) >= 6 and len(vals) % 2 == 0:  # polygon -> bbox
        xs, ys = vals[0::2], vals[1::2]
        x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
        return Box(c, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
    return None


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", required=True)
    ap.add_argument("--names-file")
    ap.add_argument("--split-hint", default="", help="e.g. T2 for the domain-shift test source")
    ap.add_argument("--group-regex", help=r"regex on the file stem; group(1) = sequence/video id "
                    r"(e.g. CDSet '^(\d+_\d+)_' keeps frames of one video in one group)")
    ap.add_argument("--group-bucket", type=int, default=0,
                    help="if the regex has a 2nd numeric group (frame index), bucket it by N")
    ap.add_argument("--only-dir", help="only images under this sub-path of raw_dir/<source>")
    a = ap.parse_args(argv)
    entry = require_verified(a.source)
    root = raw_dir(a.source)
    names = find_names(root, a.names_file)
    lic = entry.get("license", "")
    stats = defaultdict(int)
    group_re = re.compile(a.group_regex) if a.group_regex else None
    base = root / a.only_dir if a.only_dir else root
    with RecordWriter(a.source, names) as w:
        for img in sorted(p for p in base.rglob("*") if p.suffix.lower() in IMG_EXT):
            lab = label_for(img)
            if lab is None:
                stats["image_without_label"] += 1
                continue
            try:
                with Image.open(img) as im:
                    W, H = im.size
            except Exception:  # noqa: BLE001
                stats["unreadable"] += 1
                continue
            boxes = []
            for line in lab.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if not parts:
                    continue
                try:
                    b = parse_line(parts)
                except ValueError:
                    b = None
                if b is None or not 0 <= b.cls < len(names):
                    stats["bad_line"] += 1
                    continue
                boxes.append(b)
            rel = img.relative_to(root).as_posix()
            # Roboflow file names look like <orig>_jpg.rf.<hash>.jpg: keep the original stem
            # as group id so re-uploads of the same photo stay together.
            orig = img.stem.split(".rf.")[0]
            if group_re and (m := group_re.search(orig)):
                key = m.group(1)
                if a.group_bucket and m.re.groups >= 2:
                    key += f"_b{int(m.group(2)) // a.group_bucket}"
                orig = key
            w.add(Record(
                image_id=make_image_id(a.source, rel.rsplit(".", 1)[0].replace("/", "_")),
                original_path=rel, width=W, height=H, boxes=boxes, split_hint=a.split_hint,
                license=lic, group_id=f"{a.source}:{orig}",
            ))
            stats["images"] += 1
    log.info("%s stats: %s", a.source, dict(stats))


if __name__ == "__main__":
    main()
