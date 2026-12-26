"""Audit a raw YOLO-format source (e.g. a Roboflow export) BEFORE it is accepted.

    python -m pipeline.audit_source rf_escalator_ih3jv [--n 24]

Works on raw_dir/<name> directly (no registry status needed, nothing is processed). Produces
reports_dir/audit_sources/<name>.json (real instance counts per source class - Roboflow's API
counts are unreliable -, images, image sizes, empty labels) and <name>.jpg (sample grid with
source class names), which a human inspects for label quality, class meaning and viewpoint.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter

from PIL import Image, ImageDraw

from awps_od.utils.config import path
from pipeline.common import raw_dir, setup_logging
from pipeline.convert_yolo_folder import IMG_EXT, find_names, label_for, parse_line

log = setup_logging("audit_source")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("name")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--tile", type=int, default=300)
    ap.add_argument("--names-file")
    ap.add_argument("--from-zip", action="store_true",
                    help="read the export zip in raw_dir/<name> without extracting (disk space, "
                         "Windows path length)")
    a = ap.parse_args(argv)
    if a.from_zip:
        return audit_zip(a)
    root = raw_dir(a.name)
    names = find_names(root, a.names_file)
    imgs = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT)
    inst, img_with, sizes = Counter(), Counter(), Counter()
    no_label = empty = 0
    labelled = []
    for p in imgs:
        lab = label_for(p)
        if lab is None:
            no_label += 1
            continue
        boxes = [b for b in (parse_line(l.split()) for l in lab.read_text().splitlines() if l.split())
                 if b is not None]
        if not boxes:
            empty += 1
        for b in boxes:
            inst[names[b.cls] if b.cls < len(names) else f"<bad id {b.cls}>"] += 1
        for c in {b.cls for b in boxes}:
            img_with[names[c] if c < len(names) else f"<bad id {c}>"] += 1
        labelled.append((p, boxes))
        if len(sizes) < 50 or len(labelled) % 50 == 0:
            with Image.open(p) as im:
                sizes[f"{im.width}x{im.height}"] += 1
    stats = {"name": a.name, "images": len(imgs), "labelled": len(labelled),
             "without_label": no_label, "empty_labels": empty, "classes": names,
             "instances": dict(inst.most_common()), "images_with_class": dict(img_with.most_common()),
             "sampled_sizes": dict(sizes.most_common(8))}
    out = path("reports_dir") / "audit_sources"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.name}.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")

    rng = random.Random(0)
    sample = rng.sample(labelled, min(a.n, len(labelled)))
    rows_n = (len(sample) + a.cols - 1) // a.cols
    grid = Image.new("RGB", (a.cols * a.tile, rows_n * a.tile), "white")
    for k, (p, boxes) in enumerate(sample):
        with Image.open(p) as im:
            im = im.convert("RGB")
            W, H = im.size
            d = ImageDraw.Draw(im)
            for b in boxes:
                x1, y1 = (b.cx - b.w / 2) * W, (b.cy - b.h / 2) * H
                x2, y2 = (b.cx + b.w / 2) * W, (b.cy + b.h / 2) * H
                d.rectangle([x1, y1, x2, y2], outline=(255, 40, 40), width=max(2, W // 200))
                d.text((x1 + 3, max(0, y1 - 12)), names[b.cls] if b.cls < len(names) else "?",
                       fill=(255, 255, 0))
            im.thumbnail((a.tile, a.tile))
            grid.paste(im, ((k % a.cols) * a.tile, (k // a.cols) * a.tile))
    grid.save(out / f"{a.name}.jpg", quality=85)
    log.info("%s: %s", a.name, json.dumps({k: stats[k] for k in ("images", "instances", "sampled_sizes")}))


def audit_zip(a) -> None:
    """Same outputs as main(), reading a YOLO export zip directly."""
    import io
    import zipfile

    import yaml

    zpath = next(raw_dir(a.name).glob("*.zip"))
    z = zipfile.ZipFile(zpath)
    nl = z.namelist()
    names = yaml.safe_load(z.read(next(n for n in nl if n.endswith("data.yaml"))))["names"]
    names = list(names.values()) if isinstance(names, dict) else list(names)
    imgs = {n.rsplit("/", 1)[-1].rsplit(".", 1)[0]: n for n in nl
            if n.lower().endswith(tuple(IMG_EXT)) and "/images/" in n}
    labs = {n.rsplit("/", 1)[-1][:-4]: n for n in nl if n.endswith(".txt") and "/labels/" in n}
    inst, img_with, per = Counter(), Counter(), {}
    empty = 0
    for stem, l in labs.items():
        bs = [b for b in (parse_line(x.split()) for x in z.read(l).decode().splitlines() if x.split()) if b]
        empty += not bs
        for b in bs:
            inst[names[b.cls] if b.cls < len(names) else f"<bad id {b.cls}>"] += 1
        for c in {b.cls for b in bs}:
            img_with[names[c] if c < len(names) else f"<bad id {c}>"] += 1
        per[stem] = bs
    rng = random.Random(0)
    sample = rng.sample([s for s in per if s in imgs and per[s]], min(a.n, len(per)))
    sizes = Counter()
    rows_n = (len(sample) + a.cols - 1) // a.cols
    grid = Image.new("RGB", (a.cols * a.tile, rows_n * a.tile), "white")
    for k, stem in enumerate(sample):
        im = Image.open(io.BytesIO(z.read(imgs[stem]))).convert("RGB")
        W, H = im.size
        sizes[f"{W}x{H}"] += 1
        d = ImageDraw.Draw(im)
        for b in per[stem]:
            x1, y1 = (b.cx - b.w / 2) * W, (b.cy - b.h / 2) * H
            d.rectangle([x1, y1, (b.cx + b.w / 2) * W, (b.cy + b.h / 2) * H], outline=(255, 40, 40),
                        width=max(2, W // 200))
            d.text((x1 + 3, max(0, y1 - 12)), names[b.cls] if b.cls < len(names) else "?", fill=(255, 255, 0))
        im.thumbnail((a.tile, a.tile))
        grid.paste(im, ((k % a.cols) * a.tile, (k // a.cols) * a.tile))
    out = path("reports_dir") / "audit_sources"
    out.mkdir(parents=True, exist_ok=True)
    grid.save(out / f"{a.name}.jpg", quality=85)
    stats = {"name": a.name, "zip": zpath.name, "images": len(imgs), "labelled": len(labs),
             "empty_labels": empty, "classes": names, "instances": dict(inst.most_common()),
             "images_with_class": dict(img_with.most_common()), "sampled_sizes": dict(sizes.most_common(8)),
             "max_path_len": max(len(n) for n in nl)}
    (out / f"{a.name}.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    log.info("%s: %s", a.name, json.dumps({k: stats[k] for k in ("images", "instances", "sampled_sizes")}))


if __name__ == "__main__":
    main()
