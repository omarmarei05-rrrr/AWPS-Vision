"""Draw labelled sample images into a grid for VISUAL AUDITS (sources, mappings, pseudo-labels).

    python -m pipeline.audit_grid --source rf_escalator_ih3jv --n 24
    python -m pipeline.audit_grid --class escalator --n 24
    python -m pipeline.audit_grid --pseudo --n 24            # only images with pseudo boxes

Real (harmonized) boxes are green, pseudo boxes orange (confidences: work_dir/pseudo/boxes.csv).
Output: reports_dir/audit/<name>.jpg
"""

from __future__ import annotations

import argparse
import random

from awps_od.utils.classes import name_to_id, names
from awps_od.utils.config import path
from pipeline.common import harmonized_dir, read_csv, read_yolo, setup_logging
from pipeline.pseudo_label import pseudo_dir
from pipeline.validate import image_path

log = setup_logging("audit_grid")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source")
    ap.add_argument("--class", dest="cls")
    ap.add_argument("--pseudo", action="store_true")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--tile", type=int, default=320)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    from PIL import Image, ImageDraw

    rows = [r for r in read_csv(path("manifests_dir") / "all.csv") if r["status"] == "ok"]
    if a.source:
        rows = [r for r in rows if r["source"] == a.source]
    if a.pseudo:
        rows = [r for r in rows if r["has_pseudo_labels"] == "1"]
    cid = name_to_id()[a.cls] if a.cls else None
    i2n = names()

    def boxes(r):
        real = read_yolo(harmonized_dir() / "labels" / f"{r['image_id']}.txt")
        ps = read_yolo(pseudo_dir() / "labels" / f"{r['image_id']}.txt") \
            if r["has_pseudo_labels"] == "1" else []
        return real, ps

    if cid is not None:
        rows = [r for r in rows if any(b.cls == cid for b in sum(boxes(r), []))]
    random.Random(a.seed).shuffle(rows)
    rows = rows[: a.n]
    if not rows:
        raise SystemExit("no matching images")
    rows_n = (len(rows) + a.cols - 1) // a.cols
    grid = Image.new("RGB", (a.cols * a.tile, rows_n * a.tile), "white")
    for k, r in enumerate(rows):
        with Image.open(image_path(r)) as im:
            im = im.convert("RGB")
            W, H = im.size
            real, ps = boxes(r)
            d = ImageDraw.Draw(im)
            lw = max(2, W // 200)
            for b, is_pseudo in [(b, False) for b in real] + [(b, True) for b in ps]:
                if cid is not None and b.cls != cid:
                    continue
                colour = (255, 140, 0) if is_pseudo else (0, 200, 0)
                x1, y1 = (b.cx - b.w / 2) * W, (b.cy - b.h / 2) * H
                x2, y2 = (b.cx + b.w / 2) * W, (b.cy + b.h / 2) * H
                d.rectangle([x1, y1, x2, y2], outline=colour, width=lw)
                tag = i2n[b.cls] + (" (pseudo)" if is_pseudo else "")
                d.text((x1 + 3, max(0, y1 - 12)), tag, fill=colour)
            im.thumbnail((a.tile, a.tile))
            grid.paste(im, ((k % a.cols) * a.tile, (k // a.cols) * a.tile))
    name = a.source or a.cls or ("pseudo" if a.pseudo else "all")
    out = path("reports_dir") / "audit" / f"{name}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out, quality=85)
    log.info("wrote %s (%d images)", out, len(rows))


if __name__ == "__main__":
    main()
