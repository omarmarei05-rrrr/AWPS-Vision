"""Download COCO 2017 into raw_dir/coco2017 (resumable, checksums recorded).

    python -m pipeline.fetch_coco                       # annotations + train2017 + val2017 zips
    python -m pipeline.fetch_coco --annotations-only    # 241 MB, enough for planning
    python -m pipeline.fetch_coco --sample-val 400 --sample-train 350
                                  # annotations + N images per subset fetched one by one
                                  # (laptop pipeline test / smoke test)
"""

from __future__ import annotations

import argparse
import json
import random
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pipeline.common import (
    download, finish_archive, raw_dir, record_checksum, require_verified, setup_logging,
)

log = setup_logging("fetch_coco")
SOURCE = "coco2017"
BASE = "http://images.cocodataset.org"
FILES = {
    "annotations": f"{BASE}/annotations/annotations_trainval2017.zip",
    "val2017": f"{BASE}/zips/val2017.zip",
    "train2017": f"{BASE}/zips/train2017.zip",
}


def fetch_zip(key: str, out: Path) -> None:
    url = FILES[key]
    marker = out / f".extracted_{key}"
    if marker.exists():
        return
    z = download(url, out / Path(url).name)
    record_checksum(SOURCE, z, url)
    log.info("extracting %s", z.name)
    with zipfile.ZipFile(z) as zf:
        zf.extractall(out)
    marker.touch()
    finish_archive(z)


def fetch_sample(out: Path, subset: str, n: int, seed: int) -> None:
    import ijson  # streams the json: train2017 annotations are 448 MB

    with open(out / "annotations" / f"instances_{subset}.json", "rb") as f:
        imgs = sorted(({"id": im["id"], "file_name": im["file_name"], "coco_url": im["coco_url"]}
                       for im in ijson.items(f, "images.item")), key=lambda im: im["id"])
    random.Random(seed).shuffle(imgs)
    dest = out / subset
    dest.mkdir(parents=True, exist_ok=True)

    def get(im):
        download(im["coco_url"], dest / im["file_name"])

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(get, imgs[:n]))
    log.info("sampled %d %s images into %s", n, subset, dest)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--annotations-only", action="store_true")
    ap.add_argument("--sample-val", type=int, default=0)
    ap.add_argument("--sample-train", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    require_verified(SOURCE)
    out = raw_dir(SOURCE)
    out.mkdir(parents=True, exist_ok=True)
    fetch_zip("annotations", out)
    if a.sample_val:
        fetch_sample(out, "val2017", a.sample_val, a.seed)
    if a.sample_train:
        fetch_sample(out, "train2017", a.sample_train, a.seed)
    if not (a.annotations_only or a.sample_val or a.sample_train):
        fetch_zip("val2017", out)
        fetch_zip("train2017", out)


if __name__ == "__main__":
    main()
