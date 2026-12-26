"""Download an Open Images V7 SUBSET by class (never the full 561 GB).

    python -m pipeline.fetch_openimages --plan     # stream the box CSV, print per-class counts
    python -m pipeline.fetch_openimages            # select + download images

Steps
 1. download class descriptions, train box annotations (2.26 GB) and image metadata (638 MB)
 2. for each class in config pipeline.yaml -> sources.openimages_v7.per_class_max_images, pick
    up to N image ids containing that class (seeded), skipping IsDepiction boxes if configured
    and images with a non-zero Rotation (their boxes need re-orientation)
 3. write ALL boxes of the chosen images to raw_dir/openimages_v7/selected_bbox.csv
 4. download the chosen images from the public bucket over HTTPS (resumable, threaded)
"""

from __future__ import annotations

import argparse
import csv
import io
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pipeline.common import (
    download, pipeline_config, raw_dir, record_checksum, require_verified, setup_logging,
    _session,
)

log = setup_logging("fetch_openimages")
SOURCE = "openimages_v7"
FILES = {
    "classes": "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv",
    "bbox": "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv",
    "meta": "https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv",
}
IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/train/{}.jpg"


def load_classes(p: Path) -> dict[str, str]:
    with open(p, newline="", encoding="utf-8") as f:
        return {row[0]: row[1] for row in csv.reader(f)}


def stream_lines(s, url: str, retries: int = 20):
    """Yield decoded lines of a remote text file; on a dropped connection resume with a Range
    request from the end of the last complete line."""
    offset, attempt = 0, 0
    while True:
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with s.get(url, stream=True, timeout=120, headers=headers) as r:
                r.raise_for_status()
                buf = b""
                for chunk in r.iter_content(1 << 20):
                    buf += chunk
                    *complete, buf = buf.split(b"\n")
                    for line in complete:
                        offset += len(line) + 1
                        yield line.decode("utf-8").rstrip("\r")
                if buf:
                    yield buf.decode("utf-8").rstrip("\r")
                return
        except Exception as e:  # noqa: BLE001
            attempt += 1
            if attempt > retries:
                raise
            log.warning("stream dropped at byte %d (%s); resuming", offset, e)


def plan() -> None:
    """Stream the remote box CSV (no disk use) and count boxes/images per target class."""
    cfg = pipeline_config()["sources"][SOURCE]
    s = _session()
    names = {r[0]: r[1] for r in csv.reader(io.StringIO(s.get(FILES["classes"]).text))}
    from awps_od.utils.config import load_yaml, path
    mapped = load_yaml(path("class_mapping_dir") / f"{SOURCE}.yaml")["map"]
    boxes, depict, group = Counter(), Counter(), Counter()
    images: dict[str, set] = {n: set() for n in mapped}
    for row in csv.DictReader(stream_lines(s, FILES["bbox"])):
        n = names.get(row["LabelName"])
        if n not in mapped:
            continue
        boxes[n] += 1
        depict[n] += row["IsDepiction"] == "1"
        group[n] += row["IsGroupOf"] == "1"
        images[n].add(row["ImageID"])
    out = raw_dir(SOURCE)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "plan_counts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["oi_class", "awps_class", "boxes", "images", "depiction_boxes", "groupof_boxes"])
        for n in sorted(mapped, key=lambda n: -boxes[n]):
            w.writerow([n, mapped[n], boxes[n], len(images[n]), depict[n], group[n]])
    log.info("wrote %s", out / "plan_counts.csv")


def select_and_download(threads: int) -> None:
    import polars as pl

    cfg = pipeline_config()
    oc = cfg["sources"][SOURCE]
    out = raw_dir(SOURCE)
    local = {}
    for k, url in FILES.items():
        local[k] = download(url, out / Path(url).name)
        record_checksum(SOURCE, local[k], url)
    names = load_classes(local["classes"])
    mid_of = {v: k for k, v in names.items()}
    targets = oc["per_class_max_images"]
    missing = [c for c in targets if c not in mid_of]
    if missing:
        raise ValueError(f"not boxable Open Images classes: {missing}")

    meta = pl.scan_csv(local["meta"]).select("ImageID", "Rotation", "License", "OriginalURL",
                                             "Author")
    rotated = set(meta.filter(pl.col("Rotation").is_not_null() & (pl.col("Rotation") != 0))
                  .select("ImageID").collect()["ImageID"].to_list())
    bbox = pl.scan_csv(local["bbox"])
    rng = random.Random(cfg["seed"])
    chosen: set[str] = set()
    for cname, n_max in targets.items():
        q = bbox.filter(pl.col("LabelName") == mid_of[cname])
        if oc.get("skip_depictions"):
            q = q.filter(pl.col("IsDepiction") != 1)
        ids = sorted(set(q.select("ImageID").unique().collect()["ImageID"].to_list()) - rotated)
        rng.shuffle(ids)
        take = ids[:n_max]
        chosen.update(take)
        log.info("%-18s available %6d  taking %5d", cname, len(ids), len(take))
    log.info("selected %d unique images (%d rotated images excluded)", len(chosen), len(rotated))

    sel = bbox.filter(pl.col("ImageID").is_in(list(chosen))).collect()
    sel.write_csv(out / "selected_bbox.csv")
    meta.filter(pl.col("ImageID").is_in(list(chosen))).collect().write_csv(out / "selected_meta.csv")

    img_dir = out / "train"
    img_dir.mkdir(parents=True, exist_ok=True)
    failures = []

    def get(iid: str) -> None:
        try:
            download(IMAGE_URL.format(iid), img_dir / f"{iid}.jpg", retries=3)
        except Exception as e:  # noqa: BLE001
            failures.append((iid, str(e)))

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(get, sorted(chosen)))
    if failures:
        with open(out / "download_failures.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(failures)
    log.info("downloaded %d images, %d failures", len(chosen) - len(failures), len(failures))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--threads", type=int, default=32)
    a = ap.parse_args(argv)
    require_verified(SOURCE)
    plan() if a.plan else select_and_download(a.threads)


if __name__ == "__main__":
    main()
