"""Materialize the final YOLO dataset in processed_dir from the manifest.

    python -m pipeline.build --hardlink --labels-zip out.zip    # CPU runtime, after split
    python -m pipeline.build --images-only --hardlink            # any runtime, after stage --restore-all
    python -m pipeline.build --merge-pseudo                      # GPU runtime, after pseudo_label
    python -m pipeline.build --sample 200 --out datasets/samples   # small copy for the laptop

processed_dir/
    images/{train,val,test,test_T2}/<image_id>.<ext>
    labels_real/{split}/<image_id>.txt   real (source) labels only - never touched by pseudo
    labels/{train,val,test,test_T2}/<image_id>.txt   (train = real + pseudo; others = real only)
    data.yaml       train/val/test          (no `path:` key -> resolved next to the yaml)
    data_T2.yaml    test_T2 as its only evaluation split
    manifests/      copy of datasets/manifests/*.csv + LOCK_test.json
Pseudo-labels are ONLY ever merged into train (asserted).

On Colab the images are NOT zipped: they live once on Drive as per-source stage tars
(pipeline/stage.py). --labels-zip stores everything except images/ (labels, yamls, manifests;
small). Another runtime restores the stage tars, unzips the labels zip into processed_dir and
runs --images-only, which places images/<split>/ from processed_dir/manifests/all.csv.
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
from pathlib import Path

import yaml

from awps_od.utils.classes import names
from awps_od.utils.config import path, resolve_path
from pipeline.common import SPLITS, harmonized_dir, read_csv, read_yolo, setup_logging, write_yolo
from pipeline.pseudo_label import pseudo_dir
from pipeline.validate import image_path

log = setup_logging("build")


def place(src: Path, dst: Path, hardlink: bool) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if hardlink:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hardlink", action="store_true", help="hardlink instead of copy (same disk)")
    ap.add_argument("--zip", action="store_true", help="also write <processed_dir>.zip")
    ap.add_argument("--sample", type=int, default=0, help="N images per split only")
    ap.add_argument("--out", help="output dir (default processed_dir)")
    ap.add_argument("--labels-zip", help="write a zip of processed_dir WITHOUT images/")
    ap.add_argument("--images-only", action="store_true",
                    help="only place images/<split>/ (manifest from processed_dir/manifests)")
    ap.add_argument("--merge-pseudo", action="store_true",
                    help="only rewrite labels/train = labels_real/train + pseudo (GPU runtime)")
    a = ap.parse_args(argv)
    out = resolve_path(a.out) if a.out else path("processed_dir")
    manifest = (out / "manifests" if a.images_only else path("manifests_dir")) / "all.csv"
    rows = [r for r in read_csv(manifest) if r["status"] == "ok" and r["split"] in SPLITS]
    if a.images_only:
        for r in rows:
            src = image_path(r)
            place(src, out / "images" / r["split"] / f"{r['image_id']}{src.suffix.lower()}",
                  a.hardlink)
        log.info("placed %d images into %s/images", len(rows), out)
        return
    if a.sample:
        rng = random.Random(0)
        rows = [r for s in SPLITS for r in
                rng.sample([x for x in rows if x["split"] == s],
                           min(a.sample, sum(x["split"] == s for x in rows)))]
    n_pseudo = n_dropped_files = 0
    if a.merge_pseudo:
        # GPU runtime: the dataset was built on the CPU runtime and unzipped from Drive;
        # only train label files change (real + pseudo), nothing else is touched.
        for r in rows:
            if r["split"] != "train":
                continue
            kept = pseudo_dir() / "real_kept" / f"{r['image_id']}.txt"   # D45 B1 drops
            boxes = read_yolo(kept if kept.exists() else
                              out / "labels_real" / "train" / f"{r['image_id']}.txt")
            n_dropped_files += kept.exists()
            if r["has_pseudo_labels"] == "1":
                extra = read_yolo(pseudo_dir() / "labels" / f"{r['image_id']}.txt")
                n_pseudo += len(extra)
                boxes += extra
            write_yolo(out / "labels" / "train" / f"{r['image_id']}.txt", boxes)
        for c in (out / "labels").glob("*.cache"):   # stale Ultralytics label caches
            c.unlink()
    else:
        for r in rows:
            src = image_path(r)
            s = r["split"]
            place(src, out / "images" / s / f"{r['image_id']}{src.suffix.lower()}", a.hardlink)
            boxes = read_yolo(harmonized_dir() / "labels" / f"{r['image_id']}.txt")
            write_yolo(out / "labels_real" / s / f"{r['image_id']}.txt", boxes)
            kept = pseudo_dir() / "real_kept" / f"{r['image_id']}.txt"   # D45 B1 drops
            if s == "train" and kept.exists():
                boxes = read_yolo(kept)
                n_dropped_files += 1
            if r["has_pseudo_labels"] == "1":
                assert s == "train", f"pseudo labels on a {s} image: {r['image_id']}"
                extra = read_yolo(pseudo_dir() / "labels" / f"{r['image_id']}.txt")
                n_pseudo += len(extra)
                boxes += extra
            write_yolo(out / "labels" / s / f"{r['image_id']}.txt", boxes)
    if any(r["has_pseudo_labels"] == "1" and r["split"] != "train" for r in rows):
        raise SystemExit("BUG: pseudo labels flagged on a non-train image")
    names_map = dict(enumerate(names()))
    (out / "data.yaml").write_text(yaml.safe_dump(
        {"train": "images/train", "val": "images/val", "test": "images/test",
         "names": names_map}, sort_keys=False), encoding="utf-8")
    (out / "data_T2.yaml").write_text(yaml.safe_dump(
        {"train": "images/train", "val": "images/test_T2", "test": "images/test_T2",
         "names": names_map}, sort_keys=False), encoding="utf-8")
    mdir = out / "manifests"
    mdir.mkdir(parents=True, exist_ok=True)
    for f in list(path("manifests_dir").glob("*.csv")) + [path("lock_file")]:
        if f.exists() and f.resolve() != (mdir / f.name).resolve():
            shutil.copy2(f, mdir / f.name)
    log.info("built %d images (%d pseudo boxes, %d B1-relabelled images in train) into %s",
             len(rows), n_pseudo, n_dropped_files, out)
    if a.zip:
        z = shutil.make_archive(str(out), "zip", root_dir=out)
        log.info("wrote %s", z)
    if a.labels_zip:
        write_labels_zip(out, resolve_path(a.labels_zip))


def write_labels_zip(out: Path, dest: Path) -> None:
    import zipfile

    dest.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for f in out.rglob("*"):
            relp = f.relative_to(out)
            if f.is_file() and relp.parts[0] != "images" and f.suffix != ".cache":
                z.write(f, relp.as_posix())
                n += 1
    log.info("wrote %s (%d files, %.1f MB, no images)", dest, n, dest.stat().st_size / 1e6)


if __name__ == "__main__":
    main()
