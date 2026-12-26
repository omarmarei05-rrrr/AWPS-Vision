"""Download a few Objects365 v2 image patches + the annotation json (never the full 712 GB).

    python -m pipeline.fetch_objects365

Uses the Objects365 *val* split by default: its json is 269 MB (loads in Colab RAM) while the
train json is multi-GB. Objects365 val is unrelated to our own splits. Patches are chosen in
config/pipeline.yaml -> sources.objects365_v2.{split, patches}. Same mirror as the Ultralytics
Objects365.yaml download script.
"""

from __future__ import annotations

import argparse
import tarfile

from pipeline.common import (
    download, finish_archive, pipeline_config, raw_dir, record_checksum, require_verified,
    setup_logging,
)

log = setup_logging("fetch_objects365")
SOURCE = "objects365_v2"
BASE = "https://dorc.ks3-cn-beijing.ksyun.com/data-set/2020Objects365%E6%95%B0%E6%8D%AE%E9%9B%86"


def patch_url(split: str, i: int) -> str:
    if split == "val":
        return f"{BASE}/val/images/{'v1' if i <= 15 else 'v2'}/patch{i}.tar.gz"
    return f"{BASE}/train/patch{i}.tar.gz"


def main(argv=None) -> None:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args(argv)
    require_verified(SOURCE)
    oc = pipeline_config()["sources"][SOURCE]
    split = oc.get("split", "val")
    out = raw_dir(SOURCE)
    if split != "val":
        raise NotImplementedError("train json is multi-GB; stream it with ijson before enabling")
    ann_url = f"{BASE}/val/zhiyuan_objv2_val.json"
    ann = download(ann_url, out / "zhiyuan_objv2_val.json")
    record_checksum(SOURCE, ann, ann_url)
    img_dir = out / "images" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    for i in oc["patches"]:
        url = patch_url(split, i)
        marker = img_dir / f".extracted_patch{i}"
        if not marker.exists():
            tgz = download(url, out / "archives" / f"{split}_patch{i}.tar.gz")
            record_checksum(SOURCE, tgz, url)
            with tarfile.open(tgz) as tf:
                tf.extractall(img_dir, filter="data")
            marker.touch()
            finish_archive(tgz)
        log.info("patch %d ready", i)


if __name__ == "__main__":
    main()
