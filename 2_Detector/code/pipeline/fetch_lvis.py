"""Download LVIS v1 annotations (images are COCO 2017 images; fetch_coco provides them).

    python -m pipeline.fetch_lvis [--val-only]
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

from pipeline.common import download, raw_dir, record_checksum, require_verified, setup_logging

log = setup_logging("fetch_lvis")
SOURCE = "lvis_v1"
BASE = "https://dl.fbaipublicfiles.com/LVIS"
FILES = {"val": f"{BASE}/lvis_v1_val.json.zip", "train": f"{BASE}/lvis_v1_train.json.zip"}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--val-only", action="store_true")
    a = ap.parse_args(argv)
    require_verified(SOURCE)
    out = raw_dir(SOURCE)
    for key in (["val"] if a.val_only else ["val", "train"]):
        url = FILES[key]
        z = download(url, out / Path(url).name)
        record_checksum(SOURCE, z, url)
        if not (out / f"lvis_v1_{key}.json").exists():
            with zipfile.ZipFile(z) as zf:
                zf.extractall(out)
        log.info("lvis %s ready", key)


if __name__ == "__main__":
    main()
