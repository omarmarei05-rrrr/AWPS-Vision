"""Download CDSet (Zenodo 8289874, CC BY 4.0) and extract its YOLO-format part.

    python -m pipeline.fetch_cdset

Only CDSet/dataset_YOLO_format_3434/ (images + labels, classes: 0 crosswalk, 1 guide_arrows)
is extracted; the 1,770-image binary (classification) test set has no boxes and is skipped.
Frames come from dashcam videos; the file-name prefix is used as the group id by
convert_yolo_folder --group-regex so frames of one video never cross splits.
"""

from __future__ import annotations

import argparse
import zipfile

from pipeline.common import (
    download, finish_archive, raw_dir, record_checksum, require_verified, setup_logging,
)

log = setup_logging("fetch_cdset")
SOURCE = "cdset"
URL = "https://zenodo.org/records/8289874/files/CDSet.zip?download=1"
SIZE = 1105880952
PREFIX = "CDSet/dataset_YOLO_format_3434/"


def main(argv=None) -> None:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args(argv)
    require_verified(SOURCE)
    out = raw_dir(SOURCE)
    marker = out / ".extracted"
    if not marker.exists():
        z = download(URL, out / "CDSet.zip", expected_size=SIZE)
        record_checksum(SOURCE, z, URL)
        with zipfile.ZipFile(z) as zf:
            members = [m for m in zf.namelist() if m.startswith(PREFIX)]
            zf.extractall(out, members=members)
        (out / "labels.txt").write_text("crosswalk\nguide_arrows\n", encoding="utf-8")
        marker.touch()
        finish_archive(z)
    log.info("cdset ready")


if __name__ == "__main__":
    main()
