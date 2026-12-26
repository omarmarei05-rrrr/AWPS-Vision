"""Download RDD2022 from its official figshare record (13.26 GB zip) and extract annotations
+ only the images that contain a pothole (D40).

    python -m pipeline.fetch_rdd2022

The per-country S3 links in the GitHub README return HTTP 403 (checked 2026-09-28); figshare
record 21431547 is the maintained mirror. Its published layout (Directory_Structure file) is
<Country>/train/{annotations/xmls,images}; the zip may also nest one zip per country - both
layouts are handled. Countries are filtered by config (China_Drone = top-down view, excluded).
"""

from __future__ import annotations

import argparse
import io
import re
import zipfile
from pathlib import PurePosixPath

from pipeline.common import (
    download, finish_archive, pipeline_config, raw_dir, record_checksum, require_verified,
    setup_logging,
)

log = setup_logging("fetch_rdd2022")
SOURCE = "rdd2022"
URL = "https://ndownloader.figshare.com/files/38030910"
SIZE = 13264172619
POTHOLE = re.compile(rb"<name>\s*D40\s*</name>")


def extract_potholes(zf: zipfile.ZipFile, countries: set[str], out) -> int:
    names = zf.namelist()
    imgs = {PurePosixPath(n).stem: n for n in names if n.lower().endswith(".jpg")}
    n = 0
    for x in (m for m in names if m.lower().endswith(".xml")):
        parts = PurePosixPath(x).parts
        country = next((p for p in parts if p in countries), None)
        if country is None:
            continue
        data = zf.read(x)
        stem = PurePosixPath(x).stem
        if not POTHOLE.search(data) or stem not in imgs:
            continue
        for member, blob in ((x, data), (imgs[stem], None)):
            dest = out / "extracted" / country / PurePosixPath(member).parent.name / \
                PurePosixPath(member).name
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(blob if blob is not None else zf.read(member))
        n += 1
    return n


def main(argv=None) -> None:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args(argv)
    require_verified(SOURCE)
    countries = set(pipeline_config()["sources"][SOURCE]["countries"])
    out = raw_dir(SOURCE)
    marker = out / ".extracted_potholes"
    if marker.exists():
        log.info("pothole images already extracted")
        return
    z = download(URL, out / "RDD2022_released_through_CRDDC2022.zip", expected_size=SIZE)
    record_checksum(SOURCE, z, URL)
    total = 0
    with zipfile.ZipFile(z) as outer:
        inner = [n for n in outer.namelist() if n.lower().endswith(".zip")]
        total += extract_potholes(outer, countries, out)
        for name in inner:
            if not any(c in name for c in countries):
                continue
            with outer.open(name) as f, zipfile.ZipFile(io.BytesIO(f.read())) as zf:
                total += extract_potholes(zf, countries, out)
            log.info("%s done (running total %d)", name, total)
    log.info("extracted %d pothole images (countries: %s)", total, sorted(countries))
    marker.touch()
    finish_archive(z)


if __name__ == "__main__":
    main()
