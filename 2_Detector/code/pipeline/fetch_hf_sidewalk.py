"""Download Hugging Face segments/sidewalk-semantic (gated, CC BY-NC 4.0) for T2.

    python -m pipeline.fetch_hf_sidewalk

Needs HF_TOKEN (read token of an account that accepted the dataset's access conditions) in
.env or the environment (Colab: Secrets panel). Files are pinned to the dataset revision
checked on 2026-09-29 so the T2 set cannot change underneath the lock.
"""

from __future__ import annotations

import argparse
import os

from awps_od.utils.config import path
from pipeline.common import download, raw_dir, record_checksum, require_verified, setup_logging

log = setup_logging("fetch_hf_sidewalk")
SOURCE = "hf_sidewalk_semantic"
REPO = "segments/sidewalk-semantic"
REVISION = "9c33630210cfdc58ab3680f425d44b79c4d03c53"   # sha from the HF API, 2026-09-29
FILES = ["id2label.json", "data/train-00000-of-00001.parquet"]


def main(argv=None) -> None:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args(argv)
    require_verified(SOURCE)
    path("registry")  # loads .env
    token = os.environ.get("HF_TOKEN", "")
    if not token:
        raise SystemExit("HF_TOKEN is empty - see ACTION REQUIRED (Hugging Face access).")
    out = raw_dir(SOURCE)
    for f in FILES:
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{f}"
        p = download(url, out / f, headers={"Authorization": f"Bearer {token}"})
        record_checksum(SOURCE, p, url)
        log.info("%s ready (%d bytes)", f, p.stat().st_size)


if __name__ == "__main__":
    main()
