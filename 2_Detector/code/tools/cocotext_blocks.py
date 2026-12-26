"""COCO-Text v2 words -> `text` blocks per COCO image id (D56). CPU, ~1 min.

    python -m tools.cocotext_blocks --json C:/AWPS_cache/phase2a/cocotext/cocotext.v2.json \
        --out C:/AWPS_cache/phase2a/cocotext_blocks.json
Output: {coco_id: {"w": W, "h": H, "blocks": [[x1, y1, x2, y2], ...]}} for EVERY COCO-Text image
(empty list = image checked, no legible text). Which images get labels (our train split only) is
decided by tools/build_v2p.py.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np

from pipeline.text_blocks import merge_blocks, poly_to_box


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    d = json.load(open(a.json, encoding="utf-8"))
    out, st = {}, Counter()
    for iid, img in d["imgs"].items():
        anns = [d["anns"][str(k)] for k in d["imgToAnns"].get(iid, [])]
        words = np.array([poly_to_box(x["mask"]) if x.get("mask") else
                          [x["bbox"][0], x["bbox"][1], x["bbox"][0] + x["bbox"][2], x["bbox"][1] + x["bbox"][3]]
                          for x in anns]).reshape(-1, 4)
        leg = np.array([x["legibility"] == "legible" for x in anns], bool)
        b = merge_blocks(words, leg)
        out[int(iid)] = {"w": img["width"], "h": img["height"], "blocks": np.round(b, 1).tolist()}
        st["images"] += 1
        st["words"] += len(anns)
        st["legible_words"] += int(leg.sum())
        st["blocks"] += len(b)
        st["images_with_blocks"] += int(len(b) > 0)
    json.dump(out, open(a.out, "w"))
    print(dict(st))


if __name__ == "__main__":
    main()
