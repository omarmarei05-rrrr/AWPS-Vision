"""EvArEST Det_train (377 photos) -> v2-preview images + `text` block labels (D56). CPU.

Word quads -> word boxes -> blocks (pipeline/text_blocks.py); '###' words count as illegible.
Images re-encoded with long side <= 1280 (stage rule). Split by pHash groups (Hamming <= 8 =
same group): 20% of groups -> locked text-test (seed 0), rest -> train. This is Det_train only;
Det_test / test_realworld (OCR never-train) are not touched.

    python -m tools.evarest_prep --raw C:/AWPS_cache/phase2a/evarest_raw/evarest --out C:/AWPS_cache/phase2a/evarest
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from pipeline.common import pipeline_config
from pipeline.text_blocks import merge_blocks, poly_to_box
from tools.currency_bg_check import ham, phash

TEXT = 35


def groups_by_phash(hashes: list[int], thr: int) -> list[int]:
    arr = np.array(hashes, dtype=np.uint64)
    g = list(range(len(hashes)))

    def find(i):
        while g[i] != i:
            g[i] = g[g[i]]
            i = g[i]
        return i
    for i, h in enumerate(hashes):
        for j in np.where(ham(arr[:i], h) <= thr)[0]:
            g[find(i)] = find(int(j))
    return [find(i) for i in range(len(hashes))]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test-frac", type=float, default=0.2)
    a = ap.parse_args(argv)
    from PIL import Image, ImageOps

    raw, out = Path(a.raw), Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    rows, st = [], Counter()
    for line in open(raw / "train.txt", encoding="utf-8"):
        p, ann = line.rstrip("\n").split("\t")
        ann = json.loads(ann)
        name = Path(p).name
        iid = f"evarest_det__{Path(name).stem}"
        with Image.open(raw / "images" / name) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            W0, H0 = im.size
            im.thumbnail((1280, 1280))
            W, H = im.size
            im.save(out / "images" / f"{iid}.jpg", quality=95)
            ph = phash(im)
        s = W / W0
        words = np.array([poly_to_box([c * s for xy in w["points"] for c in xy]) for w in ann]).reshape(-1, 4)
        leg = np.array([w["transcription"] not in ("###", "*", "") for w in ann], bool)
        b = merge_blocks(words, leg)
        b[:, [0, 2]] = b[:, [0, 2]].clip(0, W)
        b[:, [1, 3]] = b[:, [1, 3]].clip(0, H)
        lines = [f"{TEXT} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"
                 for x1, y1, x2, y2 in b if x2 > x1 and y2 > y1]
        (out / "labels" / f"{iid}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        rows.append({"image_id": iid, "source": "evarest_det", "original_path": f"evarest/images/{name}",
                     "width": W, "height": H, "phash": f"{ph:016x}", "n_words": len(ann),
                     "n_blocks": len(lines)})
        st["images"] += 1; st["words"] += len(ann); st["blocks"] += len(lines)
    thr = pipeline_config()["validate"]["near_dup_hamming"]
    grp = groups_by_phash([int(r["phash"], 16) for r in rows], thr)
    ug = sorted(set(grp))
    rng = random.Random(0)
    test_g = set(rng.sample(ug, round(a.test_frac * len(ug))))
    for r, g in zip(rows, grp):
        r["group_id"] = f"evarest_g{g}"
        r["split"] = "test_text" if g in test_g else "train"
        st[r["split"]] += 1
    st["groups"] = len(ug)
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "report.json").write_text(json.dumps(dict(st), indent=1))
    print(dict(st))


if __name__ == "__main__":
    main()
