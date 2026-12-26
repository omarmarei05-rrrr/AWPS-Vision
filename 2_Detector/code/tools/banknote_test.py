"""Build the locked real-photo banknote-test (D56) from Roboflow candidates. Evaluation only.

Only the valid/test splits of each export are used (Roboflow augments train only), so labels are
unaugmented; the "Stretch to 640" export images are replaced by the uploaded originals (long side
<= 1280). Real-photo rule, fixed before looking at the results:
  * drop 1080x1080 originals (size of the composite generator seen in egypt-banknote-b3jlr), and
    originals with max side < 600 (web thumbnails / scans)
  * drop names of web/stock images: 'images', 'download', 'stock', 'alamy', 'shutterstock', or a
    name stem longer than 40 characters
  * drop images with a coin class ('* m' in ykioa = metal) or the ambiguous 'one pound'
  * drop images with a box < 2% of the image area (digit boxes instead of note boxes; added after
    the spot check, D56)
All remaining note classes -> banknote (id 34). Then pHash dedupe (Hamming <= near_dup_hamming)
inside the set, against the composite training set and against all our splits (--manifests).

    python -m tools.banknote_test --cand C:/AWPS_cache/phase2a/bn_test_cand --out C:/AWPS_cache/phase2a/banknote_test \
        --composite C:/AWPS_cache/phase2a/rf_egp_currency/export [--manifests DIR]
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np

from pipeline.fetch_roboflow import API, RF_SUFFIX, api_key
from pipeline.common import _session, pipeline_config

# banknote-8nh4c-d8ctj was a candidate but is excluded: its boxes mark the value digits, not the
# note (66/72 kept images had a box < 2% of the image, spot check 2026-10-11).
PROJECTS = {"egyptian-banknote00-ykioa": "shahd-ecgvq", "moneyyyyyyy": "shahd-ecgvq"}
WEB = re.compile(r"images|download|stock|alamy|shutterstock", re.I)
BANKNOTE = 34


def search_all(slug: str) -> dict[str, list[dict]]:
    s, k = _session(), api_key()
    by, off, total = {}, 0, None
    while total is None or off < total:
        d = s.post(f"{API}/{slug}/search", params={"api_key": k}, timeout=180,
                   json={"limit": 250, "offset": off, "fields": ["id", "name", "owner", "width", "height"]}).json()
        total = d["total"]
        for x in d["results"]:
            by.setdefault(x["name"].replace(" ", "-"), []).append(x)
        off += 250
        time.sleep(1)
    return by


def phash_u64(im) -> int:
    import imagehash
    return int(str(imagehash.phash(im.convert("RGB"), hash_size=8)), 16)


def hamming(a: np.ndarray, b: int) -> np.ndarray:
    x = np.bitwise_xor(a, np.uint64(b))
    return np.array([bin(int(v)).count("1") for v in x])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cand", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--composite", required=True)
    ap.add_argument("--manifests", default="", help="dir with <split>.csv manifests (phash column)")
    a = ap.parse_args(argv)
    from PIL import Image, ImageOps

    thr = pipeline_config()["validate"]["near_dup_hamming"]
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    s = _session()
    why, rows = Counter(), []
    for proj, ws in PROJECTS.items():
        root = Path(a.cand) / proj / "export"
        import yaml
        names = yaml.safe_load(open(root / "data.yaml"))["names"]
        bad = {i for i, n in enumerate(names) if n.endswith(" m") or n == "one pound"}
        by = search_all(f"{ws}/{proj}")
        for split in ("valid", "test"):
            for img in sorted((root / split / "images").glob("*")):
                m = RF_SUFFIX.match(img.name)
                orig = f"{m['stem']}.{m['ext']}" if m else None
                hits = by.get(orig or "", [])
                lbl = root / split / "labels" / f"{img.stem}.txt"
                cls = [int(l.split()[0]) for l in lbl.read_text().splitlines() if l.strip()] if lbl.exists() else []
                if len(hits) != 1:
                    why["no unique original"] += 1; continue
                h = hits[0]
                if (h["width"], h["height"]) == (1080, 1080):
                    why["1080x1080 composite size"] += 1; continue
                if max(h["width"], h["height"]) < 600:
                    why["max side < 600"] += 1; continue
                if WEB.search(m["stem"]) or len(m["stem"]) > 40:
                    why["web/stock name"] += 1; continue
                if not cls:
                    why["no boxes"] += 1; continue
                if bad & set(cls):
                    why["coin / ambiguous class"] += 1; continue
                iid = f"bn_{proj[:12]}_{h['id']}"
                cache = Path(a.cand) / "_originals" / f"{iid}.jpg"   # re-runs only redo the dedupe
                if not cache.exists():
                    cache.parent.mkdir(exist_ok=True)
                    r = s.get(f"https://source.roboflow.com/{h['owner']}/{h['id']}/original.jpg", timeout=120)
                    im = ImageOps.exif_transpose(Image.open(io.BytesIO(r.content))).convert("RGB")
                    im.thumbnail((1280, 1280))
                    im.save(cache, quality=92)
                im = Image.open(cache).convert("RGB")
                im.save(out / "images" / f"{iid}.jpg", quality=95)
                lines = []
                for l in lbl.read_text().splitlines():
                    v = l.split()
                    if not v:
                        continue
                    c = [float(x) for x in v[1:]]
                    if len(c) > 4:
                        xs, ys = c[0::2], c[1::2]
                        c = [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)]
                    lines.append(f"{BANKNOTE} " + " ".join(f"{x:.6f}" for x in c[:4]))
                if any(float(l.split()[3]) * float(l.split()[4]) < 0.02 for l in lines):
                    why["box < 2% of image (digit box)"] += 1
                    (out / "images" / f"{iid}.jpg").unlink()
                    continue
                (out / "labels" / f"{iid}.txt").write_text("\n".join(lines) + "\n")
                rows.append({"image_id": iid, "project": proj, "rf_split": split, "rf_id": h["id"],
                             "orig_name": orig, "width": im.width, "height": im.height,
                             "n_boxes": len(lines), "phash": f"{phash_u64(im):016x}"})
    # --- dedupe ---------------------------------------------------------------------------------
    comp = []
    for p in Path(a.composite).rglob("images/*.jpg"):
        with Image.open(p) as im:
            comp.append(phash_u64(im))
    comp = np.array(comp, dtype=np.uint64)
    ours = []
    if a.manifests:
        for f in Path(a.manifests).glob("*.csv"):
            for r in csv.DictReader(open(f, encoding="utf-8")):
                if r.get("phash"):
                    ours.append(int(r["phash"], 16))
    ours = np.array(ours, dtype=np.uint64)
    kept, seen = [], np.zeros(0, dtype=np.uint64)
    for r in rows:
        h = int(r["phash"], 16)
        reason = None
        if len(seen) and hamming(seen, h).min() <= thr:
            reason = "near-dup inside test"
        elif len(comp) and hamming(comp, h).min() <= thr:
            reason = "near-dup of composite train set"
        elif len(ours) and hamming(ours, h).min() <= thr:
            reason = "near-dup of our splits"
        if reason:
            why[reason] += 1
            (out / "images" / f"{r['image_id']}.jpg").unlink()
            (out / "labels" / f"{r['image_id']}.txt").unlink()
            continue
        seen = np.append(seen, np.uint64(h))
        kept.append(r)
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(kept[0]))
        w.writeheader(); w.writerows(kept)
    rep = {"kept_images": len(kept), "kept_boxes": sum(r["n_boxes"] for r in kept),
           "per_project": dict(Counter(r["project"] for r in kept)), "dropped": dict(why),
           "checked_against_our_splits": bool(len(ours)), "our_split_hashes": int(len(ours)),
           "composite_hashes": int(len(comp)), "hamming_threshold": thr}
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
