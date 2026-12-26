"""Background-level duplicate check of the composite currency set against all our splits (D56).

The currency images are banknotes pasted onto photos (often COCO-like). A whole-image pHash misses
a background that is one of our images when the note covers a large part of it, so:
  bg_hash = pHash of the image after the note boxes (+10% margin) are inpainted (OpenCV Telea).
Two stages (pHash alone does not separate: same-background 90th pct ~12 vs nearest other ~12):
  1. candidates = the K nearest of our images by bg_hash with distance <= T1, plus any image with
     whole-image distance <= near_dup_hamming;
  2. verify = NCC of the two images outside the note boxes (bg_ncc) >= T2. Pixels of a candidate
     come from the local val pack or the public COCO / Open Images URL; a candidate whose pixels
     cannot be fetched is a match when bg distance <= 8 (conservative).
Calibration on simulated composites (our val images + a real currency crop pasted at the currency
set's box positions, stretched to 1000x700): stage-1 recall at T1/K, NCC of same vs different
pairs -> T2. Any verified match -> composite image dropped.

    python -m tools.currency_bg_check --currency C:/AWPS_cache/phase2a/rf_egp_currency/export \
        --val-pack C:/AWPS_cache/val_pack --manifests C:/AWPS_cache/phase2a/drive/manifests --out reports/data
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


def boxes_of(lbl: Path) -> list[list[float]]:
    out = []
    for l in lbl.read_text().splitlines() if lbl.exists() else []:
        v = [float(x) for x in l.split()[1:]]
        if len(v) > 4:
            xs, ys = v[0::2], v[1::2]
            v = [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)]
        if v:
            out.append(v[:4])
    return out


def phash(im) -> int:
    import imagehash
    return int(str(imagehash.phash(im.convert("RGB"), hash_size=8)), 16)


def bg_hash(im, boxes, margin: float = 0.1) -> int:
    """pHash after inpainting the normalised cxcywh boxes (+margin) on a 256-px copy."""
    import cv2
    from PIL import Image

    a = np.asarray(im.convert("RGB").resize((256, 256)))
    mask = np.zeros((256, 256), np.uint8)
    for cx, cy, w, h in boxes:
        w, h = w * (1 + margin), h * (1 + margin)
        x1, y1 = int(max(0, (cx - w / 2) * 256)), int(max(0, (cy - h / 2) * 256))
        x2, y2 = int(min(256, (cx + w / 2) * 256 + 1)), int(min(256, (cy + h / 2) * 256 + 1))
        mask[y1:y2, x1:x2] = 255
    a = cv2.inpaint(a, mask, 5, cv2.INPAINT_TELEA)
    return phash(Image.fromarray(a))


def bg_ncc(im, boxes, other, margin: float = 0.1, size: int = 96) -> float:
    """Normalised cross-correlation of the two images outside the note boxes (both stretched to
    size x size, grey). ~1 = same background photo."""
    a = np.asarray(im.convert("L").resize((size, size)), np.float32)
    b = np.asarray(other.convert("L").resize((size, size)), np.float32)
    keep = np.ones((size, size), bool)
    for cx, cy, w, h in boxes:
        w, h = w * (1 + margin), h * (1 + margin)
        keep[int(max(0, (cy - h / 2) * size)):int(min(size, (cy + h / 2) * size + 1)),
             int(max(0, (cx - w / 2) * size)):int(min(size, (cx + w / 2) * size + 1))] = False
    if keep.sum() < 0.1 * size * size:
        return 0.0
    a, b = a[keep] - a[keep].mean(), b[keep] - b[keep].mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))


def ham(arr: np.ndarray, h: int) -> np.ndarray:
    x = np.bitwise_xor(arr, np.uint64(h))
    return np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1)


def currency_items(root: Path):
    for p in sorted(root.rglob("images/*")):
        if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            yield p, boxes_of(p.parent.parent / "labels" / f"{p.stem}.txt")


def load_ours(manifests: list[Path]) -> list[dict]:
    rows = []
    for f in manifests:
        for r in csv.DictReader(open(f, encoding="utf-8")):
            if r.get("phash") and r.get("status", "ok") == "ok":
                rows.append({"image_id": r["image_id"], "split": r.get("split") or f.stem,
                             "source": r["source"], "path": r.get("original_path", ""),
                             "group": r.get("group_id") or r["image_id"], "phash": int(r["phash"], 16)})
    return rows


def public_url(r: dict) -> str | None:
    p = r["path"]
    if r["source"] == "coco2017" and p.startswith("coco2017/"):
        return "http://images.cocodataset.org/" + p.split("/", 1)[1]
    if r["source"] == "openimages_v7" and p.startswith("openimages_v7/"):
        return "https://s3.amazonaws.com/open-images-dataset/" + p.split("/", 1)[1]
    return None


class Pixels:
    """Our image by row: local val pack first, else public URL (cached on disk), else None."""

    def __init__(self, val_pack: Path, cache: Path):
        from pipeline.common import _session
        self.val = {f.stem: f for f in (val_pack / "images" / "val").iterdir()}
        self.cache = cache
        cache.mkdir(parents=True, exist_ok=True)
        self.s = _session()
        self.fetched = self.failed = 0

    def get(self, r: dict):
        from PIL import Image
        loc = self.val.get(r["image_id"]) if r["split"] == "val" else None
        if loc:
            return Image.open(loc)
        f = self.cache / f"{r['image_id']}.jpg"
        if not f.exists():
            url = public_url(r)
            if not url:
                return None
            try:
                resp = self.s.get(url, timeout=60)
                resp.raise_for_status()
                f.write_bytes(resp.content)
                self.fetched += 1
            except Exception:  # noqa: BLE001
                self.failed += 1
                return None
        return Image.open(f)


def simulate(items, val_pack: Path, n: int, seed: int = 0):
    """Simulated composites: (composite, boxes, val rows, own index) from local val images."""
    from PIL import Image

    rng = random.Random(seed)
    ours = load_ours([val_pack / "manifests" / "val.csv"])
    donors = rng.sample([x for x in items if x[1]], n)
    for k, (dp, dboxes) in zip(rng.sample(range(len(ours)), n), donors):
        img = next((val_pack / "images" / "val").glob(f"{ours[k]['image_id']}.*"))
        with Image.open(img) as bg, Image.open(dp) as donor:
            bg = bg.convert("RGB").resize((1000, 700))
            donor = donor.convert("RGB")
            cx, cy, w, h = dboxes[0]
            W, H = donor.size
            crop = donor.crop((int((cx - w / 2) * W), int((cy - h / 2) * H),
                               int((cx + w / 2) * W), int((cy + h / 2) * H)))
            bg.paste(crop.resize((max(8, int(w * 1000)), max(8, int(h * 700)))),
                     (max(0, int((cx - w / 2) * 1000)), max(0, int((cy - h / 2) * 700))))
        yield bg, [dboxes[0]], ours, k


def calibrate(items, val_pack: Path, n: int, t1: int, k_top: int) -> dict:
    from PIL import Image

    same_d, in_top, ncc_same, ncc_diff = [], [], [], []
    arr = None
    for comp, boxes, ours, own in simulate(items, val_pack, n):
        if arr is None:
            arr = np.array([r["phash"] for r in ours], dtype=np.uint64)
        d = ham(arr, bg_hash(comp, boxes))
        order = np.argsort(d, kind="stable")[:k_top]
        same_d.append(int(d[own]))
        in_top.append(bool(own in order and d[own] <= t1))

        def img(j):
            return Image.open(next((val_pack / "images" / "val").glob(f"{ours[j]['image_id']}.*")))
        ncc_same.append(bg_ncc(comp, boxes, img(own)))
        for j in order:
            if ours[j]["group"] != ours[own]["group"] and d[j] <= t1:
                ncc_diff.append(bg_ncc(comp, boxes, img(j)))
    ncc_same, ncc_diff = np.array(ncc_same), np.array(ncc_diff)
    t2 = float(np.round(min(np.percentile(ncc_same, 1), 0.9), 2))
    return {"n": n, "T1": t1, "K": k_top, "stage1_recall": float(np.mean(in_top)),
            "same_bg_dist_pct": {p: float(np.percentile(same_d, p)) for p in (50, 90, 99)},
            "ncc_same_pct": {p: float(np.percentile(ncc_same, p)) for p in (1, 5, 50)},
            "ncc_diff_pct": {p: float(np.percentile(ncc_diff, p)) for p in (50, 99, 100)} if len(ncc_diff) else {},
            "n_diff_candidates": int(len(ncc_diff)), "T2": t2,
            "stage2_recall": float((ncc_same >= t2).mean()),
            "false_match_rate": float((ncc_diff >= t2).mean()) if len(ncc_diff) else 0.0}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--currency", required=True)
    ap.add_argument("--val-pack", required=True)
    ap.add_argument("--manifests", default="", help="dir with all split manifests (default: val only)")
    ap.add_argument("--out", default="reports/data")
    ap.add_argument("--cache", default="C:/AWPS_cache/phase2a/bgcheck_cache")
    ap.add_argument("--n-calib", type=int, default=300)
    ap.add_argument("--t1", type=int, default=16)
    ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args(argv)
    from PIL import Image

    items = list(currency_items(Path(a.currency)))
    cal = calibrate(items, Path(a.val_pack), a.n_calib, a.t1, a.k)
    print("calibration", json.dumps(cal), flush=True)
    whole_thr = pipeline_config()["validate"]["near_dup_hamming"]
    srcs = sorted(Path(a.manifests).glob("*.csv")) if a.manifests else [Path(a.val_pack) / "manifests" / "val.csv"]
    ours = load_ours(srcs)
    arr = np.array([r["phash"] for r in ours], dtype=np.uint64)
    px = Pixels(Path(a.val_pack), Path(a.cache))
    # stage 1 for every image, then fetch the unique candidates in parallel, then verify
    stage1 = []
    for p, boxes in items:
        with Image.open(p) as im:
            im = im.convert("RGB")
        db, dw = ham(arr, bg_hash(im, boxes)), ham(arr, phash(im))
        cand = [int(j) for j in np.argsort(db, kind="stable")[:a.k] if db[j] <= a.t1]
        cand += [int(j) for j in np.where(dw <= whole_thr)[0] if j not in cand]
        stage1.append((cand, {j: int(db[j]) for j in cand}))
    uniq = sorted({j for c, _ in stage1 for j in c if ours[j]["split"] != "val"})
    print("stage 1 done:", sum(len(c) for c, _ in stage1), "candidates,", len(uniq), "unique non-val", flush=True)
    from concurrent.futures import ThreadPoolExecutor

    def prefetch(j):
        im = px.get(ours[j])
        if im is not None:
            im.close()
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(prefetch, uniq))
    print("prefetch done: fetched", px.fetched, "failed", px.failed, flush=True)
    res = []
    for n, ((p, boxes), (cand, dbc)) in enumerate(zip(items, stage1)):
        with Image.open(p) as im:
            im = im.convert("RGB")
        db = dbc
        match, how, best = None, "", 0.0
        for j in cand:
            other = px.get(ours[j])
            if other is None:
                if db[j] <= 8:
                    match, how = j, "unverifiable_bg<=8"
                    break
                continue
            with other:
                v = bg_ncc(im, boxes, other)
            best = max(best, v)
            if v >= cal["T2"]:
                match, how = j, "ncc"
                break
        res.append({"file": p.name, "rf_split": p.parent.parent.name, "n_cand": len(cand),
                    "best_ncc": round(best, 3), "drop": int(match is not None), "how": how,
                    "match_id": ours[match]["image_id"] if match is not None else "",
                    "match_split": ours[match]["split"] if match is not None else ""})
        if n % 250 == 0:
            print(n, "fetched", px.fetched, "failed", px.failed, flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "currency_bg_check.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0]))
        w.writeheader()
        w.writerows(res)
    rep = {"calibration": cal, "whole_image_threshold": whole_thr, "our_images": len(ours),
           "manifests": [f.name for f in srcs], "images": len(res), "dropped": sum(r["drop"] for r in res),
           "dropped_by_split": dict(Counter(r["match_split"] for r in res if r["drop"])),
           "dropped_by_how": dict(Counter(r["how"] for r in res if r["drop"])),
           "candidates_checked": sum(r["n_cand"] for r in res), "fetched": px.fetched,
           "fetch_failed": px.failed}
    (out / "currency_bg_check.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
