"""Automated quality control over the harmonized dataset. Quarantines, never deletes.

    python -m pipeline.validate [--workers 8] [--pretrain-ref]

For every manifest row (datasets/manifests/all.csv) + harmonized label:
  image   : unreadable/corrupt, too small, size mismatch vs manifest, sha256, pHash,
            blur (Laplacian variance) and low-light tags
  labels  : missing label file, empty label file (legit hard negative - counted and listed),
            malformed lines, invalid class ids, out-of-range / zero / negative boxes,
            boxes thinner than min_box_side_px, extreme aspect ratios
  pairs   : label files without an image (orphans)
  dataset : exact duplicates (sha256, across ALL sources) and near-duplicates (pHash Hamming
            distance <= near_dup_hamming). Near-duplicate clusters become one group_id so the
            split can never separate them. With --pretrain-ref every image is also compared
            against all COCO train2017 images (yolo26n.pt pretraining set): matches are forced
            to train only.

Fixable label problems (clip, drop bad box) are fixed in place and the ORIGINAL label file is
copied to work_dir/quarantine/labels first. Unfixable images get manifest status != ok and are
listed in reports/validation_issues.csv. Nothing is deleted.
Outputs: updated manifest, reports/validation_report.md, reports/validation_issues.csv,
reports/near_dup_pairs/*.jpg (calibration pairs around the threshold).
"""

from __future__ import annotations

import argparse
import random
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from awps_od.utils.classes import names
from awps_od.utils.config import path, rel
from pipeline.common import (
    MANIFEST_COLUMNS, Box, harmonized_dir, parse_yolo_line, pipeline_config, raw_dir,
    read_csv, setup_logging, sha256_file, split_list, join_list, write_csv, write_yolo,
)

log = setup_logging("validate")
STATUS_PRIORITY = {"T2": 0, "coco_val2017": 1, "coco_train2017": 2, "": 3}


def image_path(row: dict) -> Path:
    return path("raw_dir") / row["original_path"]


# --------------------------------------------------------------------------- per-image work
def image_facts(p: Path, vcfg: dict) -> dict:
    """The expensive, label-independent part of the check (cached across Colab sessions)."""
    import cv2
    import imagehash
    from PIL import Image

    try:
        with Image.open(p) as im:
            im.verify()
        with Image.open(p) as im:
            im = im.convert("RGB")
            W, H = im.size
            ph = str(imagehash.phash(im, hash_size=vcfg["phash_hash_size"]))
            gray = np.asarray(im.convert("L"))
    except FileNotFoundError:
        return {"error": ["missing_image", str(p)]}
    except Exception as e:  # noqa: BLE001
        return {"error": ["corrupt_image", f"{type(e).__name__}: {e}"]}
    lq = vcfg["low_quality"]
    return {"phash": ph, "sha256": sha256_file(p), "width": W, "height": H,
            "blur": bool(cv2.Laplacian(gray, cv2.CV_64F).var() < lq["min_laplacian_var"]),
            "lowlight": bool(gray.mean() < lq["dark_mean"])}


def cache_key(row: dict) -> str:
    p = image_path(row)
    return f"{row['original_path']}|{p.stat().st_size if p.exists() else -1}"


def check_image(args: tuple) -> dict:
    """Runs in a worker process. Returns a result dict; never raises."""
    row, vcfg, n_classes, facts = args
    res = {"image_id": row["image_id"], "issues": [], "fixes": [], "tags": set(split_list(row["tags"]))}
    p = image_path(row)
    if facts is None or "error" in facts:
        facts = image_facts(p, vcfg)
    res["facts"] = facts
    if "error" in facts:
        res["issues"].append(tuple(facts["error"]))
        return res
    W, H = facts["width"], facts["height"]
    res["phash"], res["sha256"], res["width"], res["height"] = facts["phash"], facts["sha256"], W, H
    if (str(W), str(H)) != (str(row["width"]), str(row["height"])):
        res["issues"].append(("size_mismatch_fixed", f"manifest {row['width']}x{row['height']} vs {W}x{H}"))
    if min(W, H) < vcfg["min_image_side"]:
        res["issues"].append(("too_small", f"{W}x{H}"))
    if facts["blur"]:
        res["tags"].add("blur")
    if facts["lowlight"]:
        res["tags"].add("lowlight")

    lab = harmonized_dir() / "labels" / f"{row['image_id']}.txt"
    if not lab.exists():
        res["issues"].append(("image_without_label", ""))
        return res
    text = lab.read_text(encoding="utf-8")
    lines = [l for l in text.splitlines() if l.strip()]
    if not lines:
        res["empty_label"] = True
    kept: list[Box] = []
    changed = False
    min_px, max_ar = vcfg["min_box_side_px"], vcfg["max_aspect_ratio"]
    for l in lines:
        try:
            b = parse_yolo_line(l)
        except ValueError as e:
            res["fixes"].append(("malformed_line", f"{l!r}: {e}"))
            changed = True
            continue
        if not 0 <= b.cls < n_classes:
            res["fixes"].append(("invalid_class_id", l))
            changed = True
            continue
        if b.w <= 0 or b.h <= 0:
            res["fixes"].append(("nonpositive_box", l))
            changed = True
            continue
        ox1, oy1, ox2, oy2 = b.cx - b.w / 2, b.cy - b.h / 2, b.cx + b.w / 2, b.cy + b.h / 2
        x1, y1, x2, y2 = max(0.0, ox1), max(0.0, oy1), min(1.0, ox2), min(1.0, oy2)
        # 6-decimal label rounding puts edge-touching boxes ~1e-6 outside [0, 1]: not an error
        if max(-ox1, -oy1, ox2 - 1, oy2 - 1) > 1e-5:
            if x2 <= x1 or y2 <= y1:
                res["fixes"].append(("box_outside_image", l))
                changed = True
                continue
            res["fixes"].append(("box_clipped", l))
            changed = True
            b = Box(b.cls, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
        wpx, hpx = b.w * W, b.h * H
        if min(wpx, hpx) < min_px:
            res["fixes"].append(("tiny_box", f"{l} ({wpx:.1f}x{hpx:.1f}px)"))
            changed = True
            continue
        if max(wpx / hpx, hpx / wpx) > max_ar:
            res["fixes"].append(("extreme_aspect", l))
            changed = True
            continue
        kept.append(b)
    if changed:
        qdir = path("work_dir") / "quarantine" / "labels"
        qdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(lab, qdir / lab.name)
        write_yolo(lab, kept)
    res["n_boxes"] = len(kept)
    res["empty_after_fix"] = bool(lines) and not kept
    return res


def run_checks(rows: list[dict], vcfg: dict, n_classes: int, workers: int,
               chunk: int = 4000) -> list[dict]:
    """check_image over all rows. Image facts are cached in work_dir/image_facts.jsonl (and
    mirrored to $AWPS_STAGE_DIR after every chunk), so a Colab disconnect loses < 1 chunk."""
    import json
    import os

    cache_f = path("work_dir") / "image_facts.jsonl"
    stage = os.environ.get("AWPS_STAGE_DIR", "")
    mirror = Path(stage) / "image_facts.jsonl" if stage else None
    if mirror and mirror.exists() and not cache_f.exists():
        cache_f.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(mirror, cache_f)
    cache: dict[str, dict] = {}
    if cache_f.exists():
        for line in cache_f.read_text(encoding="utf-8").splitlines():
            try:
                k, v = json.loads(line)
                cache[k] = v
            except ValueError:
                pass                       # torn last line after a disconnect
    keys = [cache_key(r) for r in rows]
    log.info("image facts cached for %d of %d images", sum(k in cache for k in keys), len(rows))
    results = []
    with ProcessPoolExecutor(workers) as ex:
        for i in range(0, len(rows), chunk):
            part = [(r, vcfg, n_classes, cache.get(k)) for r, k in zip(rows[i:i + chunk], keys[i:i + chunk])]
            out = list(ex.map(check_image, part, chunksize=32))
            new = [(k, res["facts"]) for k, res in zip(keys[i:i + chunk], out)
                   if k not in cache and "error" not in res["facts"]]
            if new:
                with open(cache_f, "a", encoding="utf-8") as f:
                    f.writelines(json.dumps(x) + "\n" for x in new)
                cache.update(new)
                if mirror:
                    shutil.copyfile(cache_f, mirror)
            results += out
            log.info("checked %d / %d images", min(i + chunk, len(rows)), len(rows))
    return results


# --------------------------------------------------------------------------- near-duplicates
def hashes_to_u64(hexes: list[str]) -> np.ndarray:
    return np.array([int(h, 16) for h in hexes], dtype=np.uint64)


def hamming_pairs(a: np.ndarray, b: np.ndarray | None, thr: int, chunk: int = 2048):
    """Yield (i, j, d) with Hamming distance <= thr. b=None compares a with itself (i<j)."""
    same = b is None
    b = a if same else b
    for s in range(0, len(a), chunk):
        x = a[s:s + chunk, None] ^ b[None, :]
        d = np.bitwise_count(x)
        ii, jj = np.nonzero(d <= thr)
        for i, j in zip(ii, jj):
            i = int(i) + s
            if same and j <= i:
                continue
            yield i, int(j), int(d[i - s, j])


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def save_pair(a: Path, b: Path, out: Path, caption: str) -> None:
    from PIL import Image, ImageDraw

    ims = []
    for p in (a, b):
        with Image.open(p) as im:
            im = im.convert("RGB")
            im.thumbnail((320, 320))
            ims.append(im)
    canvas = Image.new("RGB", (660, 350), "white")
    canvas.paste(ims[0], (5, 25))
    canvas.paste(ims[1], (335, 25))
    ImageDraw.Draw(canvas).text((5, 5), caption, fill="black")
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, quality=85)


def pretrain_reference(vcfg: dict, workers: int) -> tuple[list[str], np.ndarray]:
    """pHash every COCO train2017 image (cached in work_dir/coco_train2017_phash.csv)."""
    cache = path("work_dir") / "coco_train2017_phash.csv"
    if cache.exists():
        rows = read_csv(cache)
    else:
        files = sorted((raw_dir("coco2017") / "train2017").glob("*.jpg"))
        with ProcessPoolExecutor(workers) as ex:
            hs = list(ex.map(_phash_file, [(f, vcfg["phash_hash_size"]) for f in files],
                             chunksize=64))
        rows = [{"file": f.name, "phash": h} for f, h in zip(files, hs) if h]
        write_csv(cache, rows, ["file", "phash"])
    return [r["file"] for r in rows], hashes_to_u64([r["phash"] for r in rows])


def _phash_file(args):
    f, size = args
    import imagehash
    from PIL import Image
    try:
        with Image.open(f) as im:
            return str(imagehash.phash(im.convert("RGB"), hash_size=size))
    except Exception:  # noqa: BLE001
        return ""


# --------------------------------------------------------------------------- calibration
TRANSFORMS = {
    "resize_50pct": lambda im: im.resize((max(1, im.width // 2), max(1, im.height // 2))),
    "jpeg_q40": None,  # handled below (needs a round-trip through bytes)
    "crop_5pct_border": lambda im: im.crop((int(im.width * .05), int(im.height * .05),
                                            int(im.width * .95), int(im.height * .95))),
    "brightness_+25pct": lambda im: __import__("PIL.ImageEnhance", fromlist=["x"])
    .Brightness(im).enhance(1.25),
    "crop_15pct_border": lambda im: im.crop((int(im.width * .15), int(im.height * .15),
                                             int(im.width * .85), int(im.height * .85))),
}


def calibrate(ok: list[dict], H: np.ndarray, n: int, size: int, seed: int, pair_dir: Path):
    """Hamming distance of real images vs transformed copies of themselves (what a near-duplicate
    looks like) and vs other images (what distinct photos look like)."""
    import io

    import imagehash
    from PIL import Image

    rng = random.Random(seed)
    pick = rng.sample(range(len(ok)), min(n, len(ok)))
    dists: dict[str, list[int]] = defaultdict(list)
    examples = []
    for k, i in enumerate(pick):
        with Image.open(image_path(ok[i])) as im:
            im = im.convert("RGB")
            base = imagehash.phash(im, hash_size=size)
            for name, fn in TRANSFORMS.items():
                if name == "jpeg_q40":
                    buf = io.BytesIO()
                    im.save(buf, "JPEG", quality=40)
                    t = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
                else:
                    t = fn(im)
                d = base - imagehash.phash(t, hash_size=size)
                dists[name].append(int(d))
                if k < 2 and name in ("crop_5pct_border", "crop_15pct_border"):
                    tp = pair_dir / f"pairs_transform_{name}_{k}.jpg"
                    tmp = pair_dir / f"_tmp_{k}.jpg"
                    pair_dir.mkdir(parents=True, exist_ok=True)
                    t.save(tmp)
                    save_pair(image_path(ok[i]), tmp, tp, f"{name}: d={d}")
                    tmp.unlink()
                    examples.append((name, int(d), tp))
    m = len(H)
    idx_a = np.array([rng.randrange(m) for _ in range(20000)])
    idx_b = np.array([rng.randrange(m) for _ in range(20000)])
    keep = idx_a != idx_b
    distinct = np.bitwise_count(H[idx_a[keep]] ^ H[idx_b[keep]])
    # closest distinct pair overall (from a full scan, capped for speed)
    closest = None
    for i, j, d in hamming_pairs(H, None, 20):
        if closest is None or d < closest[2]:
            closest = (i, j, d)
    if closest:
        p = pair_dir / f"pairs_closest_distinct_d{closest[2]}.jpg"
        save_pair(image_path(ok[closest[0]]), image_path(ok[closest[1]]), p,
                  f"closest pair in dataset: d={closest[2]}")
        examples.append(("closest pair in dataset", closest[2], p))
    return dists, distinct, examples


# --------------------------------------------------------------------------- main
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pretrain-ref", action="store_true",
                    help="compare against all COCO train2017 images (needs them in raw_dir)")
    ap.add_argument("--pairs-per-distance", type=int, default=4)
    ap.add_argument("--calibrate", type=int, default=100,
                    help="images used for the transformed-copy threshold calibration (0 = off)")
    a = ap.parse_args(argv)
    cfg = pipeline_config()
    vcfg = cfg["validate"]
    thr = vcfg["near_dup_hamming"]
    manifest_path = path("manifests_dir") / "all.csv"
    rows = read_csv(manifest_path)
    by_id = {r["image_id"]: r for r in rows}
    n_classes = len(names())

    results = run_checks(rows, vcfg, n_classes, a.workers)

    issues: list[dict] = []
    issue_counts, fix_counts = Counter(), Counter()
    empty_labels, empty_after_fix = [], []
    bad_status = {"missing_image", "corrupt_image", "too_small", "image_without_label"}
    for res in results:
        r = by_id[res["image_id"]]
        for kind, detail in res["issues"]:
            issue_counts[kind] += 1
            issues.append({"image_id": r["image_id"], "source": r["source"], "kind": kind,
                           "detail": detail})
            if kind in bad_status:
                r["status"] = kind
        for kind, detail in res["fixes"]:
            fix_counts[kind] += 1
            issues.append({"image_id": r["image_id"], "source": r["source"], "kind": kind,
                           "detail": detail})
        for k in ("sha256", "phash", "width", "height", "n_boxes"):
            if k in res:
                r[k] = res[k]
        r["tags"] = join_list(res["tags"])
        if res.get("empty_label"):
            empty_labels.append(r["image_id"])
        if res.get("empty_after_fix"):
            empty_after_fix.append(r["image_id"])

    # orphans: harmonized labels with no manifest row
    orphans = [p.stem for p in (harmonized_dir() / "labels").glob("*.txt") if p.stem not in by_id]

    # exact duplicates (sha256) - keep the most constrained copy, quarantine the rest
    by_sha = defaultdict(list)
    for r in rows:
        if r["status"] == "ok" and r["sha256"]:
            by_sha[r["sha256"]].append(r)
    n_exact = 0
    for dup in (g for g in by_sha.values() if len(g) > 1):
        dup.sort(key=lambda r: (STATUS_PRIORITY.get(r["split_hint"], 3), r["image_id"]))
        for r in dup[1:]:
            r["status"] = "duplicate_exact"
            n_exact += 1
            issues.append({"image_id": r["image_id"], "source": r["source"],
                           "kind": "duplicate_exact", "detail": f"same sha256 as {dup[0]['image_id']}"})

    # near duplicates (pHash) -> union into groups; existing group_ids also unioned
    ok = [r for r in rows if r["status"] == "ok" and r["phash"]]
    idx = {r["image_id"]: i for i, r in enumerate(ok)}
    uf = UnionFind(len(ok))
    first_of_group: dict[str, int] = {}
    for i, r in enumerate(ok):
        g = r["group_id"] or r["image_id"]
        if g in first_of_group:
            uf.union(first_of_group[g], i)
        else:
            first_of_group[g] = i
    H = hashes_to_u64([r["phash"] for r in ok])
    dist_hist = Counter()
    cross_source = Counter()
    samples: dict[int, list[tuple[int, int]]] = defaultdict(list)
    calib_hi = thr + 3
    for i, j, d in hamming_pairs(H, None, calib_hi):
        dist_hist[d] += 1
        if len(samples[d]) < 50:
            samples[d].append((i, j))
        if d <= thr:
            uf.union(i, j)
            if ok[i]["source"] != ok[j]["source"]:
                cross_source[tuple(sorted((ok[i]["source"], ok[j]["source"])))] += 1

    pretrain_hits = 0
    if a.pretrain_ref:
        ref_files, ref_h = pretrain_reference(vcfg, a.workers)
        for i, j, d in hamming_pairs(H, ref_h, thr):
            r = ok[i]
            if r["split_hint"] == "T2":
                # T2 must be unseen by the model, including its COCO pretraining: remove from T2
                r["status"] = "excluded_t2_pretrain"
                pretrain_hits += 1
                issues.append({"image_id": r["image_id"], "source": r["source"],
                               "kind": "excluded_t2_pretrain", "detail": f"~ train2017/{ref_files[j]} d={d}"})
            elif r["split_hint"] != "coco_train2017":
                r["split_hint"] = "pretrain_overlap"
                pretrain_hits += 1
                issues.append({"image_id": r["image_id"], "source": r["source"],
                               "kind": "pretrain_overlap", "detail": f"~ train2017/{ref_files[j]} d={d}"})

    for i, r in enumerate(ok):
        r["group_id"] = f"g{uf.find(i):06d}"
    cluster_sizes = Counter(Counter(uf.find(i) for i in range(len(ok))).values())

    # calibration pairs around the threshold
    rng = random.Random(cfg["seed"])
    pair_dir = path("reports_dir") / "near_dup_pairs"
    shown = []
    for d in range(max(0, thr - 2), calib_hi + 1):
        for k, (i, j) in enumerate(rng.sample(samples[d], min(a.pairs_per_distance, len(samples[d])))):
            out = pair_dir / f"pairs_d{d}_{k}.jpg"
            try:
                save_pair(image_path(ok[i]), image_path(ok[j]), out,
                          f"d={d}  {ok[i]['image_id']}  |  {ok[j]['image_id']}")
                shown.append((d, out))
            except Exception as e:  # noqa: BLE001
                log.warning("pair image failed: %s", e)

    calib = calibrate(ok, H, a.calibrate, vcfg["phash_hash_size"], cfg["seed"], pair_dir) \
        if a.calibrate and len(ok) > 1 else None

    write_csv(manifest_path, rows, MANIFEST_COLUMNS)
    write_csv(path("reports_dir") / "validation_issues.csv", issues,
              ["image_id", "source", "kind", "detail"])
    write_report(rows, issue_counts, fix_counts, empty_labels, empty_after_fix, orphans, n_exact,
                 dist_hist, cross_source, cluster_sizes, shown, thr, pretrain_hits, a.pretrain_ref,
                 calib)
    log.info("validated %d images", len(rows))


def write_report(rows, issue_counts, fix_counts, empty_labels, empty_after_fix, orphans, n_exact,
                 dist_hist, cross_source, cluster_sizes, shown, thr, pretrain_hits, did_pretrain,
                 calib=None):
    status = Counter(r["status"] for r in rows)
    L = ["# Validation report", "", "Generated by `pipeline/validate.py`. Nothing is deleted: "
         "bad images get a non-`ok` manifest status; changed label files are backed up to "
         "`work_dir/quarantine/labels/`. Full list: `reports/validation_issues.csv`.", "",
         "## Image status", "", "| status | images |", "|---|---:|"]
    L += [f"| {k} | {v} |" for k, v in status.most_common()]
    L += ["", "## Image-level findings", "", "| finding | images |", "|---|---:|"]
    L += [f"| {k} | {v} |" for k, v in issue_counts.most_common()] or ["| none | 0 |"]
    L += ["", "## Label fixes (box-level)", "", "| fix | boxes |", "|---|---:|"]
    L += [f"| {k} | {v} |" for k, v in fix_counts.most_common()] or ["| none | 0 |"]
    by_src = Counter(r["source"] for r in rows if r["image_id"] in set(empty_labels))
    L += ["", "## Empty label files (hard negatives)", "",
          f"{len(empty_labels)} images have an empty label file (kept: legitimate negatives). "
          f"{len(empty_after_fix)} became empty only because every box was removed by a fix.", "",
          "| source | empty |", "|---|---:|"] + [f"| {k} | {v} |" for k, v in by_src.most_common()]
    L += ["", f"Orphan label files (no image in manifest): {len(orphans)}", "",
          "## Duplicates", "", f"- exact duplicates (sha256) quarantined: **{n_exact}**",
          f"- near-duplicate threshold: pHash Hamming distance <= **{thr}** (64-bit)",
          f"- pretraining-overlap check vs COCO train2017: "
          + (f"**{pretrain_hits}** images forced to train" if did_pretrain else "not run "
             "(use --pretrain-ref on Colab where train2017 is present)"),
          "", "| Hamming distance | pairs |", "|---:|---:|"]
    L += [f"| {d} | {n} |" for d, n in sorted(dist_hist.items())]
    L += ["", "Cross-source near-duplicate pairs (<= threshold):", "", "| sources | pairs |",
          "|---|---:|"] + [f"| {a} / {b} | {n} |" for (a, b), n in cross_source.most_common()]
    L += ["", "Group (cluster) sizes after union:", "", "| size | groups |", "|---:|---:|"]
    L += [f"| {s} | {n} |" for s, n in sorted(cluster_sizes.items())]
    L += ["", "## Threshold calibration pairs", "",
          f"Pairs at distances around the threshold ({thr}). Pairs at d <= {thr} are merged into "
          "one group; check that those look like the same photo and that pairs above it do not.", ""]
    for d, p in shown:
        L.append(f"- d={d}: ![]({rel(p).replace('reports/', '')})")
    if not shown:
        L.append("_No image pairs fall in this range in the current data._")
    if calib:
        dists, distinct, examples = calib
        L += ["", "### Transformed-copy calibration", "",
              "Each sampled image is compared with modified copies of itself (what a near-duplicate "
              "re-upload looks like) and with random other images (distinct photos).", "",
              "| comparison | n | median d | max d | share <= threshold |", "|---|---:|---:|---:|---:|"]
        for name, ds in dists.items():
            ds_ = np.array(ds)
            L.append(f"| same photo, {name} | {len(ds_)} | {int(np.median(ds_))} | {ds_.max()} | "
                     f"{100 * (ds_ <= thr).mean():.0f}% |")
        L.append(f"| distinct photos (random pairs) | {len(distinct)} | {int(np.median(distinct))} "
                 f"| - | {100 * (distinct <= thr).mean():.3f}% |")
        L += ["", f"Distinct-pair percentiles: min {int(distinct.min())}, 0.1% "
              f"{np.percentile(distinct, 0.1):.0f}, 1% {np.percentile(distinct, 1):.0f}.", ""]
        for name, d, p in examples:
            L.append(f"- {name} (d={d}): ![]({rel(p).replace('reports/', '')})")
    path("reports_dir").mkdir(parents=True, exist_ok=True)
    (path("reports_dir") / "validation_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
