"""Grouped, class-stratified split + test lock + leakage report.

    python -m pipeline.split [--force]

Split unit = group_id (near-duplicate cluster from validate.py, unioned with source-provided
group/sequence ids). Hard constraints, applied per group:
  * groups made only of T2 images             -> test_T2
  * T2 images grouped with any non-T2 image    -> REMOVED from T2 (status excluded_t2_dup);
                                                   the non-T2 images are split normally
    (validate.py --pretrain-ref also removes T2 images that match COCO train2017)
  * any member coco_train2017/pretrain_overlap -> train   (yolo26n.pt pretraining set)
  * all members coco_val2017                   -> val/test (coco_val2017_ratios)
  * otherwise                                  -> train/val/test (ratios), stratified
Stratification: iterative (rarest class first), each group goes to the split with the largest
remaining per-class deficit. Only ok-status images take part.

Writes: manifest split column, datasets/manifests/<split>.csv, datasets/LOCK_test.json,
reports/leakage_report.md. Refuses to overwrite an existing lock unless --force.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter, defaultdict

from awps_od.utils.classes import load_classes, names
from awps_od.utils.config import path, rel
from pipeline.common import (
    MANIFEST_COLUMNS, SPLITS, harmonized_dir, pipeline_config, read_csv, read_yolo,
    setup_logging, write_csv,
)
from pipeline.validate import hamming_pairs, hashes_to_u64

log = setup_logging("split")


def stratify(groups: list[dict], ratios: dict[str, float], seed: int) -> dict[str, str]:
    """groups: [{'id', 'counts': Counter(class->instances), 'n': images}] -> {group_id: split}"""
    splits = list(ratios)
    total = Counter()
    for g in groups:
        total.update(g["counts"])
    n_img = sum(g["n"] for g in groups)
    need = {s: {c: ratios[s] * total[c] for c in total} for s in splits}
    need_img = {s: ratios[s] * n_img for s in splits}
    rng = random.Random(seed)
    order = groups[:]
    rng.shuffle(order)
    # rarest class first; groups without boxes (hard negatives) last
    order.sort(key=lambda g: min((total[c] for c in g["counts"]), default=float("inf")))
    out = {}
    for g in order:
        if g["counts"]:
            rare = min(g["counts"], key=lambda c: total[c])
            best = max(splits, key=lambda s: (need[s][rare], need_img[s], rng.random()))
        else:
            best = max(splits, key=lambda s: (need_img[s], rng.random()))
        out[g["id"]] = best
        for c, k in g["counts"].items():
            need[best][c] -= k
        need_img[best] -= g["n"]
    return out


def file_digest(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--force", action="store_true", help="overwrite an existing test lock")
    a = ap.parse_args(argv)
    lock_path = path("lock_file")
    if lock_path.exists() and not a.force:
        raise SystemExit(f"{lock_path.name} exists: the test sets are locked. Re-splitting would "
                         "change them; pass --force only if Omar approved a re-split.")
    cfg = pipeline_config()
    scfg = cfg["split"]
    manifest_path = path("manifests_dir") / "all.csv"
    rows = read_csv(manifest_path)
    i2n = names()

    members = defaultdict(list)
    for r in rows:
        r["split"] = ""
        if r["status"] == "ok":
            members[r["group_id"]].append(r)

    counts = {}
    for gid, ms in members.items():
        c = Counter()
        for r in ms:
            for b in read_yolo(harmonized_dir() / "labels" / f"{r['image_id']}.txt"):
                c[i2n[b.cls]] += 1
        counts[gid] = c

    # T2 is held out entirely: a T2 image that is a near-duplicate of ANY non-T2 image (which
    # could land in train/val/test) is removed from T2; the non-T2 images are kept normally.
    excluded = 0
    for gid, ms in list(members.items()):
        hints = {r["split_hint"] for r in ms}
        if "T2" in hints and hints != {"T2"}:
            for r in ms:
                if r["split_hint"] == "T2":
                    r["status"] = "excluded_t2_dup"
                    excluded += 1
            members[gid] = [r for r in ms if r["status"] == "ok"]
            counts[gid] = Counter()
            for r in members[gid]:
                for b in read_yolo(harmonized_dir() / "labels" / f"{r['image_id']}.txt"):
                    counts[gid][i2n[b.cls]] += 1

    forced, pool_val2017, pool_free = {}, [], []
    for gid, ms in members.items():
        hints = {r["split_hint"] for r in ms}
        g = {"id": gid, "counts": counts[gid], "n": len(ms)}
        if hints == {"T2"}:
            forced[gid] = "test_T2"
        elif hints & {"coco_train2017", "pretrain_overlap"}:
            forced[gid] = "train"
        elif hints == {"coco_val2017"}:
            pool_val2017.append(g)
        else:
            pool_free.append(g)

    assign = dict(forced)
    assign.update(stratify(pool_free, scfg["ratios"], cfg["seed"]))
    assign.update(stratify(pool_val2017, scfg["coco_val2017_ratios"], cfg["seed"] + 1))
    for gid, ms in members.items():
        for r in ms:
            if r["status"] == "ok":
                r["split"] = assign[gid]
    if any(r["split"] == "test_T2" and r["split_hint"] != "T2" for r in rows):
        raise SystemExit("BUG: a non-T2 image was assigned to test_T2")

    write_csv(manifest_path, rows, MANIFEST_COLUMNS)
    per_split = {s: [r for r in rows if r["split"] == s] for s in SPLITS}
    for s, rs in per_split.items():
        write_csv(path("manifests_dir") / f"{s}.csv", rs, MANIFEST_COLUMNS)

    # ---- lock the test sets
    lock = {"created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "note": "Test sets are locked. Evaluation code refuses split=test/test_T2 unless "
                    "invoked with --final (evaluation/guard.py).", "splits": {}}
    for s in ("test", "test_T2"):
        f = path("manifests_dir") / f"{s}.csv"
        lock["splits"][s] = {"manifest": rel(f),
                             "manifest_sha256": file_digest(f), "n_images": len(per_split[s]),
                             "image_sha256_digest": hashlib.sha256("".join(
                                 sorted(r["sha256"] for r in per_split[s])).encode()).hexdigest()}
    lock_path.write_text(json.dumps(lock, indent=2), encoding="utf-8")

    leakage_report(per_split, counts, assign, excluded, cfg)
    log.info("split sizes: %s", {s: len(v) for s, v in per_split.items()})


def leakage_report(per_split, counts, assign, excluded, cfg) -> None:
    thr = cfg["validate"]["near_dup_hamming"]
    L = ["# Split + leakage report", "", "Generated by `pipeline/split.py`. All checks are "
         "recomputed from the manifest, not assumed from the grouping.", "",
         "| split | images | groups |", "|---|---:|---:|"]
    for s, rs in per_split.items():
        L.append(f"| {s} | {len(rs)} | {len({r['group_id'] for r in rs})} |")
    L += ["", f"T2 images removed because they near-duplicate a non-T2 image: {excluded}", ""]
    checks = []
    names_ = list(per_split)
    for i, a in enumerate(names_):
        for b in names_[i + 1:]:
            A, B = per_split[a], per_split[b]
            sha = len({r["sha256"] for r in A} & {r["sha256"] for r in B})
            grp = len({r["group_id"] for r in A} & {r["group_id"] for r in B})
            near = 0
            if A and B:
                ha = hashes_to_u64([r["phash"] for r in A])
                hb = hashes_to_u64([r["phash"] for r in B])
                near = sum(1 for _ in hamming_pairs(ha, hb, thr))
            checks.append((a, b, sha, grp, near))
    L += ["## Cross-split leakage (must all be 0)", "",
          f"| split A | split B | shared sha256 | shared group | pHash pairs <= {thr} |",
          "|---|---|---:|---:|---:|"]
    L += [f"| {a} | {b} | {s} | {g} | {n} |" for a, b, s, g, n in checks]
    ok = all(s == g == n == 0 for *_, s, g, n in checks)
    L += ["", f"**Leakage check: {'PASS' if ok else 'FAIL'}**", ""]
    pre = [r for s in ("val", "test") for r in per_split[s]
           if r["split_hint"] in ("coco_train2017", "pretrain_overlap")]
    L += ["## Pretraining overlap (yolo26n.pt was trained on COCO train2017)", "",
          f"COCO train2017 / pretrain-overlap images in val or test: **{len(pre)}** (must be 0).",
          ""]
    # Tier S/A coverage in every split
    tiers = {c.name: c.tier for c in load_classes()}
    cov = defaultdict(Counter)
    for s, rs in per_split.items():
        for gid in {r["group_id"] for r in rs}:
            cov[s].update(counts[gid])
    L += ["## Instances per class per split", "",
          "| class | tier | " + " | ".join(per_split) + " |",
          "|---|---|" + "---:|" * len(per_split)]
    missing = []
    for c, t in tiers.items():
        vals = [cov[s][c] for s in per_split]
        L.append(f"| {c} | {t} | " + " | ".join(map(str, vals)) + " |")
        if t in "SA" and any(cov[s][c] == 0 for s in ("train", "val", "test")):
            missing.append(c)
    L += ["", "Tier S/A classes missing from train, val or test: "
          + (", ".join(missing) if missing else "none")]
    path("reports_dir").mkdir(parents=True, exist_ok=True)
    (path("reports_dir") / "leakage_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    if not ok:
        raise SystemExit("LEAKAGE CHECK FAILED - see reports/leakage_report.md")


if __name__ == "__main__":
    main()
