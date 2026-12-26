"""Apply the AI data review (D44) to the built dataset: drop reviewed train/val images.

    python -m pipeline.apply_review --dry-run     # print what would be removed, change nothing
    python -m pipeline.apply_review               # apply (Colab CPU, after A1-A4 + R1)

Rules (Omar, 2026-10-04, DECISIONS D44):
1. Card rule: every train/val image with a review card verdict irrelevant, bad_box, missing_box or
   wrong_class (reports/review/ai/claude_ai.csv) leaves the dataset. test / test_T2 untouched.
2. Reject strata (decision_table.csv, decision == reject): every train/val image of that source
   with >= 1 real box of that class. Applied only if their union (beyond rule 1) is below
   --reject-max-frac of train; otherwise kept and flagged for Section B.

Removed images get manifest status 'excluded_review' and a `corrections` note; their placed
image file is unlinked and their label files are moved to processed_dir/excluded_review/.
The previous manifests are kept as manifests/pre_D44/*.csv. Summary -> manifests/review_D44.json,
one row per removed image -> manifests/review_D44_removed.csv. Re-save the labels zip afterwards.
Refuses to run twice (pre_D44/ exists). After applying (and with --check, e.g. after R1 in a later
session) it verifies that every image in images/{train,val} is status-ok and has a label file, so
no excluded image can be seen by YOLO as background.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path

from awps_od.utils.classes import name_to_id
from awps_od.utils.config import path, resolve_path
from pipeline.common import MANIFEST_COLUMNS, read_csv, read_yolo, setup_logging, write_csv

log = setup_logging("apply_review")
DECISION = "D44"
CARD_RULES = ("irrelevant", "bad_box", "missing_box", "wrong_class")
SPLITS = ("train", "val")


def n_boxes(data: Path, split: str, image_id: str) -> tuple[int, int]:
    """(real boxes, boxes in labels/ incl. pseudo) of one image."""
    real = read_yolo(data / "labels_real" / split / f"{image_id}.txt")
    full = read_yolo(data / "labels" / split / f"{image_id}.txt")
    return len(real), len(full)


def check_placed(data: Path) -> None:
    """Every image file in images/{train,val} must have a status-ok manifest row of that split and
    a label file; otherwise YOLO would train on it as background. Raises SystemExit if not."""
    rows = read_csv(data / "manifests" / "all.csv")
    bad = []
    for s in SPLITS:
        ok = {r["image_id"] for r in rows if r["split"] == s and r["status"] == "ok"}
        for f in (data / "images" / s).glob("*"):
            if f.stem not in ok or not (data / "labels" / s / f"{f.stem}.txt").exists():
                bad.append(f"{s}/{f.name}")
    if bad:
        raise SystemExit(f"{len(bad)} placed images not status-ok in the manifest or without labels, "
                         f"e.g. {bad[:5]} - delete them or rebuild with build --images-only")
    log.info("check: every image in images/train, images/val is status-ok and labelled")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ai-csv", default="reports/review/ai/claude_ai.csv")
    ap.add_argument("--decision-table", default="reports/review/ai/decision_table.csv")
    ap.add_argument("--data-dir", help="default: processed_dir")
    ap.add_argument("--reject-max-frac", type=float, default=0.05)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check", action="store_true", help="only run the placed-images check")
    a = ap.parse_args(argv)
    data = resolve_path(a.data_dir) if a.data_dir else path("processed_dir")
    if a.check:
        return check_placed(data)
    mdir = data / "manifests"
    if (mdir / "pre_D44").exists() and not a.dry_run:
        raise SystemExit(f"{mdir / 'pre_D44'} exists - review already applied")
    rows = read_csv(mdir / "all.csv")
    by_id = {r["image_id"]: r for r in rows}
    live = {r["image_id"] for r in rows if r["status"] == "ok" and r["split"] in SPLITS}

    # rule 1: card verdicts
    removed: dict[str, str] = {}                      # image_id -> reason
    per_rule = {(k, s): set() for k in CARD_RULES for s in SPLITS}
    missing = 0
    for c in read_csv(resolve_path(a.ai_csv)):
        if c["split"] not in SPLITS or c["verdict"] == "ok":
            continue
        iid = c["image_id"]
        if iid not in live:
            missing += 1
            continue
        if by_id[iid]["split"] != c["split"]:
            raise SystemExit(f"{iid}: card split {c['split']} != manifest split {by_id[iid]['split']}")
        for v in c["verdict"].split(";"):
            per_rule[(v, c["split"])].add(iid)
        removed.setdefault(iid, f"review:{c['verdict']}:{c['class']}")

    # rule 2: reject strata over the WHOLE train/val (real boxes only)
    n2i = name_to_id()
    strata = [(t["class"], t["source"]) for t in read_csv(resolve_path(a.decision_table))
              if t["decision"] == "reject"]
    want = {(n2i[c], s): (c, s) for c, s in strata}
    per_stratum = {cs: {s: set() for s in SPLITS} for cs in strata}
    for iid in live:
        r = by_id[iid]
        classes = {b.cls for b in read_yolo(data / "labels_real" / r["split"] / f"{iid}.txt")}
        for (ci, src), cs in want.items():
            if r["source"] == src and ci in classes:
                per_stratum[cs][r["split"]].add(iid)
    rej_union = {i for d in per_stratum.values() for ids in d.values() for i in ids} - set(removed)
    n_train = sum(by_id[i]["split"] == "train" for i in live)
    limit = a.reject_max_frac * n_train
    apply_reject = len(rej_union) < limit

    # report
    summary = {"decision": DECISION, "dry_run": a.dry_run, "train_images_before": n_train,
               "val_images_before": sum(by_id[i]["split"] == "val" for i in live),
               "cards_not_in_live_manifest": missing, "card_rules": {}, "reject_strata": {}}
    log.info("cards not found among live train/val images: %d", missing)
    log.info("%-12s %-5s %7s %10s %12s", "rule", "split", "images", "real_boxes", "boxes+pseudo")

    def count(ids: set[str]) -> tuple[int, int, int]:
        b = [n_boxes(data, by_id[i]["split"], i) for i in ids]
        return len(ids), sum(x for x, _ in b), sum(y for _, y in b)

    for k in CARD_RULES:
        for s in SPLITS:
            n, br, bf = count(per_rule[(k, s)])
            summary["card_rules"][f"{k}/{s}"] = {"images": n, "real_boxes": br, "boxes_incl_pseudo": bf}
            log.info("%-12s %-5s %7d %10d %12d", k, s, n, br, bf)
    for s in SPLITS:
        n, br, bf = count({i for i in removed if by_id[i]["split"] == s})
        summary["card_rules"][f"TOTAL/{s}"] = {"images": n, "real_boxes": br, "boxes_incl_pseudo": bf}
        log.info("%-12s %-5s %7d %10d %12d   (unique images, card rules)", "TOTAL", s, n, br, bf)
    log.info("reject strata (whole train/val, images with >= 1 real box of the class):")
    for (c, src), d in per_stratum.items():
        e = {s: count(d[s]) for s in SPLITS}
        summary["reject_strata"][f"{c}/{src}"] = {s: {"images": e[s][0], "real_boxes": e[s][1]} for s in SPLITS}
        log.info("  %-14s %-15s train %6d img %7d boxes (all classes) | val %5d img %6d boxes",
                 c, src, *e["train"][:2], *e["val"][:2])
    summary["reject_union_beyond_card_rules"] = len(rej_union)
    summary["reject_limit_images"] = round(limit, 1)
    summary["reject_applied"] = apply_reject
    log.info("reject union beyond card rules: %d images; limit %.0f (%.0f%% of %d train) -> %s",
             len(rej_union), limit, 100 * a.reject_max_frac, n_train,
             "APPLY" if apply_reject else "KEEP, flag for Section B")
    if apply_reject:
        for (c, src), d in per_stratum.items():
            for ids in d.values():
                for i in ids:
                    removed.setdefault(i, f"reject:{c}/{src}")
    for s in SPLITS:
        n = sum(by_id[i]["split"] == s for i in removed)
        summary[f"{s}_images_removed"] = n
        log.info("%s: %d images removed -> %d left", s,  n,
                 summary[f"{s}_images_before"] - n)
    if a.dry_run:
        log.info("dry run - nothing written")
        return

    # apply
    (mdir / "pre_D44").mkdir()
    for f in mdir.glob("*.csv"):
        shutil.copy2(f, mdir / "pre_D44" / f.name)
    log_rows = []
    for iid, why in sorted(removed.items()):
        r = by_id[iid]
        s = r["split"]
        r["status"] = "excluded_review"
        r["corrections"] = "|".join(x for x in (r.get("corrections", ""), f"drop_image:{why}({DECISION})") if x)
        for sub in ("labels_real", "labels"):
            f = data / sub / s / f"{iid}.txt"
            if f.exists():
                dest = data / "excluded_review" / sub / s / f.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(f), dest)
        for img in (data / "images" / s).glob(f"{iid}.*"):
            img.unlink()                               # hardlink / copy; originals stay in the stage tars
        log_rows.append({"image_id": iid, "split": s, "source": r["source"], "reason": why})
    cols = MANIFEST_COLUMNS + (["corrections"] if "corrections" not in MANIFEST_COLUMNS else [])
    write_csv(mdir / "all.csv", rows, cols)
    for s in SPLITS:                                   # test / test_T2 csv untouched (lock hash)
        if (mdir / f"{s}.csv").exists():
            write_csv(mdir / f"{s}.csv", [r for r in rows if r["split"] == s and r["status"] == "ok"], cols)
    write_csv(mdir / "review_D44_removed.csv", log_rows, ["image_id", "split", "source", "reason"])
    summary["applied_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (mdir / "review_D44.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for c in (data / "labels").glob("*.cache"):
        c.unlink()
    check_placed(data)
    log.info("removed %d images; old manifests in %s; re-save the labels zip", len(removed), mdir / "pre_D44")


if __name__ == "__main__":
    main()
