"""Apply approved, logged label corrections to the built dataset (test / T2 / train / val).

    python -m pipeline.apply_corrections                  # datasets/corrections/label_corrections.csv
    python -m pipeline.apply_corrections --dry-run

Omar (2026-10-01): corrections to test or T2 labels are allowed, must be logged in
docs/DECISIONS.md and in the manifest, and must never come from tuning against the test set
(they come from the human review only, decided before any model is evaluated on test).

label_corrections.csv columns:
    image_id, action, box_index, new_class, reason, reviewer, decision
action:     drop_image  -> manifest status 'excluded_review' (image and labels leave the split)
            drop_box    -> remove line `box_index` of the image's real label file
            relabel_box -> set the class of line `box_index` to `new_class`
box_index:  0-based line number in labels_real/<split>/<image_id>.txt (review cards of test /
            T2 images print it before each class name, e.g. "2:car")
decision:   the DECISIONS.md entry that approved it (e.g. D38) - refused if it does not exist
Every applied row gets a `corrections` entry in the manifest (all.csv and the split csv) and a
line in datasets/corrections/applied_log.csv. Re-running is idempotent (applied rows are skipped).
Works on processed_dir (labels_real + labels + manifests); re-save the labels zip afterwards.
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

from awps_od.utils.classes import name_to_id
from awps_od.utils.config import PROJECT_ROOT, path, resolve_path
from pipeline.common import MANIFEST_COLUMNS, read_csv, read_yolo, setup_logging, write_csv, write_yolo

log = setup_logging("apply_corrections")
COLS = ["image_id", "action", "box_index", "new_class", "reason", "reviewer", "decision"]
LOG_COLS = COLS + ["split", "applied_at"]


def decisions_logged() -> set[str]:
    t = (PROJECT_ROOT / "docs" / "DECISIONS.md").read_text(encoding="utf-8")
    return set(re.findall(r"^### (D\d+)\b", t, re.M))


def key(c: dict) -> str:
    return "|".join(str(c.get(k, "")) for k in COLS[:4])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--corrections", default="datasets/corrections/label_corrections.csv")
    ap.add_argument("--data-dir", help="default: processed_dir")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    data = resolve_path(a.data_dir) if a.data_dir else path("processed_dir")
    corr_f = resolve_path(a.corrections)
    log_f = corr_f.with_name("applied_log.csv")
    done = {key(r) for r in read_csv(log_f)} if log_f.exists() else set()
    mdir = data / "manifests"
    rows = read_csv(mdir / "all.csv")
    by_id = {r["image_id"]: r for r in rows}
    known, n2i = decisions_logged(), name_to_id()
    applied, logged = [], read_csv(log_f) if log_f.exists() else []
    # All rows are checked and applied IN MEMORY first; files are written only if every row is
    # valid, so a bad row can never leave labels changed but unlogged. Rows apply in file order
    # (box_index refers to the label file as left by the previous rows of the same image).
    labels: dict[Path, list] = {}

    def boxes_of(f: Path) -> list:
        if f not in labels:
            labels[f] = read_yolo(f)
        return labels[f]

    for c in read_csv(corr_f):
        if key(c) in done:
            continue
        if c["decision"] not in known:
            raise SystemExit(f"{c['image_id']}: decision {c['decision']!r} is not in docs/DECISIONS.md "
                             "- log the correction there first")
        r = by_id.get(c["image_id"])
        if r is None:
            raise SystemExit(f"{c['image_id']}: not in the manifest")
        split = r["split"]
        note = f"{c['action']}:{c['box_index']}:{c['new_class']}({c['decision']})"
        if c["action"] == "drop_image":
            r["status"] = "excluded_review"
        elif c["action"] in ("drop_box", "relabel_box"):
            i = int(c["box_index"])
            if c["action"] == "relabel_box" and c["new_class"] not in n2i:
                raise SystemExit(f"{c['image_id']}: unknown class {c['new_class']!r} - nothing written")
            # labels/ = labels_real/ (+ pseudo boxes appended AFTER the real ones, train only),
            # so the real box at index i is at index i in both files
            for sub in ("labels_real", "labels"):
                boxes = boxes_of(data / sub / split / f"{c['image_id']}.txt")
                if not 0 <= i < len(boxes):
                    raise SystemExit(f"{c['image_id']}: box_index {i} out of range in {sub} "
                                     f"({len(boxes)} boxes) - nothing written")
                if c["action"] == "drop_box":
                    boxes.pop(i)
                else:
                    boxes[i].cls = n2i[c["new_class"]]
        else:
            raise SystemExit(f"{c['image_id']}: unknown action {c['action']!r}")
        r["corrections"] = "|".join(x for x in (r.get("corrections", ""), note) if x)
        applied.append({**c, "split": split, "applied_at": time.strftime("%Y-%m-%d %H:%M:%S")})
        log.info("%s %s (%s): %s", "would apply" if a.dry_run else "applied", note, split, c["reason"])
    if a.dry_run or not applied:
        log.info("%d corrections %s", len(applied), "to apply" if a.dry_run else "new")
        return
    for f, boxes in labels.items():
        write_yolo(f, boxes)
    cols = MANIFEST_COLUMNS + (["corrections"] if "corrections" not in MANIFEST_COLUMNS else [])
    write_csv(mdir / "all.csv", rows, cols)
    for s in ("train", "val", "test", "test_T2"):
        if (mdir / f"{s}.csv").exists():
            write_csv(mdir / f"{s}.csv", [r for r in rows if r["split"] == s and r["status"] == "ok"], cols)
    write_csv(log_f, logged + applied, LOG_COLS)
    relock({c["split"] for c in applied} & {"test", "test_T2"}, mdir,
           sorted({c["decision"] for c in applied}))
    log.info("applied %d corrections; re-save the labels zip (notebook R3)", len(applied))


def relock(splits: set[str], mdir: Path, decisions: list[str]) -> None:
    """Corrected test/T2 manifests get a new lock hash; the lock records why (decision ids)."""
    import hashlib
    import json

    if not splits:
        return
    lf = path("lock_file")
    lock = json.loads(lf.read_text(encoding="utf-8"))
    for s in splits:
        lock["splits"][s]["manifest_sha256"] = hashlib.sha256((mdir / f"{s}.csv").read_bytes()).hexdigest()
    lock.setdefault("relocks", []).append({"at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                           "splits": sorted(splits), "decisions": decisions,
                                           "reason": "logged label corrections from human review"})
    lf.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    log.info("re-locked %s (decisions %s)", sorted(splits), decisions)


if __name__ == "__main__":
    main()
