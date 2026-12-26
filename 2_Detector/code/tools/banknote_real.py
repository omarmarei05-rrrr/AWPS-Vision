"""Real-photo banknote TRAIN data + dev set val_banknote_real (Phase 2b section 8, D59/D60/D64).

Candidates = the Roboflow TRAIN splits of the two projects used for the locked banknote-test (that test
used only valid+test). Rules fixed before looking at any result:
  * leak rule (D60): drop every original whose camera-timestamp session (date + hour, parsed from the
    original file name) equals a session of a locked banknote-test image, and every original whose
    name equals a locked one;
  * D56 real-photo rule: no 1080x1080 originals (composite size), max side >= 600, no web/stock names,
    no coin / 'one pound' class, no box < 2% of the image (digit boxes);
  * originals + their annotations fetched from the Roboflow API (the train export copies are augmented,
    so export labels are not used); long side <= 1280; all note classes -> banknote (34);
  * pHash (Hamming <= 8) vs: inside the set, composite train set, every split of ours (manifests4),
    both banknote tests -> dropped.
Split: groups = capture session (or pHash group when the name has no timestamp); groups drawn at
random (seed 0) into val_banknote_real until >= --dev images; rest -> train.

    python -m tools.banknote_real --out C:/AWPS_cache/phase2b/banknote_real
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from tools.banknote_test import PROJECTS, WEB, BANKNOTE, search_all
from pipeline.fetch_roboflow import api_key
from tools.v2b_common import MAN4, P2A, HashIndex, log, phash_file
from pipeline.fetch_roboflow import RF_SUFFIX
from pipeline.common import _session

# capture-session key: camera timestamp names (IMG20221119233357, IMG_20231216_053600,
# photo_70_2023-12-16_03-54-11, IMG-20231215-WA0023) -> date + hour; else None
SESS = re.compile(r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})[-_]?(\d{2})")


def session(stem: str):
    m = SESS.search(stem)
    return "".join(m.groups()) if m else None


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cand", default=str(P2A / "bn_test_cand"))
    ap.add_argument("--bntest", default=str(P2A / "banknote_test"))
    ap.add_argument("--composite", default=str(P2A / "rf_egp_currency" / "export"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--dev", type=int, default=150)
    a = ap.parse_args(argv)
    from PIL import Image, ImageOps
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    locked = list(csv.DictReader(open(Path(a.bntest) / "manifest.csv", encoding="utf-8")))
    locked_names = {r["orig_name"] for r in locked}
    locked_sess = {session(Path(r["orig_name"]).stem) for r in locked} - {None}
    why, rows = Counter(), []
    s = _session()
    key = api_key()
    for proj, ws in PROJECTS.items():
        root = Path(a.cand) / proj / "export"
        cache_s = out / f"search_{proj}.json"
        if cache_s.exists():
            by = json.loads(cache_s.read_text())
        else:
            by = search_all(f"{ws}/{proj}")
            cache_s.write_text(json.dumps(by))
        seen_orig = set()
        for img in sorted((root / "train" / "images").glob("*")):
            m = RF_SUFFIX.match(img.name)
            orig = f"{m['stem']}.{m['ext']}" if m else None
            if not orig or orig in seen_orig:      # augmented copies of one original: first copy only
                why["augmented copy" if orig else "no original name"] += 1
                continue
            seen_orig.add(orig)
            if orig in locked_names:
                why["leak: same name as locked"] += 1; continue
            sess = session(m["stem"])
            if sess in locked_sess:
                why["leak: same capture hour as locked"] += 1; continue
            hits = by.get(orig, [])
            if len(hits) != 1:
                why["no unique original"] += 1; continue
            h = hits[0]
            if (h["width"], h["height"]) == (1080, 1080):
                why["1080x1080 composite size"] += 1; continue
            if max(h["width"], h["height"]) < 600:
                why["max side < 600"] += 1; continue
            if WEB.search(m["stem"]) or len(m["stem"]) > 40:
                why["web/stock name"] += 1; continue
            # labels from the ORIGINAL's annotation (Roboflow image API): the train export copies are
            # augmented (flip / rotation / shear), so their label files do not fit the original image
            det = out / "ann" / f"{h['id']}.json"
            if not det.exists():
                try:
                    rr = s.get(f"https://api.roboflow.com/{ws}/{proj}/images/{h['id']}", params={"api_key": key}, timeout=60)
                    rr.raise_for_status()
                    det.parent.mkdir(exist_ok=True)
                    det.write_text(json.dumps(rr.json().get("image", {}).get("annotation") or {}))
                    time.sleep(0.15)
                except Exception:  # noqa: BLE001
                    why["annotation fetch failed"] += 1; continue
            ann = json.loads(det.read_text())
            boxes = ann.get("boxes") or []
            if not boxes:
                why["no boxes"] += 1; continue
            if any(str(b.get("label", "")).endswith(" m") or str(b.get("label", "")) == "one pound" for b in boxes):
                why["coin / ambiguous class"] += 1; continue
            AW, AH = float(ann["width"]), float(ann["height"])
            lines = [[float(b["x"]) / AW, float(b["y"]) / AH, float(b["width"]) / AW, float(b["height"]) / AH] for b in boxes]
            if any(c[2] * c[3] < 0.02 for c in lines):
                why["box < 2% of image (digit box)"] += 1; continue
            iid = f"bnr_{proj[:12]}_{h['id']}"
            dst = out / "images" / f"{iid}.jpg"
            if not dst.exists():
                try:
                    r = s.get(f"https://source.roboflow.com/{h['owner']}/{h['id']}/original.jpg", timeout=120)
                    im = ImageOps.exif_transpose(Image.open(io.BytesIO(r.content))).convert("RGB")
                except Exception:  # noqa: BLE001
                    why["fetch failed"] += 1; continue
                im.thumbnail((1280, 1280))
                im.save(dst, quality=95)
                time.sleep(0.2)
            rows.append({"image_id": iid, "project": proj, "rf_id": h["id"], "orig_name": orig, "session": sess or "",
                         "labels": [f"{BANKNOTE} " + " ".join(f"{min(max(x, 0.0), 1.0):.6f}" for x in c) for c in lines]})
    log(f"banknote_real: {len(rows)} candidates after rules; dropped {dict(why)}")
    # ---- pHash dedupe ---------------------------------------------------------------------------
    idx = HashIndex()
    for p in Path(a.composite).rglob("images/*.jpg"):
        h = phash_file(p)
        if h is not None:
            idx.add(h, "composite")
    for r in locked:
        idx.add(int(r["phash"], 16), "banknote_test")
    for f in MAN4.glob("*.csv"):
        for r in csv.DictReader(open(f, encoding="utf-8")):
            if r.get("phash"):
                idx.add(int(r["phash"], 16), "ours_" + f.stem)
    kept = []
    for r in rows:
        h = phash_file(out / "images" / f"{r['image_id']}.jpg")
        hit = idx.query(h) if h is not None else ["unreadable"]
        if hit:
            why["near-dup: " + (idx.tag[hit[0]] if isinstance(hit[0], int) else "unreadable")] += 1
            continue
        idx.add(h, "banknote_real")
        r["phash"] = f"{h:016x}"
        kept.append(r)
    # ---- groups + split ------------------------------------------------------------------------
    grp = {}
    gi = HashIndex()
    for k, r in enumerate(kept):
        h = int(r["phash"], 16)
        near = gi.query(h)
        if r["session"]:
            g = "s_" + r["session"]
        elif near:
            g = grp[kept[int(gi.tag[near[0]])]["image_id"]]
        else:
            g = f"p_{k}"
        grp[r["image_id"]] = g
        gi.add(h, str(k))
    groups = defaultdict(list)
    for r in kept:
        groups[grp[r["image_id"]]].append(r)
    order = sorted(groups)
    random.Random(0).shuffle(order)
    dev = set()
    n = 0
    for g in order:
        if n >= a.dev:
            break
        dev.add(g)
        n += len(groups[g])
    for r in kept:
        r["group_id"] = grp[r["image_id"]]
        r["split"] = "val_banknote_real" if r["group_id"] in dev else "train"
        (out / "labels" / f"{r['image_id']}.txt").write_text("\n".join(r["labels"]) + "\n")
    for p in (out / "images").glob("*.jpg"):     # images that failed the dedupe are not used
        if p.stem not in {r["image_id"] for r in kept}:
            p.rename(p.with_suffix(".dropped"))
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        cols = ["image_id", "project", "rf_id", "orig_name", "session", "group_id", "split", "phash", "n_boxes"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in kept:
            w.writerow({**{k: r[k] for k in cols if k in r}, "n_boxes": len(r["labels"])})
    rep = {"kept": len(kept), "split": dict(Counter(r["split"] for r in kept)),
           "per_project": dict(Counter(r["project"] for r in kept)), "groups": len(groups), "dropped": dict(why)}
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    log(f"banknote_real: {json.dumps(rep)}")


if __name__ == "__main__":
    main()
