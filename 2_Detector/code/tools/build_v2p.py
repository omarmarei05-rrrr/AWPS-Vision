"""v2-preview dataset (36 classes = 34 v1 + banknote + text) as an overlay on the v1 dataset (D56).

Dry run (default) only counts and writes reports/data/v2p_dry_run.{md,json}; --write builds the
overlay in --out. Base = awps_labels_pseudo.zip extracted (labels used by Baseline A).

Changes vs v1 (all train labels = real + B2 pseudo, other splits real only):
  * rf_egp_currency (composites): rows dropped by the background check are removed; RF train ->
    train (+ Baseline A B2 fill), RF valid -> val, RF test -> test_banknote_comp (held-out
    composites). Exhaustive: banknote.
  * banknote-test (real photos, tools/banknote_test.py) -> test_banknote (locked, eval only).
  * EvArEST Det_train: train part -> train (+ B2 fill), 20% of groups -> test_text. Exhaustive: text.
  * COCO-Text blocks only on COCO images of OUR train split; --text-test-coco groups of them are
    held out of training -> test_text (locked). Exhaustive += text on those images.
  * everything else: banknote/text NOT exhaustive (eval masking; known limit, D56).
Split membership is given by image lists (list_<split>.txt in the dataset root, './images/...'),
so held-out COCO images stay where the v1 restore puts them (images/train/).

    python -m tools.build_v2p --base C:/AWPS_cache/phase2a/labels_pseudo [--write --out DIR]
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from awps_od.utils.classes import names

P2A = Path("C:/AWPS_cache/phase2a")
BANKNOTE, TEXT = 34, 35
NAMES36 = names() + ["banknote", "text"]
SPLITS_V1 = ("train", "val", "test", "test_T2")
NEW_SPLITS = ("test_banknote", "test_banknote_comp", "test_text")


def write_lf(p: Path, text: str) -> None:
    """UTF-8 with LF line ends, also on Windows (the overlay is used on Linux/Colab)."""
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def read_lines(p: Path) -> list[str]:
    return [l for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def box_line(c: int, x1, y1, x2, y2, W, H) -> str:
    return f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"


def to_box(line: str) -> str:
    """YOLO line (box or polygon) -> 'cls cx cy w h'."""
    v = line.split()
    c, r = v[0], [float(x) for x in v[1:]]
    if len(r) > 4:
        xs, ys = r[0::2], r[1::2]
        r = [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)]
    return f"{c} " + " ".join(f"{x:.6f}" for x in r[:4])


def coco_id(image_id: str) -> int | None:
    return int(image_id.rsplit("_", 1)[1]) if image_id.startswith("coco2017__") else None


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", required=True)
    ap.add_argument("--currency", default=str(P2A / "rf_egp_currency" / "export"))
    ap.add_argument("--currency-pseudo", default=str(P2A / "rf_egp_currency" / "pseudo"))
    ap.add_argument("--bg-check", default="reports/data/currency_bg_check.csv")
    ap.add_argument("--banknote-test", default=str(P2A / "banknote_test"))
    ap.add_argument("--evarest", default=str(P2A / "evarest"))
    ap.add_argument("--cocotext", default=str(P2A / "cocotext_blocks.json"))
    ap.add_argument("--text-test-coco", type=int, default=1000, help="COCO-Text train groups held out")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--out", default=str(P2A / "v2p_overlay"))
    ap.add_argument("--report", default="reports/data/v2p_dry_run")
    a = ap.parse_args(argv)
    base = Path(a.base)
    rows = []                      # dicts: image_id, source, split, img (rel path), labels (list), pseudo_n, exh
    # ---- v1 base -------------------------------------------------------------------------------
    ct = {int(k): v for k, v in json.load(open(a.cocotext)).items()}
    base_rows = {s: list(csv.DictReader(open(base / "manifests" / f"{s}.csv", encoding="utf-8"))) for s in SPLITS_V1}
    ct_train = [r for r in base_rows["train"] if coco_id(r["image_id"]) in ct]
    groups = sorted({r["group_id"] for r in ct_train})
    hold = set(random.Random(0).sample(groups, min(a.text_test_coco, len(groups))))
    st = Counter()
    for s, rs in base_rows.items():
        for r in rs:
            lab = read_lines(base / "labels" / s / f"{r['image_id']}.txt")
            real = read_lines(base / "labels_real" / s / f"{r['image_id']}.txt")
            exh = r["exhaustive_classes"]
            split = s
            cid = coco_id(r["image_id"])
            if s == "train" and cid in ct:
                W, H = int(r["width"]), int(r["height"])
                sx, sy = W / ct[cid]["w"], H / ct[cid]["h"]
                cw, chh = ct[cid]["w"], ct[cid]["h"]   # clip: some COCO-Text words reach past the edge
                tl = [box_line(TEXT, max(0, x1) * sx, max(0, y1) * sy, min(cw, x2) * sx, min(chh, y2) * sy, W, H)
                      for x1, y1, x2, y2 in ct[cid]["blocks"] if min(cw, x2) > max(0, x1) and min(chh, y2) > max(0, y1)]
                exh = (exh + "|text").strip("|")
                st["cocotext_train_images"] += 1
                if r["group_id"] in hold:
                    split = "test_text"   # held out: real labels + text, never trained on
                    lab = real + tl
                else:
                    lab = lab + tl
                st["cocotext_blocks_" + split] += len(tl)
            ext = Path(r["original_path"]).suffix.lower() or ".jpg"
            rows.append({"image_id": r["image_id"], "source": r["source"], "split": split,
                         "img": f"images/{s}/{r['image_id']}{ext}", "lbl_dir": s, "labels": lab,
                         "pseudo_n": max(0, len(lab) - len(real)) if split == "train" else 0,
                         "exh": exh, "new_image": False, "row": r})
    # ---- currency composites ---------------------------------------------------------------------
    drop = set()
    bgp = Path(a.bg_check)
    if bgp.exists():
        drop = {r["file"] for r in csv.DictReader(open(bgp, encoding="utf-8")) if r["drop"] == "1"}
    else:
        st["WARNING_no_bg_check"] = 1
    cur_split = {"train": "train", "valid": "val", "test": "test_banknote_comp"}
    for rs, split in cur_split.items():
        for p in sorted((Path(a.currency) / rs / "images").glob("*")):
            if p.name in drop:
                st["currency_dropped_bg"] += 1
                continue
            lab = [f"{BANKNOTE} " + to_box(l).split(" ", 1)[1] for l in read_lines(p.parent.parent / "labels" / f"{p.stem}.txt")]
            ps = read_lines(Path(a.currency_pseudo) / f"{p.stem}.txt") if split == "train" else []
            iid = f"rf_egp_currency__{p.stem[:60]}"
            rows.append({"image_id": iid, "source": "rf_egp_currency", "split": split,
                         "img": f"images/{split}/{iid}{p.suffix.lower()}", "lbl_dir": split,
                         "labels": lab + ps, "pseudo_n": len(ps), "exh": "banknote", "new_image": True, "src": p})
            if split == "train" and not (Path(a.currency_pseudo) / f"{p.stem}.txt").exists():
                st["WARNING_currency_train_without_fill"] += 1
    # ---- banknote-test (real) ----------------------------------------------------------------------
    bt = Path(a.banknote_test)
    for r in csv.DictReader(open(bt / "manifest.csv", encoding="utf-8")):
        rows.append({"image_id": r["image_id"], "source": "rf_banknote_real_" + r["project"], "split": "test_banknote",
                     "img": f"images/test_banknote/{r['image_id']}.jpg", "lbl_dir": "test_banknote",
                     "labels": read_lines(bt / "labels" / f"{r['image_id']}.txt"), "pseudo_n": 0,
                     "exh": "banknote", "new_image": True, "src": bt / "images" / f"{r['image_id']}.jpg"})
    # ---- EvArEST ------------------------------------------------------------------------------------
    ev = Path(a.evarest)
    for r in csv.DictReader(open(ev / "manifest.csv", encoding="utf-8")):
        lab = read_lines(ev / "labels" / f"{r['image_id']}.txt")
        ps = read_lines(ev / "pseudo" / f"{r['image_id']}.txt") if r["split"] == "train" else []
        rows.append({"image_id": r["image_id"], "source": "evarest_det", "split": r["split"],
                     "img": f"images/{r['split']}/{r['image_id']}.jpg", "lbl_dir": r["split"],
                     "labels": lab + ps, "pseudo_n": len(ps), "exh": "text", "new_image": True,
                     "src": ev / "images" / f"{r['image_id']}.jpg"})
    # ---- counts -----------------------------------------------------------------------------------
    order = ("train", "val", "test", "test_T2") + NEW_SPLITS
    img_cnt = defaultdict(Counter)
    inst = defaultdict(Counter)        # (class) -> split counts (all boxes)
    pseudo = Counter()                 # class -> train pseudo boxes (new sources exact; v1 approx total only)
    for r in rows:
        img_cnt[r["split"]][r["source"]] += 1
        for l in r["labels"]:
            inst[int(l.split()[0])][r["split"]] += 1
        if r["new_image"] and r["split"] == "train":
            for l in r["labels"][len(r["labels"]) - r["pseudo_n"]:]:
                pseudo[int(l.split()[0])] += 1
    st["train_pseudo_boxes_total_approx"] = sum(r["pseudo_n"] for r in rows if r["split"] == "train")
    srcs = sorted({r["source"] for r in rows})
    md = ["# v2-preview dataset - dry-run counts (D56)", "",
          "Generated by `python -m tools.build_v2p` (dry run). Train labels = real + B2 pseudo.", "",
          "## Images per split x source", "",
          "| source | " + " | ".join(order) + " |", "|---|" + "---|" * len(order)]
    for s in srcs:
        md.append(f"| {s} | " + " | ".join(str(img_cnt[sp][s] or "") for sp in order) + " |")
    md.append("| **total** | " + " | ".join(f"**{sum(img_cnt[sp].values())}**" for sp in order) + " |")
    md += ["", "## Class balance (boxes per split; train incl. pseudo)", "",
           "| id | class | " + " | ".join(order) + " |", "|---|---|" + "---|" * len(order)]
    for c, n in enumerate(NAMES36):
        md.append(f"| {c} | {n} | " + " | ".join(str(inst[c][sp]) for sp in order) + " |")
    md += ["", "B2 pseudo boxes added on the NEW train images (Baseline A teacher): " +
           ", ".join(f"{NAMES36[c]} {v}" for c, v in pseudo.most_common()), "",
           "## Notes", ""] + [f"- {k}: {v}" for k, v in sorted(st.items())]
    rep = Path(a.report)
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    rep.with_suffix(".json").write_text(json.dumps(
        {"images": {sp: dict(img_cnt[sp]) for sp in order},
         "instances": {NAMES36[c]: dict(inst[c]) for c in range(36)},
         "new_train_pseudo": {NAMES36[c]: v for c, v in pseudo.items()}, "notes": dict(st)}, indent=1))
    print(rep.with_suffix(".md"))
    if not a.write:
        return
    # ---- overlay ----------------------------------------------------------------------------------
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    lists = defaultdict(list)
    man = defaultdict(list)
    for r in rows:
        (out / "labels" / r["lbl_dir"]).mkdir(parents=True, exist_ok=True)
        write_lf(out / "labels" / r["lbl_dir"] / f"{Path(r['img']).stem}.txt",
                 "\n".join(r["labels"]) + ("\n" if r["labels"] else ""))
        if r["new_image"]:
            dst = out / r["img"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(r["src"], dst)
        lists[r["split"]].append("./" + r["img"])
        man[r["split"]].append({"image_id": r["image_id"], "source": r["source"], "split": r["split"],
                                "image": r["img"], "exhaustive_classes": r["exh"],
                                "n_boxes": len(r["labels"]), "n_pseudo": r["pseudo_n"]})
    (out / "manifests_v2p").mkdir(exist_ok=True)
    for sp, L in lists.items():   # in the root: Ultralytics resolves './' against the list's folder
        write_lf(out / f"list_{sp}.txt", "\n".join(L) + "\n")
        with open(out / "manifests_v2p" / f"{sp}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(man[sp][0]))
            w.writeheader()
            w.writerows(man[sp])
    y = ["# v2-preview (D56). Paths relative to this file's directory = dataset root.",
         "train: list_train.txt", "val: list_val.txt", "test: list_test.txt", "names:"]
    y += [f"  {i}: {n}" for i, n in enumerate(NAMES36)]
    write_lf(out / "data_v2p.yaml", "\n".join(y) + "\n")
    for sp in NEW_SPLITS:
        write_lf(out / f"data_v2p_{sp}.yaml", "\n".join(
            [f"# locked eval split {sp} (D56)", "train: list_train.txt", f"val: list_{sp}.txt", "names:"]
            + [f"  {i}: {n}" for i, n in enumerate(NAMES36)]) + "\n")
    lock = {"created": "2026-10-11", "note": "D56: locked v2-preview eval splits; never train on them",
            "splits": {sp: sorted(m["image_id"] for m in man[sp]) for sp in NEW_SPLITS}}
    write_lf(out / "manifests_v2p" / "LOCK_v2p.json", json.dumps(lock, indent=1))
    print("overlay written to", out)


if __name__ == "__main__":
    main()
