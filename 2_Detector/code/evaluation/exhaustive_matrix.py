"""Masking table: which source labels which class exhaustively, on one split (Phase 1 v2, D52).

    python -m evaluation.exhaustive_matrix --data-dir C:/AWPS_cache/val_pack --split val

Per (source, class): images in the split, images where the class is exhaustive (manifest
`exhaustive_classes`), GT boxes on exhaustive images, GT boxes on NON-exhaustive images (only
possible with the Open Images `present` / LVIS per-image policies). Cells with < clean_min_gt GT
boxes on exhaustive images are "do not conclude"; D44 biased strata are marked.
Output: reports_dir/eval/masking_table_<split>.{md,csv}
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict

from awps_od.utils.classes import load_classes
from awps_od.utils.config import path, resolve_path
from evaluation.class_masked_eval import load_split
from evaluation.guard import require_split_access


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", default="val", choices=["val", "test", "test_T2"])
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--data-dir", default=None)
    a = ap.parse_args(argv)
    require_split_access(a.split, final=a.final)
    from pipeline.common import pipeline_config

    ecfg = pipeline_config().get("evaluation", {})
    min_gt = int(ecfg.get("clean_min_gt", 50))
    biased = set(ecfg.get("biased_gt_strata", []))
    data_dir = resolve_path(a.data_dir) if a.data_dir else path("processed_dir")
    rows = load_split(data_dir, a.split)
    cls = load_classes()
    n_img = defaultdict(int)
    cell = defaultdict(lambda: [0, 0, 0])          # (src, c) -> [img_exh, gt_exh, gt_nonexh]
    for r in rows:
        s = r["source"]
        n_img[s] += 1
        counts = defaultdict(int)
        if r["_lbl"].exists():
            for line in r["_lbl"].read_text().splitlines():
                if line.split():
                    counts[int(line.split()[0])] += 1
        for c in r["_exhaustive"]:
            cell[(s, c)][0] += 1
        for c, n in counts.items():
            cell[(s, c)][1 if c in r["_exhaustive"] else 2] += n
    sources = sorted(n_img)
    out = path("reports_dir") / "eval"
    out.mkdir(parents=True, exist_ok=True)
    recs = []
    for c in cls:
        for s in sources:
            ie, ge, gn = cell.get((s, c.id), [0, 0, 0])
            if ie == 0 and gn == 0:
                continue
            note = ("biased GT (D44)" if f"{c.name}/{s}" in biased else
                    "do not conclude" if ge < min_gt else "")
            recs.append({"class": c.name, "source": s, "images": n_img[s], "img_exhaustive": ie,
                         "gt_exhaustive": ge, "gt_non_exhaustive": gn, "note": note})
    with open(out / f"masking_table_{a.split}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)
    # compact matrix: GT boxes on exhaustive images; '.' = class not exhaustive in that source
    L = [f"# Masking table ({a.split}, {len(rows)} images)", "",
         f"Cell = GT boxes on images where the class is exhaustive / images exhaustive "
         f"('.' = never exhaustive -> predictions masked). '*' = < {min_gt} GT (do not conclude), "
         "'!' = D44 biased GT stratum.", "",
         "| class | " + " | ".join(f"{s} ({n_img[s]})" for s in sources) + " | clean sources |",
         "|---|" + "---:|" * len(sources) + "---:|"]
    for c in cls:
        cells, n_ok = [], 0
        for s in sources:
            ie, ge, _ = cell.get((s, c.id), [0, 0, 0])
            if ie == 0:
                cells.append(".")
                continue
            mark = "!" if f"{c.name}/{s}" in biased else "*" if ge < min_gt else ""
            n_ok += mark == ""
            cells.append(f"{ge}/{ie}{mark}")
        L.append(f"| {c.name} | " + " | ".join(cells) + f" | {n_ok} |")
    (out / f"masking_table_{a.split}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
