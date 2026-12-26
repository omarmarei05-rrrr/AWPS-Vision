"""OI label fix for val + locked test (D77, Omar 2026-10-15, decided BEFORE any v3 result).

The v2 build (D64) lost every real Open Images box of the 10 new classes (tools/v2b_common.nline bug, fixed in
3ff8ac5) although those classes are in the image's exhaustive set. v3 restored them on train; this restores them
on val and the locked splits of the v2 overlay. Labels only: no image is added, removed or opened.

    <awps venv>/python -m tools.oi_label_fix            # dry run: counts per split / class, nothing written
    <awps venv>/python -m tools.oi_label_fix --apply    # before/after copies + in-place edit

In-place write (same file, truncated) keeps the hard links of C:/AWPS_cache/v2_eval/labels in step.
Copies: C:/AWPS_cache/phase3/oi_fix/{before,after}/<split>/<image_id>.txt + changes.json. Nothing deleted.
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

from tools import build_v2 as B
from tools.v2b_common import N2I, NAMES47, nline, read_lines

OVERLAY = Path("C:/AWPS_cache/phase2b/v2_overlay")
OUT = Path("C:/AWPS_cache/phase3/oi_fix")
SPLITS = ("val",) + B.LOCKED


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args(argv)
    assert len(NAMES47) == 47
    recs = [r for r in json.loads((B.WORK / "records_dedup.json").read_text())
            if r["source"] == "openimages_v7" and r["split"] in SPLITS]
    oib, _ = B.load_oi({r["iid"].split("__", 1)[1] for r in recs})
    changes, cnt, imgs = [], Counter(), Counter()
    for r in recs:
        add = [l for l in (nline(N2I[c], *b) for c, b in oib.get(r["iid"].split("__", 1)[1], []) if c in r["exh"]) if l]
        if not add:
            continue
        p = OVERLAY / "labels" / r["split"] / f"{Path(r['img_rel']).stem}.txt"
        old = read_lines(p)
        dup = [l for l in add if l in old]
        assert not dup, f"{p}: OI box already present {dup[:2]} - fix already applied?"
        changes.append({"split": r["split"], "image_id": r["iid"], "label": str(p), "added": add})
        imgs[r["split"]] += 1
        for l in add:
            cnt[(r["split"], NAMES47[int(l.split()[0])])] += 1
    summary = {"images": dict(imgs), "boxes": {s: {c: n for (sp, c), n in cnt.items() if sp == s} for s in SPLITS},
               "boxes_total": sum(cnt.values())}
    print(json.dumps(summary, indent=1))
    if not a.apply:
        print("dry run: nothing written")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    for c in changes:
        p = Path(c["label"])
        for side in ("before", "after"):
            (OUT / side / c["split"]).mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, OUT / "before" / c["split"] / p.name)
        text = p.read_bytes().decode()
        nl = "" if not text or text.endswith("\n") else "\n"
        with open(p, "w", encoding="utf-8", newline="\n") as f:          # same inode -> v2_eval links follow
            f.write(text + nl + "\n".join(c["added"]) + "\n")
        shutil.copy2(p, OUT / "after" / c["split"] / p.name)
    (OUT / "changes.json").write_text(json.dumps({"summary": summary, "changes": changes}, indent=1), encoding="utf-8")
    print(f"applied: {len(changes)} label files; copies + changes.json in {OUT}")


if __name__ == "__main__":
    main()
