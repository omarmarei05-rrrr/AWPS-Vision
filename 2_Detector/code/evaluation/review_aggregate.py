"""Merge the reviewers' CSV exports and recommend an action per (source x class).

    python -m evaluation.review_aggregate --csv review_csvs/*.csv --items reports/review/data/items.csv
    python -m evaluation.review_aggregate --mode pseudo --csv pseudo_csvs/*.csv \
        --items reports/review/pseudo/items.csv --pseudo-csv <work>/pseudo/boxes.csv

Data mode, per stratum (train/val: source x class; test / test_T2: split x source, class "*"):
  * n reviewed cards; ERROR rate = cards with wrong_class, bad_box or irrelevant, with a Wilson
    95% CI; MISSING-box rate reported separately (never a reason to reject: pseudo-labels fill
    missing boxes); count of "microbus" notes (DECISIONS D37)
  * agreement on the overlap cards (reviewed twice): % agreement and Cohen's kappa on
    "error yes/no", overall and per stratum
  * action (config review.accept_max_error / reject_min_error):
        error <= 10%    accept
        10% < e <= 25%  fix by script if the errors are of one fixable kind (remap a label,
                        filter irrelevant images), otherwise accept with a documented note
        error > 25%     reject this source for this class
    test / test_T2 strata are never "rejected": wrong items are listed for correction
    (pipeline/apply_corrections.py, logged) - no tuning against the test set.
Pseudo mode: precision (= OK share) per class x teacher with Wilson CI, and per class weighted
by each teacher's share of the pseudo boxes (--pseudo-csv).
Each card counts once: the primary reviewer's verdict (items.csv) is used for the rates, the
second reviewer's only for agreement. Nothing is applied automatically.
Output: reports_dir/review/review_summary_<mode>.md and .csv
"""

from __future__ import annotations

import argparse
import glob
import math
from collections import Counter, defaultdict

from awps_od.utils.config import path, resolve_path
from pipeline.common import pipeline_config, read_csv, setup_logging, write_csv

log = setup_logging("review_aggregate")
ERRORS = {"wrong_class", "bad_box", "irrelevant"}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def kappa(pairs: list[tuple[bool, bool]]) -> float:
    n = len(pairs)
    if n == 0:
        return float("nan")
    po = sum(a == b for a, b in pairs) / n
    pa, pb = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def load_answers(files: list[str]) -> dict[str, dict[str, dict]]:
    """item_id -> reviewer -> {verdicts:set, note}. Later exports of the same card win."""
    ans: dict[str, dict[str, dict]] = defaultdict(dict)
    for f in files:
        for r in read_csv(resolve_path(f)):
            iid = r.get("item_id") or f"{r['image_id']}|{r['class']}"
            v = {x for x in r["verdict"].split(";") if x}
            if v:
                ans[iid][r["reviewer_name"].strip()] = {"v": v, "note": r.get("note", ""), "row": r}
    return ans


def action(err: float, kinds: Counter, split: str, rcfg: dict, n: int = 10**9) -> str:
    if n < rcfg.get("min_cards_to_decide", 15):
        return f"too few cards (n={n}) to decide - Omar decides"
    if split in ("test", "test_T2"):
        return "accept" if err <= rcfg["accept_max_error"] else \
            "list wrong items for correction (apply_corrections.py, logged; no tuning)"
    if err <= rcfg["accept_max_error"]:
        return "accept"
    if err > rcfg["reject_min_error"]:
        return "REJECT this source for this class"
    top, n = (kinds.most_common(1) or [("", 0)])[0]
    if top == "wrong_class" and n >= 0.7 * sum(kinds.values()):
        return "fix by script: check/remap the source label feeding this class"
    if top == "irrelevant" and n >= 0.7 * sum(kinds.values()):
        return "fix by script: filter the irrelevant image type, re-review"
    return "accept with documented note"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--csv", nargs="+", required=True, help="reviewer exports (globs allowed)")
    ap.add_argument("--items", required=True, help="items.csv written by pipeline.review_pack")
    ap.add_argument("--mode", choices=["data", "pseudo"], default="data")
    ap.add_argument("--pseudo-csv", help="pseudo boxes.csv, to weight teachers per class")
    a = ap.parse_args(argv)
    rcfg = pipeline_config()["review"]
    files = sorted({f for g in a.csv for f in glob.glob(str(resolve_path(g)))})
    if not files:
        raise SystemExit(f"no CSV files match {a.csv}")
    items = {r["item_id"]: r for r in read_csv(resolve_path(a.items))}
    ans = load_answers(files)
    unknown = [i for i in ans if i not in items]
    if unknown:
        log.warning("%d answered cards are not in items.csv (other pack/seed?) - ignored", len(unknown))

    strata: dict[str, list[dict]] = defaultdict(list)
    pairs_all: list[tuple[bool, bool]] = []
    pairs_by: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    for iid, it in items.items():
        got = ans.get(iid, {})
        if not got:
            continue
        primary = got.get(it["primary"]) or next(iter(got.values()))
        strata[it["stratum"]].append({"it": it, "v": primary["v"], "note": primary["note"]})
        if it.get("second") and it["primary"] in got and it["second"] in got:
            p = (bool(got[it["primary"]]["v"] & ERRORS), bool(got[it["second"]]["v"] & ERRORS))
            pairs_all.append(p)
            pairs_by[it["stratum"]].append(p)

    rows = []
    for s, cards in sorted(strata.items()):
        it0 = cards[0]["it"]
        n = len(cards)
        kinds = Counter(k for c in cards for k in c["v"] & ERRORS)
        k_err = sum(bool(c["v"] & ERRORS) for c in cards)
        k_ok = sum(c["v"] == {"ok"} for c in cards)
        k_miss = sum("missing_box" in c["v"] for c in cards)
        lo, hi = wilson(k_err, n)
        pp = pairs_by.get(s, [])
        row = {"stratum": s, "source": it0["source"], "class": it0["class"],
               "split": it0["split"] if it0["class"] == "*" else "train/val", "n": n,
               "planned": sum(1 for x in items.values() if x["stratum"] == s),
               "error_rate": round(k_err / n, 3), "error_ci95": f"[{lo:.2f}, {hi:.2f}]",
               "wrong_class": kinds["wrong_class"], "bad_box": kinds["bad_box"],
               "irrelevant": kinds["irrelevant"], "missing_rate": round(k_miss / n, 3),
               "microbus_notes": sum("microbus" in c["note"].lower() for c in cards),
               "overlap_pairs": len(pp),
               "agreement": round(sum(x == y for x, y in pp) / len(pp), 2) if pp else "",
               "action": action(k_err / n, kinds, it0["split"] if it0["class"] == "*" else "", rcfg, n)}
        if a.mode == "pseudo":
            plo, phi = wilson(k_ok, n)
            row.update({"precision": round(k_ok / n, 3), "precision_ci95": f"[{plo:.2f}, {phi:.2f}]",
                        "teacher": it0.get("teacher", ""),
                        "action": "keep teacher for class" if k_ok / n >= 1 - rcfg["accept_max_error"]
                        else "raise conf floor / drop teacher for class" if k_ok / n < 1 - rcfg["reject_min_error"]
                        else "keep, raise conf floor"})
        rows.append(row)

    out = path("reports_dir") / "review"
    out.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0]) if rows else ["stratum"]
    write_csv(out / f"review_summary_{a.mode}.csv", rows, cols)
    kap = kappa(pairs_all)
    agree = sum(x == y for x, y in pairs_all) / len(pairs_all) if pairs_all else float("nan")
    reviewers = Counter(r for g in ans.values() for r in g)
    L = [f"# Human review summary ({a.mode} pack)", "",
         f"CSV files: {len(files)}; reviewers: " + ", ".join(f"{r} ({n} cards)" for r, n in reviewers.items()),
         f"Cards reviewed: {sum(len(c) for c in strata.values())} of {len(items)} planned.",
         f"Agreement on {len(pairs_all)} double-reviewed cards (error yes/no): {agree:.0%}, "
         f"Cohen's kappa {kap:.2f} (> 0.6 = substantial).", "",
         "Error = wrong class + bad box + irrelevant image (Wilson 95% CI). Missing boxes are "
         "reported separately and never cause a rejection. Thresholds: accept <= "
         f"{rcfg['accept_max_error']:.0%}, reject > {rcfg['reject_min_error']:.0%}.", ""]
    if a.mode == "data":
        L += ["| stratum | n | error | 95% CI | wrong cls | bad box | irrelevant | missing | "
              "microbus notes | overlap agree | action |", "|---|---:|---:|---|---:|---:|---:|---:|---:|---|---|"]
        for r in rows:
            L.append(f"| {r['stratum']} | {r['n']}/{r['planned']} | {r['error_rate']:.0%} | {r['error_ci95']} | "
                     f"{r['wrong_class']} | {r['bad_box']} | {r['irrelevant']} | {r['missing_rate']:.0%} | "
                     f"{r['microbus_notes']} | {r['agreement'] if r['overlap_pairs'] else '-'} "
                     f"({r['overlap_pairs']}) | {r['action']} |")
    else:
        L += ["| class x teacher | n | precision | 95% CI | wrong cls | bad box | irrelevant | action |",
              "|---|---:|---:|---|---:|---:|---:|---|"]
        for r in rows:
            L.append(f"| {r['stratum']} | {r['n']} | {r['precision']:.0%} | {r['precision_ci95']} | "
                     f"{r['wrong_class']} | {r['bad_box']} | {r['irrelevant']} | {r['action']} |")
        if a.pseudo_csv:
            share = Counter((p["class"], p["teacher"]) for p in read_csv(resolve_path(a.pseudo_csv)))
            L += ["", "Per-class precision weighted by each teacher's share of the pseudo boxes:", "",
                  "| class | pseudo boxes | est. precision |", "|---|---:|---:|"]
            by_cls = defaultdict(list)
            for r in rows:
                by_cls[r["class"]].append(r)
            for c, rs in sorted(by_cls.items()):
                tot = sum(share[(c, r["teacher"])] for r in rs)
                if tot:
                    est = sum(share[(c, r["teacher"])] * r["precision"] for r in rs) / tot
                    L.append(f"| {c} | {tot} | {est:.0%} |")
    (out / f"review_summary_{a.mode}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
