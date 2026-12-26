"""AI-assisted review (Claude) of the data review pack, validated by humans on a sample.

Omar (2026-10-04): no time for ~3 h of human review per person. Claude reviews ALL cards of the
data pack with the same 5 verdicts and rules as docs/REVIEW_GUIDE.md; humans then validate a
stratified sample of Claude's verdicts (agree / disagree). Documented as "AI-assisted review,
validated by humans on a stratified sample" - never as a full human review (DECISIONS D42).

    # 1. unpack the card images + metadata from the pack HTML files
    python -m evaluation.ai_review extract --packs C:/AWPS_cache/review/awps_review_data --out C:/AWPS_cache/review/cards
    # 2. contact sheets of N cards for viewing (numbered tiles, card index + class + source)
    python -m evaluation.ai_review sheets --cards C:/AWPS_cache/review/cards --per-sheet 9
    # 3. verdicts typed per sheet -> CSV in the reviewer export format (reviewer_name claude_ai)
    python -m evaluation.ai_review merge --cards C:/AWPS_cache/review/cards --out reports/review/ai/claude_ai.csv
    # 4. human validation pack (seeded, stratified, non-OK over-represented, 3 reviewers)
    python -m evaluation.ai_review validation-pack --ai-csv reports/review/ai/claude_ai.csv \
        --cards C:/AWPS_cache/review/cards --out C:/AWPS_cache/review/validation
    # 5. agreement (overall + per class, % and Cohen's kappa) from the validation CSVs
    python -m evaluation.ai_review agreement --ai-csv reports/review/ai/claude_ai.csv --csv validation_csvs/*.csv
"""

from __future__ import annotations

import argparse
import base64
import csv
import glob
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

VERDICTS = ["ok", "wrong_class", "missing_box", "bad_box", "irrelevant"]
EXPORT_COLS = ["image_id", "source", "split", "class", "verdict", "note", "reviewer_name",
               "item_id", "pack", "overlap", "teacher", "box_id"]


# --------------------------------------------------------------------------- extract
def extract(packs: Path, out: Path) -> None:
    """Unique cards (item_id) from every pack HTML -> out/img/<k>.jpg + out/cards.csv."""
    (out / "img").mkdir(parents=True, exist_ok=True)
    seen, rows = set(), []
    for html in sorted(packs.glob("*.html")):
        t = html.read_text(encoding="utf-8")
        m = re.search(r"const PACK=\"([^\"]+)\", MODE=\"([^\"]+)\", DATA=(\[.*?\]);\n", t, re.S)
        if not m:
            raise SystemExit(f"cannot parse {html.name}")
        for d in json.loads(m.group(3)):
            if d["item_id"] in seen:
                continue                       # overlap copies: review each card once
            seen.add(d["item_id"])
            k = len(rows)
            (out / "img" / f"{k:05d}.jpg").write_bytes(base64.b64decode(d["img"]))
            rows.append({"k": k, "item_id": d["item_id"], "image_id": d["image_id"], "source": d["source"],
                         "split": d["split"], "class": d["class"], "exhaustive": d["exhaustive"],
                         "pack": m.group(1)})
    # review order: by class then source, so the same class is judged consistently in a row
    rows.sort(key=lambda r: (r["class"] == "*", r["class"], r["source"], r["k"]))
    for i, r in enumerate(rows):
        r["order"] = i
    with open(out / "cards.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} unique cards from {len(list(packs.glob('*.html')))} packs -> {out}")


def load_cards(cards: Path) -> list[dict]:
    rows = list(csv.DictReader(open(cards / "cards.csv", encoding="utf-8")))
    return sorted(rows, key=lambda r: int(r["order"]))


# --------------------------------------------------------------------------- sheets
def sheets(cards: Path, per_sheet: int, tile: int, start: int = 0) -> None:
    from PIL import Image, ImageDraw, ImageFont

    rows = [r for r in load_cards(cards) if int(r["order"]) >= start]
    out = cards / ("sheets" if per_sheet == 9 and start == 0 else f"sheets{per_sheet}_from{start}")
    out.mkdir(exist_ok=True)
    cols = math.ceil(math.sqrt(per_sheet))
    font = ImageFont.load_default()
    index = []
    for s in range(0, len(rows), per_sheet):
        chunk = rows[s:s + per_sheet]
        nrows = (len(chunk) + cols - 1) // cols
        head = 22
        g = Image.new("RGB", (cols * tile, nrows * (tile + head)), "white")
        d = ImageDraw.Draw(g)
        for j, r in enumerate(chunk):
            x, y = (j % cols) * tile, (j // cols) * (tile + head)
            im = Image.open(cards / "img" / f"{int(r['k']):05d}.jpg")
            im.thumbnail((tile, tile))
            g.paste(im, (x + (tile - im.width) // 2, y + head + (tile - im.height) // 2))
            ex = "" if r["class"] == "*" else (" EXH" if r["exhaustive"] == "True" else " non-exh")
            label = f"#{r['order']}  {r['class']}  | {r['source']} | {r['split']}{ex}"
            d.rectangle([x, y, x + tile - 2, y + head - 2], fill=(20, 20, 20))
            d.text((x + 4, y + 5), label[:70], fill=(255, 255, 0), font=font)
        name = f"sheet_{s // per_sheet:04d}.jpg"
        g.save(out / name, quality=88)
        index.append({"sheet": name, "first": chunk[0]["order"], "last": chunk[-1]["order"]})
    json.dump(index, open(out / "index.json", "w"), indent=0)
    print(f"{len(index)} sheets of {per_sheet} in {out}")


# --------------------------------------------------------------------------- merge
def parse_verdict_file(p: Path) -> dict[int, tuple[str, str]]:
    """Lines '<order> <verdict>[;<verdict>] [note...]' ; verdict 'ok' or VERDICTS names."""
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip() if not line.lstrip().startswith("#") else ""
        if not line:
            continue
        parts = line.split(maxsplit=2)
        k, v = int(parts[0]), parts[1]
        vs = v.split(";")
        bad = [x for x in vs if x not in VERDICTS]
        if bad or (len(vs) > 1 and "ok" in vs):
            raise SystemExit(f"{p.name}: bad verdict {v!r} on card {k}")
        out[k] = (v, parts[2] if len(parts) > 2 else "")
    return out


def merge(cards: Path, out: Path) -> None:
    rows = load_cards(cards)
    verdicts = {}
    for f in sorted((cards / "verdicts").glob("*.txt")):
        verdicts.update(parse_verdict_file(f))
    missing = [r["order"] for r in rows if int(r["order"]) not in verdicts]
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=EXPORT_COLS)
        w.writeheader()
        for r in rows:
            k = int(r["order"])
            if k not in verdicts:
                continue
            v, note = verdicts[k]
            w.writerow({"image_id": r["image_id"], "source": r["source"], "split": r["split"],
                        "class": r["class"], "verdict": v, "note": note, "reviewer_name": "claude_ai",
                        "item_id": r["item_id"], "pack": r["pack"], "overlap": 0, "teacher": "", "box_id": ""})
    c = Counter(verdicts[int(r["order"])][0] for r in rows if int(r["order"]) in verdicts)
    print(f"{len(rows) - len(missing)} / {len(rows)} cards have verdicts -> {out}; missing {len(missing)}")
    print("verdicts:", dict(c.most_common()))


# --------------------------------------------------------------------------- validation pack
def weighted_sample(rng: random.Random, rows: list[dict], n: int, weight) -> list[dict]:
    """n rows without replacement, P ~ weight(row) (Efraimidis-Spirakis keys)."""
    return sorted(rows, key=lambda r: rng.random() ** (1 / weight(r)), reverse=True)[:max(0, n)]


def weight_strata(ai: list[dict], sample: list[dict]) -> dict[str, str]:
    """item_id -> weighting stratum: class x AI verdict group (ok / non_ok); a class whose two
    cells are not both sampled collapses to the class alone, so every stratum has n >= 1."""
    cell = lambda r: (r["class"], "ok" if r["verdict"] == "ok" else "non_ok")  # noqa: E731
    pop, got = Counter(cell(r) for r in ai), Counter(cell(r) for r in sample)
    split_ok = {c for c, _ in pop if all(got[(c, g)] for g in ("ok", "non_ok") if pop[(c, g)])}
    return {r["item_id"]: "|".join(cell(r)) if r["class"] in split_ok else r["class"] for r in ai}


def validation_pack(ai_csv: Path, cards: Path, out: Path, private: Path, frac: float, seed: int,
                    reviewers: list[str], per_reviewer: int = 0, noisy: tuple[str, ...] = (),
                    non_ok_share: float = 0.6, shared: int = 10) -> None:
    """BLIND validation packs (the HTML never contains the AI verdict).

    Seeded sample: >= 1 card per (source x class) stratum, non-OK verdicts up to non_ok_share
    of the sample, the rest OK cards; noisy classes weighted x2 in both draws. Size =
    per_reviewer x reviewers (else frac of all cards); each card goes to one reviewer, plus
    `shared` extra cards given to ALL reviewers (human-human agreement). The answer key
    (AI verdicts, stratum, sampling_weight = N_h / n_h) goes to private/validation_items.csv."""
    rng = random.Random(seed)
    ai = list(csv.DictReader(open(ai_csv, encoding="utf-8")))
    k_of = {r["item_id"]: int(r["k"]) for r in load_cards(cards)}
    target = per_reviewer * len(reviewers) if per_reviewer else max(1, round(frac * len(ai)))
    w = lambda r: 2.0 if r["class"] in noisy else 1.0  # noqa: E731
    strata = defaultdict(list)
    for r in ai:
        strata[(r["source"], r["class"])].append(r)
    chosen = {}
    for key in sorted(strata):                                   # every stratum once
        r = rng.choice(strata[key])
        chosen[r["item_id"]] = r
    non_ok = [r for r in ai if r["verdict"] != "ok" and r["item_id"] not in chosen]
    cap = int(non_ok_share * target)                              # non-OK over-represented, capped
    for r in weighted_sample(rng, non_ok, cap - sum(v["verdict"] != "ok" for v in chosen.values()), w):
        chosen[r["item_id"]] = r
    ok = [r for r in ai if r["verdict"] == "ok" and r["item_id"] not in chosen]
    for r in weighted_sample(rng, ok, target - len(chosen), w):
        chosen[r["item_id"]] = r
    items = sorted(chosen.values(), key=lambda r: (r["class"], r["source"]))
    common = weighted_sample(rng, [r for r in ai if r["item_id"] not in chosen], shared, w)
    sample = items + common
    st = weight_strata(ai, sample)
    N, n = Counter(st[r["item_id"]] for r in ai), Counter(st[r["item_id"]] for r in sample)
    per = defaultdict(list)
    for i, r in enumerate(items):
        per[reviewers[i % len(reviewers)]].append(r)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*"):                                     # the key must never sit next to the packs
        old.unlink()
    for rv in reviewers:
        rs = per[rv] + common
        rng.shuffle(rs)                                           # shared cards not recognisable by position
        payload = [{"item_id": r["item_id"], "image_id": r["image_id"], "source": r["source"],
                    "split": r["split"], "class": r["class"],
                    "img": base64.b64encode((cards / "img" / f"{k_of[r['item_id']]:05d}.jpg").read_bytes()).decode()}
                   for r in rs]
        pid = f"validation_{rv}"
        fname = f"{rv.replace('_', '')}_validation.csv"
        (out / f"{pid}.html").write_text(VALIDATION_TEMPLATE.replace("__PACK__", pid).replace("__FILE__", fname)
                                         .replace("__DATA__", json.dumps(payload)), encoding="utf-8")
    private.mkdir(parents=True, exist_ok=True)
    with open(private / "validation_items.csv", "w", newline="", encoding="utf-8") as f:
        cols = ["item_id", "image_id", "source", "split", "class", "ai_verdict", "ai_note", "reviewer",
                "shared", "stratum", "N_stratum", "n_stratum", "sampling_weight"]
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        rows = [(rv, r, 0) for rv in reviewers for r in per[rv]] + [("all", r, 1) for r in common]
        for rv, r, sh in rows:
            h = st[r["item_id"]]
            wr.writerow({"item_id": r["item_id"], "image_id": r["image_id"], "source": r["source"],
                         "split": r["split"], "class": r["class"], "ai_verdict": r["verdict"],
                         "ai_note": r["note"], "reviewer": rv, "shared": sh, "stratum": h,
                         "N_stratum": N[h], "n_stratum": n[h], "sampling_weight": f"{N[h] / n[h]:.3f}"})
    nonok = sum(r["verdict"] != "ok" for r in sample)
    if noisy:
        print(f"noisy classes: {sum(r['class'] in noisy for r in sample)} cards "
              f"(population share {sum(r['class'] in noisy for r in ai) / len(ai):.0%})")
    print(f"validation pack: {len(sample)} unique cards ({len(sample) / len(ai):.1%} of {len(ai)}), "
          f"{len(strata)} source x class strata covered, {nonok} non-OK, {len(common)} shared by all; "
          f"{len(n)} weighting strata; per reviewer: "
          + ", ".join(f"{k} {len(per[k]) + len(common)}" for k in reviewers)
          + f"; answer key -> {private / 'validation_items.csv'}")


# --------------------------------------------------------------------------- agreement
def kappa(pairs: list[tuple[str, str]]) -> float:
    n = len(pairs)
    if n == 0:
        return float("nan")
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def agreement(ai_csv: Path, csvs: list[str], threshold: float, out: Path) -> None:
    ai = {r["item_id"]: r for r in csv.DictReader(open(ai_csv, encoding="utf-8"))}
    human = []
    for f in sorted({x for g in csvs for x in glob.glob(g)}):
        human += list(csv.DictReader(open(f, encoding="utf-8")))
    pairs, per_cls = [], defaultdict(list)
    for h in human:
        iid = h["item_id"]
        if iid not in ai or not h.get("verdict"):
            continue
        a = ai[iid]["verdict"]
        p = (a, h["verdict"])
        pairs.append(p)
        per_cls[ai[iid]["class"]].append(p)
    # binary view used for the decision table: error (wrong_class/bad_box/irrelevant) yes/no
    err = lambda v: "error" if set(v.split(";")) & {"wrong_class", "bad_box", "irrelevant"} else "no_error"  # noqa: E731
    L = ["# Human validation of the AI-assisted review", "",
         f"{len(pairs)} validated cards. Agreement = the blind human verdict equals Claude's verdict.", "",
         f"Overall: {sum(a == b for a, b in pairs) / max(1, len(pairs)):.1%} exact agreement, kappa "
         f"{kappa(pairs):.2f}; on error yes/no: "
         f"{sum(err(a) == err(b) for a, b in pairs) / max(1, len(pairs)):.1%}, kappa "
         f"{kappa([(err(a), err(b)) for a, b in pairs]):.2f}", "",
         "| class | n | exact agreement | kappa | error yes/no agreement | action |", "|---|---:|---:|---:|---:|---|"]
    flagged = []
    for c, ps in sorted(per_cls.items()):
        ag = sum(a == b for a, b in ps) / len(ps)
        eg = sum(err(a) == err(b) for a, b in ps) / len(ps)
        act = "use AI verdicts" if ag >= threshold else "FLAG: quick human pass"
        if ag < threshold:
            flagged.append(c)
        L.append(f"| {c} | {len(ps)} | {ag:.0%} | {kappa(ps):.2f} | {eg:.0%} | {act} |")
    L += ["", f"Threshold {threshold:.0%}. Flagged classes: {', '.join(flagged) or 'none'}.",
          "Small n per class -> wide uncertainty; the flag is conservative."]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


# --------------------------------------------------------------------------- decision (D43, AI-only)
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def decide(ai_csv: Path, selfcheck: Path, out: Path, accept: float = 0.10, reject: float = 0.30,
           min_n: int = 15) -> None:
    """Per source x class label-error rate (= share of non-OK verdicts), Wilson 95% CI:
    accept if upper < accept, reject if lower > reject, else fix; n < min_n -> spot-check.
    Strata without verdicts are listed as "not reviewed" (kept as-is).
    Plus the blind self-check: re-review verdicts vs the original ones."""
    ai = list(csv.DictReader(open(ai_csv, encoding="utf-8")))
    cards = load_cards(selfcheck.parent.parent)
    total = Counter((r["source"], r["class"]) for r in cards)
    by = defaultdict(list)
    for r in ai:
        by[(r["source"], r["class"])].append(r)
    rows = []
    for (src, cls) in sorted(total, key=lambda kv: (kv[1] == "*", kv[1], kv[0])):
        rs = by.get((src, cls), [])
        n, k = len(rs), sum(r["verdict"] != "ok" for r in rs)
        if n == 0:
            rows.append({"source": src, "class": cls, "n": 0, "non_ok": 0, "rate": float("nan"), "lo": float("nan"),
                         "hi": float("nan"), "decision": "not reviewed", "kinds": {},
                         "top_notes": f"{total[(src, cls)]} cards skipped (D43), kept as-is"})
            continue
        lo, hi = wilson(k, n)
        act = ("spot-check" if n < min_n else "accept" if hi < accept else "reject" if lo > reject else "fix")
        kinds = Counter(r["verdict"] for r in rs if r["verdict"] != "ok")
        notes = Counter(r["note"] for r in rs if r["verdict"] != "ok" and r["note"])
        rows.append({"source": src, "class": cls, "n": n, "non_ok": k, "rate": k / n, "lo": lo, "hi": hi,
                     "decision": act, "kinds": dict(kinds.most_common()),
                     "top_notes": ("" if n == total[(src, cls)] else f"partial: {n} of {total[(src, cls)]} cards; ")
                     + "; ".join(f"{t} ({c})" for t, c in notes.most_common(3))})
    # self-check: blind re-review vs original verdicts
    order_of = {int(r["order"]): r["item_id"] for r in cards}
    first = {r["item_id"]: r["verdict"] for r in ai}
    sc = parse_verdict_file(selfcheck)
    pairs = [(first[order_of[o]], v) for o, (v, _) in sorted(sc.items())]
    err = lambda v: "non_ok" if v != "ok" else "ok"  # noqa: E731
    ex = sum(a == b for a, b in pairs) / len(pairs)
    eb = sum(err(a) == err(b) for a, b in pairs) / len(pairs)
    flips = Counter(f"{a} -> {b}" for a, b in pairs if a != b)
    n_all, k_all = len(ai), sum(r["verdict"] != "ok" for r in ai)
    lo, hi = wilson(k_all, n_all)
    dec = Counter(r["decision"] for r in rows)
    L = ["# Data review decision table (AI-only review, D43 rev. 2026-10-04)", "",
         f"{n_all} of {len(cards)} review cards judged by Claude (no human labels); the rest are not reviewed. Non-OK = wrong_class, missing_box, "
         f"bad_box or irrelevant. Overall non-OK rate {k_all / n_all:.1%} (95% CI {lo:.1%}-{hi:.1%}), "
         "unweighted over the review sample.", "",
         f"**Self-check (blind re-review of {len(pairs)} random cards, seed 2026):** exact agreement "
         f"{ex:.0%} (kappa {kappa(pairs):.2f}); OK vs non-OK agreement {eb:.0%} "
         f"(kappa {kappa([(err(a), err(b)) for a, b in pairs]):.2f}). Disagreements: "
         + (", ".join(f"{k} x{c}" for k, c in flips.most_common()) or "none") + ".",
         "Self-consistency is not accuracy: it bounds random noise in the verdicts, not systematic bias.", "",
         f"Rule: accept if upper 95% CI < {accept:.0%}; reject if lower CI > {reject:.0%}; otherwise fix; "
         f"n < {min_n} -> spot-check. Decisions: " + ", ".join(f"{k} {v}" for k, v in sorted(dec.items())) + ".", "",
         "| class | source | n | non-OK | rate | 95% CI | decision | main issues |",
         "|---|---|---:|---:|---:|---|---|---|"]
    for r in rows:
        if not r["n"]:
            L.append(f"| {r['class']} | {r['source']} | 0 | - | - | - | not reviewed | {r['top_notes']} |")
            continue
        L.append(f"| {r['class']} | {r['source']} | {r['n']} | {r['non_ok']} | {r['rate']:.0%} | "
                 f"{r['lo']:.0%}-{r['hi']:.0%} | {r['decision']} | {r['top_notes']} |")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    with open(out.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["class", "source", "n", "non_ok", "rate", "lo", "hi", "decision", "kinds", "top_notes"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "rate": f"{r['rate']:.3f}", "lo": f"{r['lo']:.3f}", "hi": f"{r['hi']:.3f}",
                        "kinds": json.dumps(r["kinds"])})
    print("\n".join(L[:9]))


VALIDATION_TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>AWPS validation __PACK__</title>
<style>
:root{--bg:#f6f6f4;--fg:#1d1d1b;--muted:#6b6b66;--card:#fff;--line:#d9d9d4;--ok:#1e7d3a;--bad:#b3261e;--sel:#1f4fd1}
@media (prefers-color-scheme: dark){:root{--bg:#161615;--fg:#ececea;--muted:#a3a39e;--card:#22221f;--line:#3a3a36;--ok:#5cc47a;--bad:#ff8a80;--sel:#8fb0ff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.4 system-ui,Segoe UI,Roboto,sans-serif}
header{position:sticky;top:0;background:var(--card);border-bottom:1px solid var(--line);padding:8px 16px;display:flex;gap:12px;flex-wrap:wrap;align-items:center}
header input{font:inherit;padding:4px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg)}
main{max-width:980px;margin:0 auto;padding:12px 16px}.muted{color:var(--muted);font-size:13px}
.chip{border:1px solid var(--line);border-radius:12px;padding:1px 8px;margin-right:6px;background:var(--card)}
.img{background:#000;border-radius:6px}.img img{max-width:100%;max-height:68vh;display:block;margin:0 auto}
button{font:inherit;padding:6px 12px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg);cursor:pointer}
button.on{outline:3px solid var(--sel);font-weight:600}.row{display:flex;gap:8px;flex-wrap:wrap;margin:8px 0}
textarea{width:100%;font:inherit;padding:6px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg)}
</style></head><body>
<header><strong>AWPS - validation review</strong><span class="muted">__PACK__</span>
<label>Your name <input id="who" size="14" placeholder="reviewer_1"></label><span id="count" class="muted"></span>
<button id="export">Export CSV</button></header>
<main>
<div id="meta"></div>
<div class="img"><img id="im" alt="card under validation"></div>
<div class="row" id="corr"></div>
<textarea id="note" placeholder="Optional note"></textarea>
<div class="row"><button id="prev">&larr; Previous</button><button id="next">Next &rarr;</button>
<span class="muted">Keys: 1 OK (next) · 2 Wrong class · 3 Missing box · 4 Bad box · 5 Irrelevant · Enter/&rarr; next · &larr; back</span></div>
</main>
<script>
const PACK="__PACK__", FILE="__FILE__", DATA=__DATA__, V=[["ok","OK"],["wrong_class","Wrong class"],["missing_box","Missing box"],["bad_box","Bad box"],["irrelevant","Irrelevant image"]];
const KEY="awps_val_"+PACK; let ans={}, i=0;
try{const s=JSON.parse(localStorage.getItem(KEY)||"{}"); ans=s.ans||{}; i=s.i||0; document.getElementById("who").value=s.who||"";}catch(e){}
const $=id=>document.getElementById(id);
function save(){try{localStorage.setItem(KEY,JSON.stringify({ans,i,who:$("who").value}))}catch(e){}}
function cur(){return ans[DATA[i].item_id]||(ans[DATA[i].item_id]={v:null,note:""})}
function show(){const d=DATA[i],a=cur(); $("im").src="data:image/jpeg;base64,"+d.img;
 $("meta").innerHTML=[["card",(i+1)+" / "+DATA.length],["source",d.source],["split",d.split],["class",d.class==="*"?"all boxes":d.class]].map(([k,v])=>`<span class="chip">${k}: <b>${v}</b></span>`).join("");
 $("corr").innerHTML='<span class="muted">Verdict (one, priority irrelevant &gt; wrong class &gt; bad box &gt; missing box):</span>'+V.map(([k,l],j)=>`<button data-c="${k}" class="${a.v===k?"on":""}">${j+1} ${l}</button>`).join("");
 $("note").value=a.note; const n=DATA.filter(d=>(ans[d.item_id]||{}).v!=null).length; $("count").textContent=`${n} / ${DATA.length} done`;}
function go(s){i=Math.max(0,Math.min(DATA.length-1,i+s)); save(); show();}
function setV(k){const a=cur(); a.v=k; save(); if(k==="ok") go(1); else show();}
document.addEventListener("click",e=>{const b=e.target.closest("button"); if(!b) return; if(b.dataset.c) setV(b.dataset.c);});
$("prev").onclick=()=>go(-1); $("next").onclick=()=>go(1);
$("note").addEventListener("input",e=>{cur().note=e.target.value; save();}); $("who").addEventListener("input",save);
document.addEventListener("keydown",e=>{if(e.target.tagName==="TEXTAREA"||e.target.tagName==="INPUT")return; const k=e.key.toLowerCase();
 if(k.length===1&&"12345".includes(k)){setV(V[+k-1][0]);e.preventDefault();}
 else if(k==="enter"||k==="arrowright"){go(1);e.preventDefault();} else if(k==="arrowleft"){go(-1);e.preventDefault();}});
function q(s){s=String(s??"");return /[",\n]/.test(s)?'"'+s.replace(/"/g,'""')+'"':s;}
$("export").onclick=()=>{const who=$("who").value.trim(); if(!who){alert("Type your name first.");return;}
 const cols=["item_id","image_id","source","split","class","verdict","note","reviewer_name","pack"], L=[cols.join(",")];
 for(const d of DATA){const a=ans[d.item_id]; if(!a||a.v==null) continue;
  L.push([d.item_id,d.image_id,d.source,d.split,d.class,a.v,a.note,who,PACK].map(q).join(","));}
 const el=document.createElement("a"); el.href=URL.createObjectURL(new Blob([L.join("\n")+"\n"],{type:"text/csv"})); el.download=FILE; document.body.appendChild(el); el.click(); el.remove();};
i=Math.min(i,DATA.length-1); show();
</script></body></html>
"""


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract"); e.add_argument("--packs", required=True); e.add_argument("--out", required=True)
    s = sub.add_parser("sheets"); s.add_argument("--cards", required=True)
    s.add_argument("--per-sheet", type=int, default=9); s.add_argument("--tile", type=int, default=640)
    s.add_argument("--start", type=int, default=0, help="first card order (resume)")
    m = sub.add_parser("merge"); m.add_argument("--cards", required=True); m.add_argument("--out", required=True)
    v = sub.add_parser("validation-pack"); v.add_argument("--ai-csv", required=True); v.add_argument("--cards", required=True)
    v.add_argument("--out", required=True); v.add_argument("--frac", type=float, default=0.10)
    v.add_argument("--seed", type=int, default=0)
    v.add_argument("--reviewers", nargs="+", default=["reviewer_1", "reviewer_2", "reviewer_3"])
    v.add_argument("--per-reviewer", type=int, default=0, help="cards per reviewer (overrides --frac)")
    v.add_argument("--noisy", nargs="*", default=[], help="classes weighted x2 in the sample")
    v.add_argument("--non-ok-share", type=float, default=0.6)
    v.add_argument("--shared", type=int, default=10, help="extra cards given to every reviewer")
    v.add_argument("--private", required=True, help="folder for the answer key (never shipped)")
    g = sub.add_parser("agreement"); g.add_argument("--ai-csv", required=True); g.add_argument("--csv", nargs="+", required=True)
    g.add_argument("--threshold", type=float, default=0.85); g.add_argument("--out", default="reports/review/ai/agreement.md")
    dc = sub.add_parser("decide"); dc.add_argument("--ai-csv", required=True)
    dc.add_argument("--selfcheck", required=True, help="<cards>/selfcheck/sc_verdicts.txt")
    dc.add_argument("--out", default="reports/review/ai/decision_table.md")
    a = ap.parse_args(argv)
    if a.cmd == "extract":
        extract(Path(a.packs), Path(a.out))
    elif a.cmd == "sheets":
        sheets(Path(a.cards), a.per_sheet, a.tile, a.start)
    elif a.cmd == "merge":
        merge(Path(a.cards), Path(a.out))
    elif a.cmd == "validation-pack":
        validation_pack(Path(a.ai_csv), Path(a.cards), Path(a.out), Path(a.private), a.frac, a.seed,
                        a.reviewers, a.per_reviewer, tuple(a.noisy), a.non_ok_share, a.shared)
    elif a.cmd == "decide":
        decide(Path(a.ai_csv), Path(a.selfcheck), Path(a.out))
    else:
        agreement(Path(a.ai_csv), a.csv, a.threshold, Path(a.out))


if __name__ == "__main__":
    main()
