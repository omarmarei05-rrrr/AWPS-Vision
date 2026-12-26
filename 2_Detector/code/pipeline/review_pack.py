"""Human review packs: self-contained offline HTML pages the team uses to check the labels.

    python -m pipeline.review_pack                       # data pack (section R, CPU, after A)
    python -m pipeline.review_pack --mode pseudo --pseudo-csv <work>/pseudo/boxes.csv   # after B

Data pack (seeded, config/pipeline.yaml -> review):
  * per (source x AWPS class) in train+val: up to `per_stratum` images containing the class.
    The card highlights that class; the verdict is about that class only.
  * `t2_images` from test_T2 (every T2 sub-source, incl. egypt) and `test_images` from test:
    the verdict is about ALL boxes on the image (class "*").
Pseudo pack: per (AWPS class x teacher) up to `pseudo_per_stratum` single pseudo boxes; the
verdict is about that one box -> per-class / per-teacher pseudo-label precision.

Every card is assigned to one of the reviewers; `overlap` (10%) of the cards also go to a
second reviewer so agreement can be measured (evaluation/review_aggregate.py). Each reviewer's
cards are cut into packs of `pack_size` cards, ordered by stratum (same class in a row).

Output (reports_dir/review/<mode>/, zipped to <out>.zip; target < `max_zip_mb`):
    reviewer_<k>_pack_<nn>.html   one self-contained page each (images embedded, works offline)
    REVIEW_GUIDE.md               docs/REVIEW_GUIDE.md
    split_plan.csv / SPLIT_PLAN.md  which pack goes to whom, overlap cards
    items.csv                     every card (item_id, image_id, source, split, class, ...)
Read-only on the dataset: it never changes a label. Corrections go through
pipeline/apply_corrections.py and are logged (docs/DECISIONS.md + manifest).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import random
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path

from awps_od.utils.classes import names
from awps_od.utils.config import PROJECT_ROOT, path, resolve_path
from pipeline.common import pipeline_config, read_csv, read_yolo, setup_logging, split_list, write_csv

log = setup_logging("review_pack")

VERDICTS = ["ok", "wrong_class", "missing_box", "bad_box", "irrelevant"]
PALETTE = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180),
           (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212), (0, 128, 128)]


# --------------------------------------------------------------------------- sampling
def load_split_rows(data_dir: Path) -> list[dict]:
    rows = read_csv(data_dir / "manifests" / "all.csv")
    return [r for r in rows if r["status"] == "ok" and r["split"] in ("train", "val", "test", "test_T2")]


def image_file(data_dir: Path, r: dict) -> Path:
    return next((data_dir / "images" / r["split"]).glob(f"{r['image_id']}.*"))


def real_boxes(data_dir: Path, r: dict):
    return read_yolo(data_dir / "labels_real" / r["split"] / f"{r['image_id']}.txt")


def sample_data_items(data_dir: Path, rcfg: dict, seed: int) -> list[dict]:
    rng = random.Random(seed)
    cls = names()
    rows = load_split_rows(data_dir)
    strata: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        if r["split"] not in ("train", "val"):
            continue
        for c in sorted({b.cls for b in real_boxes(data_dir, r)}):
            strata[(r["source"], cls[c])].append(r)
    items = []
    for (src, c), rs in sorted(strata.items()):
        for r in rng.sample(rs, min(rcfg["per_stratum"], len(rs))):
            items.append(item(r, c, "train/val", exhaustive=c in split_list(r["exhaustive_classes"])))
    for split, n in (("test_T2", rcfg["t2_images"]), ("test", rcfg["test_images"])):
        pool = [r for r in rows if r["split"] == split]
        by_src: dict[str, list[dict]] = defaultdict(list)
        for r in pool:
            by_src[r["source"]].append(r)
        # every sub-source gets an equal share (T2-egypt must not vanish next to larger sets)
        share = max(1, n // max(1, len(by_src)))
        chosen = []
        for s in sorted(by_src):
            chosen += rng.sample(by_src[s], min(share, len(by_src[s])))
        rest = [r for r in pool if r not in chosen]
        chosen += rng.sample(rest, min(max(0, n - len(chosen)), len(rest)))
        items += [item(r, "*", split, exhaustive=True) for r in chosen]
    return items


def item(r: dict, cls_name: str, stratum_split: str, exhaustive: bool, **extra) -> dict:
    return {"item_id": f"{r['image_id']}|{cls_name}" + (f"|{extra['teacher']}|{extra['box_id']}"
                                                        if "teacher" in extra else ""),
            "image_id": r["image_id"], "source": r["source"], "split": r["split"],
            "class": cls_name, "stratum": f"{r['source']} x {cls_name}" if stratum_split ==
            "train/val" else f"{r['split']} x {r['source']}", "exhaustive": exhaustive,
            "tags": r.get("tags", ""), **extra}


def sample_pseudo_items(data_dir: Path, pseudo_csv: Path, rcfg: dict, seed: int) -> list[dict]:
    rng = random.Random(seed)
    by_id = {r["image_id"]: r for r in load_split_rows(data_dir) if r["split"] == "train"}
    strata: dict[tuple[str, str], list[tuple[int, dict]]] = defaultdict(list)
    for k, p in enumerate(read_csv(pseudo_csv)):
        if p["image_id"] in by_id:
            strata[(p["class"], p["teacher"])].append((k, p))
    items = []
    for (c, t), ps in sorted(strata.items()):
        for k, p in rng.sample(ps, min(rcfg["pseudo_per_stratum"], len(ps))):
            it = item(by_id[p["image_id"]], c, "train/val", exhaustive=False, teacher=t, box_id=k,
                      conf=p["conf"], box=[float(p[x]) for x in ("cx", "cy", "w", "h")])
            it["stratum"] = f"{c} x {t}"
            items.append(it)
    return items


# --------------------------------------------------------------------------- assignment
def assign(items: list[dict], reviewers: list[str], overlap: float, seed: int) -> dict[str, list[dict]]:
    """Round-robin inside each stratum (every reviewer sees every class), plus `overlap` of the
    cards duplicated to the next reviewer. Returns reviewer -> cards (stratum order)."""
    rng = random.Random(seed + 1)
    out: dict[str, list[dict]] = {r: [] for r in reviewers}
    by_stratum: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_stratum[it["stratum"]].append(it)
    k = 0
    for s in sorted(by_stratum):
        for it in by_stratum[s]:
            it["primary"] = reviewers[k % len(reviewers)]
            k += 1
    dup = set(rng.sample(range(len(items)), round(overlap * len(items))))
    for i, it in enumerate(items):
        out[it["primary"]].append({**it, "overlap": i in dup})
        if i in dup:
            second = reviewers[(reviewers.index(it["primary"]) + 1) % len(reviewers)]
            it["second"] = second
            out[second].append({**it, "overlap": True})
    for r in reviewers:
        out[r].sort(key=lambda it: (it["stratum"], it["item_id"]))
    return out


# --------------------------------------------------------------------------- rendering
def render(data_dir: Path, it: dict, max_side: int, quality: int) -> str:
    from PIL import Image, ImageDraw, ImageFont

    r = {"image_id": it["image_id"], "split": it["split"]}
    with Image.open(image_file(data_dir, r)) as im:
        im = im.convert("RGB")
        s = min(1.0, max_side / max(im.size))
        im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))))
    W, H = im.size
    d = ImageDraw.Draw(im)
    font = ImageFont.load_default()
    cls = names()
    if "box" in it:                                   # pseudo: one box only
        boxes = [(it["class"], it["box"], True, None)]
    else:   # k = line index in labels_real, printed on test/T2 cards for apply_corrections.py
        boxes = [(cls[b.cls], (b.cx, b.cy, b.w, b.h), it["class"] in ("*", cls[b.cls]), k)
                 for k, b in enumerate(real_boxes(data_dir, r))]
    # context boxes first (thin, grey), target boxes on top (thick, colored)
    for name, (cx, cy, w, h), target, k in sorted(boxes, key=lambda x: x[2]):
        x1, y1, x2, y2 = (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H
        col = PALETTE[cls.index(name) % len(PALETTE)] if target else (160, 160, 160)
        d.rectangle([x1, y1, x2, y2], outline=col, width=3 if target else 1)
        if target or it["class"] == "*":
            name = f"{k}:{name}" if it["class"] == "*" else name
            tw = d.textlength(name, font=font)
            ty = y1 - 12 if y1 >= 12 else y1
            d.rectangle([x1, ty, x1 + tw + 4, ty + 12], fill=col)
            d.text((x1 + 2, ty), name, fill=(0, 0, 0) if sum(col) > 380 else (255, 255, 255), font=font)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


def write_pack(cards: list[dict], data_dir: Path, out: Path, pack_id: str, reviewer: str,
               mode: str, rcfg: dict) -> None:
    payload = []
    for it in cards:
        payload.append({
            "item_id": it["item_id"], "image_id": it["image_id"], "source": it["source"],
            "split": it["split"], "class": it["class"], "exhaustive": it["exhaustive"],
            "overlap": it.get("overlap", False), "teacher": it.get("teacher", ""),
            "box_id": it.get("box_id", ""), "conf": it.get("conf", ""),
            "img": render(data_dir, it, rcfg["max_side"], rcfg["jpeg_quality"])})
    html = (TEMPLATE.replace("__PACK_ID__", pack_id).replace("__REVIEWER__", reviewer)
            .replace("__MODE__", mode).replace("__DATA__", json.dumps(payload)))
    out.write_text(html, encoding="utf-8")


def fit_size(items: list[dict], data_dir: Path, rcfg: dict, n_reviews: int, seed: int,
             probe: int = 30) -> None:
    """Pick the first (max_side, jpeg_quality) whose PREDICTED zip size (30 rendered cards x
    card-reviews, base64 deflates back to ~raw JPEG size) stays under max_zip_mb with 5% margin."""
    rng = random.Random(seed + 2)
    sample = rng.sample(items, min(probe, len(items)))
    ladder = [(rcfg["max_side"], rcfg["jpeg_quality"]), (576, 55), (512, 50), (448, 45)]
    for side, q in ladder:
        kb = sum(len(render(data_dir, it, side, q)) * 3 / 4 for it in sample) / max(1, len(sample)) / 1e3
        est = kb * 1.03 * n_reviews / 1e3     # +3%: HTML/JSON overhead (measured on the sample)
        log.info("size check: max_side %d, quality %d -> ~%.0f KB/card, ~%.0f MB zip", side, q, kb, est)
        if est <= 0.95 * rcfg["max_zip_mb"]:
            rcfg["max_side"], rcfg["jpeg_quality"] = side, q
            return
    rcfg["max_side"], rcfg["jpeg_quality"] = ladder[-1]
    log.warning("even %s exceeds the %d MB target; lower review.per_stratum", ladder[-1], rcfg["max_zip_mb"])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=["data", "pseudo"], default="data")
    ap.add_argument("--pseudo-csv", help="work_dir/pseudo/boxes.csv (mode pseudo)")
    ap.add_argument("--data-dir", help="default: processed_dir")
    ap.add_argument("--out", help="default: reports_dir/review/<mode>")
    ap.add_argument("--per-stratum", type=int, help="override review.per_stratum (tests)")
    a = ap.parse_args(argv)
    cfg = pipeline_config()
    rcfg = dict(cfg["review"])
    if a.per_stratum:
        rcfg["per_stratum"] = rcfg["pseudo_per_stratum"] = a.per_stratum
    data_dir = resolve_path(a.data_dir) if a.data_dir else path("processed_dir")
    out = resolve_path(a.out) if a.out else path("reports_dir") / "review" / a.mode
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    seed = cfg["seed"]
    if a.mode == "data":
        items = sample_data_items(data_dir, rcfg, seed)
    else:
        if not a.pseudo_csv:
            raise SystemExit("--pseudo-csv is required for --mode pseudo")
        items = sample_pseudo_items(data_dir, resolve_path(a.pseudo_csv), rcfg, seed)
    reviewers = rcfg["reviewers"]
    per_rev = assign(items, reviewers, rcfg["overlap"], seed)
    fit_size(items, data_dir, rcfg, sum(len(v) for v in per_rev.values()), seed)
    plan = []
    for rv, cards in per_rev.items():
        for k in range(0, len(cards), rcfg["pack_size"]):
            pack_id = f"{a.mode}_{rv}_pack_{k // rcfg['pack_size'] + 1:02d}"
            chunk = cards[k:k + rcfg["pack_size"]]
            write_pack(chunk, data_dir, out / f"{pack_id}.html", pack_id, rv, a.mode, rcfg)
            plan.append({"pack": f"{pack_id}.html", "reviewer": rv, "cards": len(chunk),
                         "overlap_cards": sum(c["overlap"] for c in chunk),
                         "strata": len({c["stratum"] for c in chunk})})
            log.info("wrote %s (%d cards)", pack_id, len(chunk))
    cols = ["item_id", "image_id", "source", "split", "class", "stratum", "exhaustive", "primary",
            "second", "teacher", "box_id", "conf", "tags"]
    write_csv(out / "items.csv", items, cols)
    write_csv(out / "split_plan.csv", plan, ["pack", "reviewer", "cards", "overlap_cards", "strata"])
    secs = rcfg["seconds_per_card"]
    L = [f"# Review split plan ({a.mode} pack)", "",
         f"{len(items)} cards, {sum(len(v) for v in per_rev.values())} card-reviews "
         f"({rcfg['overlap']:.0%} overlap reviewed twice). Seed {seed}.", "",
         "| reviewer | packs | cards | of which overlap | est. hours |", "|---|---:|---:|---:|---:|"]
    for rv, cards in per_rev.items():
        L.append(f"| {rv} | {sum(p['reviewer'] == rv for p in plan)} | {len(cards)} | "
                 f"{sum(c['overlap'] for c in cards)} | {len(cards) * secs / 3600:.1f} |")
    L += ["", f"Time estimate: {secs} s per card (look, press a key; add a note when needed).", "",
          "| pack | reviewer | cards | overlap cards | strata |", "|---|---|---:|---:|---:|"]
    L += [f"| {p['pack']} | {p['reviewer']} | {p['cards']} | {p['overlap_cards']} | {p['strata']} |"
          for p in plan]
    (out / "SPLIT_PLAN.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    shutil.copy2(PROJECT_ROOT / "docs" / "REVIEW_GUIDE.md", out / "REVIEW_GUIDE.md")
    z = out.with_suffix(".zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(out.iterdir()):
            zf.write(f, f"awps_review_{a.mode}/{f.name}")
    mb = z.stat().st_size / 1e6
    log.info("wrote %s: %.1f MB, %d cards, %d packs", z, mb, len(items), len(plan))
    if mb > rcfg["max_zip_mb"]:
        log.warning("zip is %.0f MB > target %d MB: lower review.jpeg_quality or max_side",
                    mb, rcfg["max_zip_mb"])


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AWPS review __PACK_ID__</title>
<style>
:root{--bg:#f6f6f4;--fg:#1d1d1b;--muted:#6b6b66;--card:#fff;--line:#d9d9d4;--ok:#1e7d3a;--bad:#b3261e;--sel:#1f4fd1}
@media (prefers-color-scheme: dark){:root{--bg:#161615;--fg:#ececea;--muted:#a3a39e;--card:#22221f;--line:#3a3a36;--ok:#5cc47a;--bad:#ff8a80;--sel:#8fb0ff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.4 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
header{position:sticky;top:0;background:var(--card);border-bottom:1px solid var(--line);padding:8px 16px;display:flex;gap:12px;flex-wrap:wrap;align-items:center;z-index:2}
header input{font:inherit;padding:4px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg)}
.bar{flex:1;min-width:160px;height:8px;background:var(--line);border-radius:4px;overflow:hidden}.bar i{display:block;height:100%;background:var(--ok);width:0}
button{font:inherit;padding:6px 12px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg);cursor:pointer}
button.on{outline:3px solid var(--sel);font-weight:600}button.primary{background:var(--sel);color:#fff;border-color:var(--sel)}
main{max-width:980px;margin:0 auto;padding:12px 16px}
.meta{display:flex;gap:8px;flex-wrap:wrap;margin:6px 0;font-size:14px}.meta b{font-weight:600}.chip{border:1px solid var(--line);border-radius:12px;padding:1px 8px;background:var(--card)}
.q{font-size:17px;margin:8px 0}.q b{color:var(--sel)}
.img{background:#000;border-radius:6px;text-align:center}.img img{max-width:100%;max-height:70vh;display:block;margin:0 auto}
.verdicts{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0}.verdicts button kbd{opacity:.7;margin-right:4px}
textarea{width:100%;min-height:44px;font:inherit;padding:6px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg)}
.nav{display:flex;gap:8px;justify-content:space-between;margin-top:8px}.muted{color:var(--muted);font-size:13px}
</style></head><body>
<header>
  <strong>AWPS review</strong><span class="muted">__PACK_ID__ · for __REVIEWER__</span>
  <label>Your name <input id="who" placeholder="e.g. reviewer_1" size="14"></label>
  <span id="count" class="muted"></span><div class="bar"><i id="prog"></i></div>
  <button id="export" class="primary">Export CSV</button>
</header>
<main>
  <div class="meta" id="meta"></div>
  <div class="q" id="q"></div>
  <div class="img"><img id="im" alt="image under review"></div>
  <div class="verdicts" id="verdicts"></div>
  <textarea id="note" placeholder="Optional note (what is wrong, which object)"></textarea>
  <div class="nav"><button id="prev">&larr; Previous</button>
    <span class="muted">Keys: 1 OK (next) · 2 Wrong class · 3 Missing box · 4 Bad box · 5 Irrelevant · Enter/&rarr; next · &larr; back · N next unreviewed</span>
    <button id="next">Next &rarr;</button></div>
</main>
<script>
const PACK="__PACK_ID__", MODE="__MODE__", DATA=__DATA__;
const V=[["ok","OK"],["wrong_class","Wrong class"],["missing_box","Missing box"],["bad_box","Bad box"],["irrelevant","Irrelevant image"]];
const KEY="awps_review_"+PACK; let ans={}, i=0;
try{const s=JSON.parse(localStorage.getItem(KEY)||"{}"); ans=s.ans||{}; i=s.i||0; document.getElementById("who").value=s.who||"";}catch(e){}
function save(){try{localStorage.setItem(KEY,JSON.stringify({ans,i,who:document.getElementById("who").value}))}catch(e){}}
const $=id=>document.getElementById(id);
function cur(){return ans[DATA[i].item_id]||(ans[DATA[i].item_id]={v:[],note:""})}
function q(d){
  if(MODE==="pseudo") return `Is the ONE box a correct <b>${d.class}</b>? (teacher ${d.teacher}, conf ${d.conf})`;
  if(d.class==="*") return `Check <b>all</b> boxes on this image (every class).`;
  return `Check the <b>${d.class}</b> boxes (thick, coloured). Grey boxes are other classes - ignore them.`;
}
function show(){
  const d=DATA[i], a=cur();
  $("im").src="data:image/jpeg;base64,"+d.img;
  $("meta").innerHTML=[["card",`${i+1} / ${DATA.length}`],["source",d.source],["split",d.split],["class",d.class],
    ["image",d.image_id]].map(([k,v])=>`<span class="chip">${k}: <b>${v}</b></span>`).join("")+
    (d.class!=="*"&&MODE==="data"?`<span class="chip">this source boxes every ${d.class}: <b>${d.exhaustive?"yes":"no - missing boxes expected"}</b></span>`:"");
  $("q").innerHTML=q(d);
  $("verdicts").innerHTML=V.map(([k,l],j)=>`<button data-v="${k}" class="${a.v.includes(k)?"on":""}"><kbd>${j+1}</kbd>${l}</button>`).join("");
  $("note").value=a.note; progress();
}
function progress(){const n=DATA.filter(d=>(ans[d.item_id]||{v:[]}).v.length).length;
  $("count").textContent=`${n} / ${DATA.length} reviewed`; $("prog").style.width=(100*n/DATA.length)+"%";}
function toggle(k){const a=cur();
  if(k==="ok"){a.v=["ok"]; save(); show(); go(1); return;}
  a.v=a.v.filter(x=>x!=="ok"); a.v=a.v.includes(k)?a.v.filter(x=>x!==k):a.v.concat(k); save(); show();}
function go(s){i=Math.max(0,Math.min(DATA.length-1,i+s)); save(); show(); window.scrollTo(0,0);}
$("verdicts").addEventListener("click",e=>{const b=e.target.closest("button"); if(b) toggle(b.dataset.v);});
$("note").addEventListener("input",e=>{cur().note=e.target.value; save();});
$("who").addEventListener("input",save);
$("prev").onclick=()=>go(-1); $("next").onclick=()=>go(1);
document.addEventListener("keydown",e=>{
  if(e.target.tagName==="TEXTAREA"||e.target.tagName==="INPUT"){if(e.key==="Escape")e.target.blur(); return;}
  const n="12345".indexOf(e.key); if(n>=0){toggle(V[n][0]); e.preventDefault(); return;}
  if(e.key==="Enter"||e.key==="ArrowRight"){go(1); e.preventDefault();}
  else if(e.key==="ArrowLeft"){go(-1); e.preventDefault();}
  else if(e.key==="n"||e.key==="N"){const j=DATA.findIndex(d=>!(ans[d.item_id]||{v:[]}).v.length); if(j>=0){i=j; save(); show();}}
});
function csvq(s){s=String(s??""); return /[",\n]/.test(s)?'"'+s.replace(/"/g,'""')+'"':s;}
$("export").onclick=()=>{
  const who=$("who").value.trim(); if(!who){alert("Type your name first (top bar)."); $("who").focus(); return;}
  const cols=["image_id","source","split","class","verdict","note","reviewer_name","item_id","pack","overlap","teacher","box_id"];
  const lines=[cols.join(",")];
  for(const d of DATA){const a=ans[d.item_id]; if(!a||!a.v.length) continue;
    lines.push([d.image_id,d.source,d.split,d.class,a.v.join(";"),a.note,who,d.item_id,PACK,d.overlap?1:0,d.teacher,d.box_id].map(csvq).join(","));}
  const n=lines.length-1; if(n<DATA.length&&!confirm(`${DATA.length-n} cards are not reviewed yet. Export the ${n} done so far?`)) return;
  const a=document.createElement("a"); a.href=URL.createObjectURL(new Blob([lines.join("\n")+"\n"],{type:"text/csv"}));
  a.download=`${PACK}__${who.replace(/[^A-Za-z0-9_-]+/g,"_")}.csv`; document.body.appendChild(a); a.click(); a.remove();
};
i=Math.min(i,DATA.length-1); show();
</script></body></html>
"""

if __name__ == "__main__":
    main()
