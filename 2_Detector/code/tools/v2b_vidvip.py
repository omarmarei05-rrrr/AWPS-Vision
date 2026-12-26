"""VIDVIP (Prof. Baba, D52/D64) -> AWPS records: class mapping, duplicates, group-aware split.

Source: the full release C:/AWPS_cache/phase2b/raw/vidvip_pub/vidvipo_full_2023_05_27/ (read only; the
10k zip is a byte-identical subset, D64). Labels stay private (laptop / Drive only).
Mapping (HANDOFF_PHASE2B_PLAN section 2): person, bicycle, car, motorbike->motorcycle, bus, truck,
traffic_light + signal_red + signal_blue -> traffic_light (a signal box lying inside a traffic_light
box, IoA >= 0.7, is dropped as a duplicate of its housing), crosswalk, stairs, door, pole + bollard ->
pole, safety-cone -> barrier. Dropped: steps (curbs, not stairs - not mapped until checked), bicycler,
braille_block, white_line, guardrail, fence, wall, signboard, bus_stop_sign, train, others.
Exhaustive per image: person, bicycle, car, motorcycle, bus, truck, traffic_light, crosswalk, stairs,
door, pole; safe exceptions: person/bicycle NOT exhaustive on images with a `bicycler` box (rider box
covers both; B2 fills them), stairs NOT exhaustive on images with a `steps` box. barrier never.
Duplicates: byte-identical jpgs -> first kept. Groups: pHash near-dups (Hamming <= 8, union-find); split
by group 80 / 10 / 10 (seed 0) -> train / val / test_vidvip (new, locked). File numbers are NOT walk
order (consecutive files: median pHash distance 30 = same as random pairs), so number windows are not
used (they chained 19k images into one group in the first run).
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from tools.v2b_common import N2I, RAW, WORK, HashIndex, jdump, log, phash_file

SRC = RAW / "vidvip_pub/vidvipo_full_2023_05_27/vidvipo_full_2023_05_27"
NAMES39 = (RAW / "vidvip_pub/names_c39.txt").read_text().split()
MAP = {"person": "person", "bicycle": "bicycle", "car": "car", "motorbike": "motorcycle", "bus": "bus",
       "truck": "truck", "traffic_light": "traffic_light", "signal_red": "traffic_light",
       "signal_blue": "traffic_light", "crosswalk": "crosswalk", "stairs": "stairs", "door": "door",
       "pole": "pole", "bollard": "pole", "safety-cone": "barrier"}
EXH = ["person", "bicycle", "car", "motorcycle", "bus", "truck", "traffic_light", "crosswalk", "stairs", "door", "pole"]
WINDOW = 20


def _hash(p):
    b = Path(p).read_bytes()
    return str(p), hashlib.md5(b).hexdigest(), phash_file(p)


def _ioa(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    ar = (a[2] - a[0]) * (a[3] - a[1])
    return ix * iy / ar if ar > 0 else 0.0


def convert(txt: Path):
    st = Counter()
    raw = []
    for l in txt.read_text(encoding="utf-8", errors="replace").splitlines():
        v = l.split()
        if len(v) < 5:
            continue
        k = int(float(v[0]))
        cx, cy, w, h = map(float, v[1:5])
        raw.append((NAMES39[k] if 0 <= k < len(NAMES39) else f"?{k}", [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]))
    present = {n for n, _ in raw}
    tl = [b for n, b in raw if n == "traffic_light"]
    lines = []
    for n, b in raw:
        st["src_" + n] += 1
        if n not in MAP:
            continue
        if n in ("signal_red", "signal_blue") and any(_ioa(b, t) >= 0.7 for t in tl):
            st["signal_inside_traffic_light_dropped"] += 1
            continue
        x1, y1, x2, y2 = (min(max(x, 0.0), 1.0) for x in b)
        if x2 - x1 < 1e-4 or y2 - y1 < 1e-4:
            st["degenerate"] += 1
            continue
        c = N2I[MAP[n]]
        lines.append(f"{c} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
        st["awps_" + MAP[n]] += 1
    exh = set(EXH)
    if "bicycler" in present:
        exh -= {"person", "bicycle"}
        st["images_with_bicycler"] += 1
    if "steps" in present:
        exh.discard("stairs")
        st["images_with_steps"] += 1
    return lines, exh, st


def run(workers: int = 8) -> list[dict]:
    out = WORK / "vidvip_records.json"
    if out.exists():
        return json.loads(out.read_text())
    jpgs = sorted(SRC.glob("*.jpg"))
    log(f"vidvip: {len(jpgs)} jpg, hashing ...")
    with Pool(workers) as p:
        hs = p.map(_hash, [str(x) for x in jpgs], chunksize=64)
    seen_md5, recs, st = {}, [], Counter()
    for (path, md5, ph), jp in zip(hs, jpgs):
        if md5 in seen_md5:
            st["byte_identical_dropped"] += 1
            continue
        seen_md5[md5] = jp.stem
        if ph is None:
            st["unreadable"] += 1
            continue
        lines, exh, s = convert(jp.with_suffix(".txt"))
        st.update(s)
        m = re.search(r"(\d+)$", jp.stem)
        recs.append({"iid": f"vidvip__{jp.stem}", "src": str(jp), "num": int(m.group(1)) if m else -1,
                     "phash": f"{ph:016x}", "labels": lines, "exh": sorted(exh)})
    # groups: union-find over pHash near-dups + consecutive-number windows
    par = list(range(len(recs)))

    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    idx = HashIndex()
    for i, r in enumerate(recs):
        h = int(r["phash"], 16)
        for j in idx.query(h):
            par[f(i)] = f(j)
        idx.add(h, str(i))
    groups = defaultdict(list)
    for i in range(len(recs)):
        groups[f(i)].append(i)
    sizes = sorted((len(v) for v in groups.values()), reverse=True)
    order = sorted(groups)
    random.Random(0).shuffle(order)
    n, split = len(recs), {}
    acc = 0
    for g in order:
        s = "train" if acc < 0.8 * n else ("val" if acc < 0.9 * n else "test_vidvip")
        for i in groups[g]:
            split[i] = s
        acc += len(groups[g])
    for i, r in enumerate(recs):
        r["split"] = split[i]
        r["group"] = f"vidvip_g{f(i)}"
    st["groups"] = len(groups)
    st["largest_groups"] = sizes[:5]
    st.update(Counter("split_" + r["split"] for r in recs))
    jdump(dict(st), WORK / "vidvip_report.json")
    jdump(recs, out)
    log(f"vidvip: {json.dumps({k: v for k, v in st.items() if not k.startswith('src_')})}")
    return recs


if __name__ == "__main__":
    run()
