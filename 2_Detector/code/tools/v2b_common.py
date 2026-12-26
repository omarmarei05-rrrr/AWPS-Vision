"""Shared helpers for the Phase 2b v2 build (tools/build_v2.py and its stages)."""
from __future__ import annotations

import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from awps_od.utils.classes import names

P2A = Path("C:/AWPS_cache/phase2a")
P2B = Path("C:/AWPS_cache/phase2b")
WORK = P2B / "build"
RAW = P2B / "raw"
V2P = P2A / "v2p_overlay"
MAN4 = P2A / "manifests4"
BASELINE_A = "C:/AWPS_cache/val_pack/runs/B_baselineA/weights/best.pt"
V2P_BEST = "C:/AWPS_cache/v2p/best.pt"
YOLO11X = "C:/AWPS_cache/phase2b/models/yolo11x.pt"
YOLOE = "C:/AWPS_cache/phase2b/models/yoloe-11l-seg.pt"
NEW = ["book", "bowl", "plate", "remote", "keyboard", "potted_plant", "clock", "umbrella", "lamp", "vase", "mouse"]
NAMES47 = names() + ["banknote", "text"] + NEW
N2I = {n: i for i, n in enumerate(NAMES47)}
BANKNOTE, TEXT = 34, 35
NC_V1 = 34
# new-class fill teachers (D61/D62): (teacher, operating conf); book has none (masked)
TEACHER = {"bowl": ("yolo11x", 0.30), "plate": ("owlv2b", 0.25), "remote": ("yolo11x", 0.25),
           "keyboard": ("yolo11x", 0.25), "potted_plant": ("yolo11x", 0.25), "clock": ("yolo11x", 0.30),
           "umbrella": ("yolo11x", 0.35), "lamp": ("yoloe11l", 0.10), "vase": ("yolo11x", 0.25),
           "mouse": ("yolo11x", 0.10)}
COCO_NAME = {"bowl": "bowl", "remote": "remote", "keyboard": "keyboard", "potted_plant": "potted plant",
             "clock": "clock", "umbrella": "umbrella", "vase": "vase", "mouse": "mouse", "book": "book"}
NEAR_DUP = 8   # config/pipeline.yaml validate.near_dup_hamming


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    with open(WORK / "build.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def write_lf(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def read_lines(p: Path) -> list[str]:
    return [l.strip() for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def yline(c: int, x1, y1, x2, y2, W, H) -> str | None:
    x1, x2 = max(0.0, min(x1, W)), max(0.0, min(x2, W))
    y1, y2 = max(0.0, min(y1, H)), max(0.0, min(y2, H))
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"


def nline(c: int, x1, y1, x2, y2) -> str | None:
    """normalised xyxy -> YOLO line. (Fixed 2026-10-15: it used to call yline with W = H = 1, whose >= 1 px
    check dropped EVERY normalised box -> the v2 build has no OI real boxes for the 10 new classes.)"""
    x1, x2 = max(0.0, min(x1, 1.0)), max(0.0, min(x2, 1.0))
    y1, y2 = max(0.0, min(y1, 1.0)), max(0.0, min(y2, 1.0))
    if x2 - x1 <= 1e-4 or y2 - y1 <= 1e-4:
        return None
    return f"{c} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"


def to_xyxy(lines: list[str], W: float, H: float):
    out = []
    for l in lines:
        v = l.split()
        c, cx, cy, w, h = int(v[0]), *map(float, v[1:5])
        out.append((c, [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]))
    return out


def box_iou(a, b) -> np.ndarray:
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    i = ix * iy
    ar = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return i / (ar(a)[:, None] + ar(b)[None, :] - i + 1e-9)


# ---- pHash ----------------------------------------------------------------------------------------
def phash_file(p) -> int | None:
    import imagehash
    from PIL import Image
    try:
        with Image.open(p) as im:
            return int(str(imagehash.phash(im.convert("RGB"), hash_size=8)), 16)
    except Exception:  # noqa: BLE001
        return None


class HashIndex:
    """Near-duplicate lookup (Hamming <= 8) on 64-bit pHashes; pigeonhole on 9 bit-chunks."""
    CH = [(i * 64 // 9, (i + 1) * 64 // 9) for i in range(9)]

    def __init__(self):
        self.h: list[int] = []
        self.tag: list[str] = []
        self.idx = [defaultdict(list) for _ in self.CH]

    def _keys(self, h: int):
        return [(h >> a) & ((1 << (b - a)) - 1) for a, b in self.CH]

    def add(self, h: int, tag: str) -> None:
        k = len(self.h)
        self.h.append(h)
        self.tag.append(tag)
        for d, key in zip(self.idx, self._keys(h)):
            d[key].append(k)

    def query(self, h: int, thr: int = NEAR_DUP) -> list[int]:
        cand = {k for d, key in zip(self.idx, self._keys(h)) for k in d.get(key, ())}
        return [k for k in cand if bin(self.h[k] ^ h).count("1") <= thr]


# ---- downloads ------------------------------------------------------------------------------------
def fetch_many(jobs: list[tuple[str, Path]], workers: int = 16, desc: str = "") -> list[str]:
    """[(url, dst)] -> failed urls. JPEG check; skips existing files; 3 tries each."""
    import requests
    s = requests.Session()
    s.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=workers))
    s.mount("http://", requests.adapters.HTTPAdapter(pool_maxsize=workers))

    def one(job):
        url, dst = job
        if dst.exists() and dst.stat().st_size > 0:
            return None
        for k in range(3):
            try:
                r = s.get(url, timeout=60)
                if r.status_code == 200 and r.content[:2] == b"\xff\xd8":
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    tmp = dst.with_suffix(".part")
                    tmp.write_bytes(r.content)
                    tmp.replace(dst)
                    return None
            except Exception:  # noqa: BLE001
                pass
            time.sleep(2 * (k + 1))
        return url
    failed, done = [], 0
    with ThreadPoolExecutor(workers) as ex:
        for r in ex.map(one, jobs):
            done += 1
            if r:
                failed.append(r)
            if done % 2000 == 0:
                log(f"  fetch {desc}: {done}/{len(jobs)} (failed {len(failed)})")
    return failed


def jdump(obj, p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj), encoding="utf-8")
    tmp.replace(p)
