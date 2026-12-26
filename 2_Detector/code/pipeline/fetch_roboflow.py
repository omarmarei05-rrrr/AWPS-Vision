"""Roboflow Universe sources: probe versions via the API, then download the unaugmented export.

    python -m pipeline.fetch_roboflow --probe                  # all family=roboflow sources
    python -m pipeline.fetch_roboflow --probe --sources rf_escalator_ih3jv
    python -m pipeline.fetch_roboflow                          # download verified sources

Needs ROBOFLOW_API_KEY in .env. --probe works on unverified sources (it only reads metadata)
and writes datasets/research/roboflow_probe.json: per version the image count, split sizes,
preprocessing and augmentation. A version is "clean" when its augmentation block is empty
(Roboflow bakes augmentations into exports as extra near-duplicate images) - the chosen
version must be clean. Resize "Stretch" preprocessing distorts aspect ratios and is flagged.
Download requires registry status verified and `roboflow: {workspace, project, version}`.
"""

from __future__ import annotations

import argparse
import json
import re
import os
import time
import zipfile

from awps_od.utils.config import PROJECT_ROOT, load_yaml, path
from pipeline.common import (
    _session, download, finish_archive, load_registry, raw_dir, record_checksum, require_verified,
    setup_logging,
)

log = setup_logging("fetch_roboflow")
API = "https://api.roboflow.com"


def api_key() -> str:
    path("registry")  # forces .env loading
    k = os.environ.get("ROBOFLOW_API_KEY", "")
    if not k:
        raise SystemExit("ROBOFLOW_API_KEY is empty - add it to .env (see ACTION REQUIRED).")
    return k


def ws_project(entry: dict) -> tuple[str, str]:
    rf = entry.get("roboflow") or {}
    if rf.get("workspace") and rf.get("project"):
        return rf["workspace"], rf["project"]
    parts = entry["url"].rstrip("/").split("/")
    return parts[-2], parts[-1]


def api_get(s, url: str, params: dict, min_interval: float = 2.0, retries: int = 5):
    """GET with polite pacing and 429 handling (honours Retry-After up to 15 min)."""
    for attempt in range(retries):
        time.sleep(min_interval)
        r = s.get(url, params=params, timeout=120)
        if r.status_code != 429:
            return r
        wait = min(900, int(r.headers.get("retry-after", 60)))
        log.warning("429 from Roboflow; waiting %d s", wait)
        time.sleep(wait)
    return r


def probe(slugs: dict[str, dict]) -> None:
    """slugs: {'workspace/project': extra-info}. Writes datasets/research/roboflow_probe.json."""
    s, key = _session(), api_key()
    out_file = path("registry").parent / "research" / "roboflow_probe.json"
    results = json.loads(out_file.read_text()) if out_file.exists() else {}
    for slug, extra in slugs.items():
        ws, proj = slug.split("/")
        r = api_get(s, f"{API}/{ws}/{proj}", {"api_key": key})
        if r.status_code != 200:
            results[slug] = {"error": f"HTTP {r.status_code}: {r.text[:200]}", **extra}
            log.warning("%s: HTTP %d", slug, r.status_code)
            continue
        d = r.json()
        vers = []
        for v in d.get("versions", []):
            aug = v.get("augmentation") or {}
            pre = v.get("preprocessing") or {}
            vers.append({
                "id": v.get("id"), "images": v.get("images"), "splits": v.get("splits"),
                "preprocessing": pre, "augmentation": aug, "clean": not aug,
                "stretch": "stretch" in json.dumps(pre).lower(),
                "exports": v.get("exports", []),
            })
        pd = d.get("project", {})
        results[slug] = {
            **extra, "checked_on": time.strftime("%Y-%m-%d"), "license": pd.get("license"),
            "type": pd.get("type"), "images": pd.get("images"),
            # project-level class counts from the API are NOT reliable (seen: 9,560 images
            # with escalator=10, object=-2); real counts come from the export.
            "classes_api_unreliable": pd.get("classes"),
            "versions": vers,
            "clean_versions": [v["id"] for v in vers if v["clean"]],
            "clean_unstretched_versions": [v["id"] for v in vers if v["clean"] and not v["stretch"]],
        }
        log.info("%s: %s, %s imgs, %d versions, clean=%d, clean+unstretched=%d", slug,
                 pd.get("license"), pd.get("images"), len(vers), len(results[slug]["clean_versions"]),
                 len(results[slug]["clean_unstretched_versions"]))
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(results, indent=1), encoding="utf-8")


def download_export(slug: str, version: str | int, out_dir, fmt: str = "yolov8") -> None:
    """Download + extract one Roboflow version export (resumable) into out_dir/export."""
    ws, proj = slug.split("/")
    marker = out_dir / ".extracted"
    if marker.exists():
        return
    s, key = _session(), api_key()
    for _ in range(60):   # Roboflow builds a missing export on request; poll until ready
        r = api_get(s, f"{API}/{ws}/{proj}/{version}/{fmt}", {"api_key": key}, min_interval=10)
        r.raise_for_status()
        if "export" in r.json():
            break
    link = r.json()["export"]["link"]
    z = download(link, out_dir / f"{proj}_v{version}_{fmt}.zip")
    record_checksum(out_dir.name, z, f"{API}/{ws}/{proj}/{version}/{fmt}")
    skipped = 0
    with zipfile.ZipFile(z) as zf:
        for m in zf.infolist():   # Windows MAX_PATH: skip (and count) members with too-long paths
            if len(str(out_dir / "export" / m.filename)) > 240:
                skipped += 1
                continue
            zf.extract(m, out_dir / "export")
    if skipped:
        log.warning("%s v%s: %d files skipped (path too long)", slug, version, skipped)
    marker.touch()
    finish_archive(z)


RF_SUFFIX = re.compile(r"^(?P<stem>.+)_(?P<ext>jpe?g|png|bmp|webp)\.rf\.[0-9a-f]{32}\.\w+$", re.I)


def original_name(export_name: str) -> str | None:
    """'cairo_frame10_jpg.rf.<32 hex>.jpg' -> 'cairo_frame10.jpg' (the uploaded file name)."""
    m = RF_SUFFIX.match(export_name)
    return f"{m['stem']}.{m['ext']}" if m else None


def _closest_original(export_img, hits, tmp, max_mad: float = 12.0):
    """Download every candidate original, keep the one whose stretch matches the export best
    (mean abs. difference on 64x64 grey < max_mad); None if no candidate is close enough."""
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(export_img) as im:
        ref = np.asarray(im.convert("L").resize((64, 64)), dtype=np.float32)
    best = (None, 1e9)
    for k, (owner, iid) in enumerate(hits):
        cand = tmp.with_name(f"{tmp.name}.{k}")
        download(f"https://source.roboflow.com/{owner}/{iid}/original.jpg", cand)
        with Image.open(cand) as im:
            a = np.asarray(ImageOps.exif_transpose(im).convert("L").resize((64, 64)), dtype=np.float32)
        d = float(np.abs(a - ref).mean())
        if d < best[1]:
            if best[0] is not None:
                best[0].unlink()
            best = (cand, d)
        else:
            cand.unlink()
    if best[0] is None or best[1] > max_mad:
        if best[0] is not None:
            best[0].unlink()
        return None
    os.replace(best[0], tmp)
    return tmp


def unstretch(slug: str, out_dir) -> None:
    """Replace "Stretch to WxH" export images by the uploaded originals (resumable).

    A stretch is a per-axis linear rescale, so normalized YOLO boxes are valid on the original
    image unchanged. Only allowed when the version's preprocessing is a pure resize (no crop,
    tile or isolate), which the registry entry asserts with roboflow.unstretch: true.
    """
    from PIL import Image, ImageOps

    marker = out_dir / ".unstretched"
    if marker.exists():
        return
    s, key = _session(), api_key()
    url = f"{API}/{slug}/search"
    by_name: dict[str, list[tuple[str, str]]] = {}
    off, total = 0, None
    while total is None or off < total:
        r = s.post(url, params={"api_key": key}, timeout=180,
                   json={"limit": 250, "offset": off, "fields": ["id", "name", "owner"]})
        r.raise_for_status()
        d = r.json()
        total = d["total"]
        for x in d["results"]:
            by_name.setdefault(x["name"].replace(" ", "-"), []).append((x["owner"], x["id"]))
        off += 250
        time.sleep(1)
    done = ambiguous = missing = 0
    for p in sorted((out_dir / "export").rglob("*")):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png") or "images" not in p.parts:
            continue
        hits = by_name.get(original_name(p.name) or "", [])
        if not hits:
            missing += 1
            continue
        tmp = p.with_name(p.name + ".orig")
        if len(hits) > 1:   # same upload name used twice: pick the original closest to the export
            tmp = _closest_original(p, hits, tmp)
            if tmp is None:
                ambiguous += 1
                continue
        else:
            owner, iid = hits[0]
            download(f"https://source.roboflow.com/{owner}/{iid}/original.jpg", tmp)
        with Image.open(tmp) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.save(p.with_suffix(".tmp.jpg"), "JPEG", quality=95)
        os.replace(p.with_suffix(".tmp.jpg"), p)
        tmp.unlink()
        done += 1
    log.info("%s: %d images replaced by originals, %d ambiguous names, %d not found (kept "
             "stretched)", slug, done, ambiguous, missing)
    if missing + ambiguous > 0.05 * max(1, done + missing + ambiguous):
        raise SystemExit(f"{slug}: too many images without a unique original - check by hand")
    marker.touch()


def fetch(name: str) -> None:
    entry = require_verified(name)
    rf = entry.get("roboflow") or {}
    if not rf.get("version"):
        raise SystemExit(f"{name}: set roboflow.version (a clean version from --probe) first")
    slug = "/".join(ws_project(entry))
    download_export(slug, rf["version"], raw_dir(name))
    if rf.get("unstretch"):
        unstretch(slug, raw_dir(name))
    log.info("%s ready", name)


def fetch_for_audit(items: list[str]) -> None:
    """Audit-only download ('slug@version=name'): no registry status is changed and the data is
    not processed - it only feeds pipeline/audit_source.py so a human can verify the source."""
    for it in items:
        spec, name = it.split("=")
        slug, version = spec.split("@")
        try:
            download_export(slug, version, raw_dir(name))
            log.info("audit copy of %s v%s -> %s", slug, version, raw_dir(name))
        except Exception as e:  # noqa: BLE001 - keep going with the other sources
            log.error("%s failed: %s", it, e)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--probe", action="store_true", help="probe registry roboflow sources")
    ap.add_argument("--probe-candidates", action="store_true",
                    help="probe every slug in config/roboflow_candidates.yaml")
    ap.add_argument("--sources", nargs="*")
    ap.add_argument("--for-audit", nargs="*", metavar="SLUG@VER=NAME",
                    help="download exports for visual audit only (no processing)")
    a = ap.parse_args(argv)
    if a.for_audit:
        return fetch_for_audit(a.for_audit)
    reg = load_registry()
    names = a.sources or [n for n, e in reg.items() if e.get("family") == "roboflow"]
    if a.probe_candidates:
        cands = load_yaml(PROJECT_ROOT / "config" / "roboflow_candidates.yaml")["candidates"]
        probe({c["slug"]: {k: v for k, v in c.items() if k != "slug"} for c in cands})
    elif a.probe:
        probe({"/".join(ws_project(reg[n])): {"source": n} for n in names})
    else:
        for n in names:
            fetch(n)


if __name__ == "__main__":
    main()
