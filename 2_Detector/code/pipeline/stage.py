"""Per-source checkpoints on Google Drive: makes the Colab build resumable and IS the dataset store.

    python -m pipeline.stage --pack coco2017 lvis_v1       # after fetch + convert of a unit
    python -m pipeline.stage --restore coco2017 lvis_v1    # exit 0 if restored, 3 if not staged
    python -m pipeline.stage --restore-all                 # B/C runtimes: every staged unit
    python -m pipeline.stage --status

/content is wiped when Colab disconnects. After a unit (one source, or a source plus its overlay
sources, e.g. coco2017 + lvis_v1) is fetched and converted, --pack writes to $AWPS_STAGE_DIR:

    <unit>/work.tar     work_dir/<source>/ (records + source labels) [+ coco_train2017_phash.csv]
    <unit>/images.tar   ONLY the images harmonize selects (raw_dir/<source>/...), long side
                        resized to stage.max_side (labels are normalized, so they stay valid)
    <unit>/DONE         json: fingerprint of every config the selection depends on + sizes

run_all restores a unit whose DONE fingerprint matches instead of re-downloading it. A changed
mapping / select config / taxonomy changes the fingerprint -> the unit is rebuilt from scratch.
Nothing on Drive is ever deleted or overwritten by this script except the unit being re-packed
(its DONE marker is written last, so an interrupted pack is simply redone).
Without AWPS_STAGE_DIR (laptop) staging is off and every command is a no-op.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import tarfile
import time
from pathlib import Path

from awps_od.utils.config import load_yaml, path
from pipeline.common import (
    RECORD_COLUMNS, load_registry, pipeline_config, raw_dir, read_csv, setup_logging, work_dir,
    write_csv,
)

log = setup_logging("stage")
EMPTY_UNIT = 4          # exit code: unit converted to nothing (run_all marks it FAILED)


def stage_root() -> Path | None:
    d = os.environ.get("AWPS_STAGE_DIR", "")
    return Path(d) if d else None


def stage_cfg() -> dict:
    """config/pipeline.yaml -> stage, with AWPS_STAGE_MAX_SIDE as a notebook-level override."""
    c = dict(pipeline_config().get("stage", {}))
    if os.environ.get("AWPS_STAGE_MAX_SIDE"):
        c["max_side"] = int(os.environ["AWPS_STAGE_MAX_SIDE"])
    if os.environ.get("AWPS_STAGE_REENCODE_QUALITY"):
        c["reencode_quality"] = int(os.environ["AWPS_STAGE_REENCODE_QUALITY"])
    return c


def unit_name(sources: list[str]) -> str:
    return "+".join(sources)


def units(verified: list[str]) -> list[list[str]]:
    """Group overlay sources with the source they annotate (lvis_v1 -> coco2017)."""
    from pipeline.harmonize import select_cfg

    reg = load_registry()
    groups: dict[str, list[str]] = {}
    for n in verified:
        base = select_cfg(n, reg[n]).get("overlay_on")
        groups.setdefault(base if base in verified else n, []).append(n)
    return [sorted(g, key=lambda s: s != k) for k, g in groups.items()]   # base first


def fingerprint(sources: list[str]) -> str:
    """Everything the selected image set depends on."""
    reg = load_registry()
    cfg = pipeline_config()
    parts = [json.dumps(cfg.get("sources", {}), sort_keys=True),
             json.dumps(cfg.get("harmonize", {}), sort_keys=True),
             json.dumps(stage_cfg(), sort_keys=True), json.dumps(cfg.get("seed")),
             path("classes").read_text(encoding="utf-8")]
    for s in sources:
        parts.append(json.dumps(reg[s], sort_keys=True, default=str))
        m = path("class_mapping_dir") / f"{s}.yaml"
        parts.append(m.read_text(encoding="utf-8") if m.exists() else "")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


def _marker(sources: list[str]) -> Path:
    return stage_root() / unit_name(sources) / "DONE"


def is_staged(sources: list[str]) -> bool:
    if stage_root() is None:
        return False
    m = _marker(sources)
    if not m.exists():
        return False
    return json.loads(m.read_text())["fingerprint"] == fingerprint(sources)


def _extract(tar_path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path) as tf:
        tf.extractall(dest, filter="data") if hasattr(tarfile, "data_filter") else tf.extractall(dest)


def restore(sources: list[str]) -> bool:
    if not is_staged(sources):
        return False
    d = stage_root() / unit_name(sources)
    t0 = time.time()
    _extract(d / "work.tar", path("work_dir"))
    _extract(d / "images.tar", path("raw_dir"))
    log.info("restored %s from Drive in %.0f s", unit_name(sources), time.time() - t0)
    return True


def _resize_in_place(p: Path, max_side: int, quality: int, reencode: int | None = None,
                     reencode_min_bytes: int = 150_000) -> tuple[int, int] | None:
    """Downscale an image whose long side exceeds max_side. Returns the new (w, h) or None.
    With `reencode`, JPEGs above reencode_min_bytes that need no resize are re-saved at that
    quality (same pixels size; saves Drive space; only when Omar's Drive is short)."""
    from PIL import Image

    with Image.open(p) as im:
        w, h = im.size
        if max(w, h) <= max_side:
            if reencode and (im.format or "").upper() == "JPEG" and p.stat().st_size > reencode_min_bytes:
                rgb = im.convert("RGB")
                tmp = p.with_name(p.name + ".tmp")
                rgb.save(tmp, format="JPEG", quality=reencode)
                if tmp.stat().st_size < p.stat().st_size:
                    os.replace(tmp, p)
                else:
                    tmp.unlink()
            return None
        s = max_side / max(w, h)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        fmt = (im.format or "JPEG").upper()
        out = im.convert("RGB").resize((nw, nh), Image.LANCZOS) if fmt == "JPEG" else \
            im.resize((nw, nh), Image.LANCZOS)
    tmp = p.with_name(p.name + ".tmp")
    out.save(tmp, format=fmt, **({"quality": quality} if fmt == "JPEG" else {}))
    os.replace(tmp, p)
    return nw, nh


def pack(sources: list[str], pretrain_ref: bool = False) -> None:
    root = stage_root()
    if root is None:
        log.info("AWPS_STAGE_DIR not set: staging off")
        return
    from pipeline.harmonize import select_all

    scfg = stage_cfg()
    max_side, quality = int(scfg.get("max_side", 1280)), int(scfg.get("jpeg_quality", 90))
    stats, refused = {}, {}
    selected = select_all(sources, stats, refused)
    if refused:
        raise SystemExit(f"cannot stage {sources}: {refused}")
    extra_work = []
    if pretrain_ref and "coco2017" in sources:   # needs ALL train2017 images: hash before pruning
        from pipeline.validate import pretrain_reference

        pretrain_reference(pipeline_config()["validate"], int(os.environ.get("AWPS_WORKERS", "2")))
        extra_work.append(path("work_dir") / "coco_train2017_phash.csv")
    tmp = path("data_cache") / "stage_tmp" / unit_name(sources)
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    n_img = n_resized = 0
    with tarfile.open(tmp / "images.tar", "w") as tf:
        for s, items in selected.items():
            resized = {}
            for it in items:
                r = it["rec"]
                p = raw_dir(s) / r["original_path"]
                if not p.exists():
                    continue          # validate reports it as missing_image
                new = _resize_in_place(p, max_side, quality, scfg.get("reencode_quality"))
                if new:
                    resized[r["image_id"]] = new
                tf.add(p, arcname=f"{s}/{r['original_path']}")
                n_img += 1
            n_resized += len(resized)
            if resized:               # keep records consistent with the stored pixels
                rows = read_csv(work_dir(s) / "records.csv")
                for row in rows:
                    if row["image_id"] in resized:
                        row["width"], row["height"] = resized[row["image_id"]]
                write_csv(work_dir(s) / "records.csv", rows, RECORD_COLUMNS)
    if n_img == 0:
        # e.g. a fetch that silently produced nothing: never checkpoint an empty unit as done
        log.error("%s: no selected images - NOT staged", unit_name(sources))
        raise SystemExit(EMPTY_UNIT)
    with tarfile.open(tmp / "work.tar", "w") as tf:
        for s in sources:
            tf.add(work_dir(s), arcname=s)
        for f in extra_work:
            tf.add(f, arcname=f.name)
    dest = root / unit_name(sources)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "DONE").unlink(missing_ok=True)
    free = shutil.disk_usage(root).free
    need = sum(f.stat().st_size for f in tmp.iterdir())
    if need > free:
        raise SystemExit(f"Drive has {free / 1e9:.1f} GB free, {unit_name(sources)} needs "
                         f"{need / 1e9:.1f} GB. Free space on Drive, or lower stage.max_side.")
    for f in ("work.tar", "images.tar"):
        shutil.copyfile(tmp / f, dest / f)
    info = {"fingerprint": fingerprint(sources), "sources": sources, "images": n_img,
            "resized": n_resized, "max_side": max_side, "bytes": need,
            "packed_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    (dest / "DONE").write_text(json.dumps(info, indent=1))
    shutil.rmtree(tmp, ignore_errors=True)
    log.info("staged %s: %d images (%d resized), %.2f GB on Drive", unit_name(sources), n_img,
             n_resized, need / 1e9)


def status() -> None:
    root = stage_root()
    if root is None:
        print("AWPS_STAGE_DIR not set")
        return
    from pipeline.common import load_registry as _lr

    verified = [n for n, e in _lr().items() if e["status"] == "verified"]
    total = 0
    for u in units(verified):
        m = _marker(u)
        info = json.loads(m.read_text()) if m.exists() else {}
        ok = is_staged(u)
        total += info.get("bytes", 0) if ok else 0
        print(f"{unit_name(u):<34} {'STAGED' if ok else ('STALE' if info else 'missing'):<8} "
              f"{info.get('images', '')!s:>7} images {info.get('bytes', 0) / 1e9:6.2f} GB")
    print(f"total staged: {total / 1e9:.2f} GB")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pack", nargs="+")
    g.add_argument("--restore", nargs="+")
    g.add_argument("--restore-all", action="store_true")
    g.add_argument("--status", action="store_true")
    ap.add_argument("--pretrain-ref", action="store_true")
    a = ap.parse_args(argv)
    if a.status:
        return status()
    if a.pack:
        return pack(a.pack, a.pretrain_ref)
    if a.restore:
        raise SystemExit(0 if restore(a.restore) else 3)
    verified = [n for n, e in load_registry().items() if e["status"] == "verified"]
    missing = [unit_name(u) for u in units(verified) if not restore(u)]
    if missing:
        raise SystemExit(f"not staged (run section A first): {missing}")


if __name__ == "__main__":
    main()
