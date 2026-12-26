"""Shared helpers for the dataset pipeline (fetch -> convert -> harmonize -> validate -> split).

Layout (all under paths from config/paths.yaml):

    raw_dir/<source>/...                       fetch_<source>.py output (re-creatable)
    work_dir/<source>/records.csv              convert_<source>.py: one row per image
    work_dir/<source>/labels/<image_id>.txt    YOLO lines with SOURCE class ids
    work_dir/<source>/classes.txt              source class names, line index = source id
    work_dir/harmonized/labels/<image_id>.txt  harmonize.py: YOLO lines with AWPS class ids
    manifests_dir/all.csv                      master manifest (see MANIFEST_COLUMNS)
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

from awps_od.utils.config import PROJECT_ROOT, load_yaml, path, rel

log = logging.getLogger("awps.pipeline")

MANIFEST_COLUMNS = [
    "image_id", "source", "original_path", "sha256", "phash", "width", "height", "split",
    "group_id", "license", "exhaustive_classes", "n_boxes", "has_pseudo_labels", "tags",
    "split_hint", "status",
]
RECORD_COLUMNS = [
    "image_id", "original_path", "width", "height", "group_id", "split_hint", "license",
    "exhaustive_source_labels", "tags", "extra",
]
SPLITS = ("train", "val", "test", "test_T2")


def setup_logging(name: str) -> logging.Logger:
    logs = path("logs_dir")
    logs.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = logging.getLogger()
    if not root.handlers:
        root.setLevel(logging.INFO)
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        root.addHandler(sh)
    # one log file per entrypoint: the __main__ module's name wins over imported modules
    main_mod = getattr(sys.modules.get("__main__"), "__spec__", None)
    file_name = main_mod.name.rsplit(".", 1)[-1] if main_mod else name
    if not any(isinstance(h, logging.FileHandler) for h in root.handlers):
        fh = logging.FileHandler(logs / f"{file_name}.log", encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)
    return logging.getLogger(f"awps.{name}")


def pipeline_config() -> dict:
    return load_yaml(path("pipeline_config"))


# --------------------------------------------------------------------------- registry
class SourceNotVerified(RuntimeError):
    pass


def load_registry() -> dict[str, dict]:
    data = load_yaml(path("registry"))
    return {s["name"]: s for s in data["sources"]}


def require_verified(source: str) -> dict:
    """Return the registry entry, or refuse if the source is not status: verified."""
    reg = load_registry()
    if source not in reg:
        raise SourceNotVerified(f"{source!r} is not in datasets/registry.yaml")
    entry = reg[source]
    if entry.get("status") != "verified":
        raise SourceNotVerified(
            f"Refusing to process {source!r}: registry status is {entry.get('status')!r}, "
            "not 'verified'. Verify the license on the source's own page first."
        )
    return entry


# --------------------------------------------------------------------------- directories
def raw_dir(source: str) -> Path:
    return path("raw_dir") / source


def work_dir(source: str) -> Path:
    return path("work_dir") / source


def harmonized_dir() -> Path:
    return path("work_dir") / "harmonized"


# --------------------------------------------------------------------------- ids / hashing
_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def make_image_id(source: str, stem: str, max_len: int = 96) -> str:
    """Long-path-safe, filesystem-safe, globally unique image id: <source>__<stem>."""
    stem = _SAFE.sub("-", stem).strip("-.") or "img"
    iid = f"{source}__{stem}"
    if len(iid) > max_len:
        digest = hashlib.sha1(iid.encode()).hexdigest()[:10]
        iid = f"{iid[: max_len - 11]}_{digest}"
    return iid


def sha256_file(p: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------- downloads
def _session():
    import requests

    try:  # verify against the OS trust store (handles TLS-inspecting middleboxes safely)
        import truststore

        truststore.inject_into_ssl()
    except ImportError:
        pass
    s = requests.Session()
    s.headers["User-Agent"] = "awps-od-pipeline/0.1"
    return s


_SESSION = None


def download(url: str, dest: Path, expected_size: int | None = None, retries: int = 5,
             timeout: int = 60, headers: dict | None = None) -> Path:
    """Resumable HTTP download (Range requests). Skips when dest already has expected size."""
    global _SESSION
    _SESSION = _SESSION or _session()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (expected_size is None or dest.stat().st_size == expected_size):
        return dest
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        req_headers = dict(headers or {})
        if have:
            req_headers["Range"] = f"bytes={have}-"
        try:
            with _SESSION.get(url, headers=req_headers, stream=True, timeout=timeout) as r:
                if r.status_code == 416:  # already complete
                    break
                r.raise_for_status()
                mode = "ab" if have and r.status_code == 206 else "wb"
                with open(part, mode) as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            break
        except Exception as e:  # noqa: BLE001 - network errors of all kinds are retried
            log.warning("download %s failed (attempt %d/%d): %s", url, attempt, retries, e)
            if attempt == retries:
                raise
            time.sleep(min(60, 2**attempt))
    if expected_size is not None and part.stat().st_size != expected_size:
        raise IOError(f"{url}: got {part.stat().st_size} bytes, expected {expected_size}")
    os.replace(part, dest)
    return dest


def finish_archive(archive: Path) -> None:
    """After a successful extract (+ checksum), delete the archive when AWPS_DELETE_ARCHIVES=1
    (set by the Colab notebook: COCO/RDD/Objects365 archives would otherwise add ~38 GB).
    Callers check their '.extracted' marker BEFORE downloading, so nothing is re-downloaded."""
    if os.environ.get("AWPS_DELETE_ARCHIVES") == "1" and archive.exists():
        size = archive.stat().st_size
        archive.unlink()
        log.info("deleted archive %s (%.1f GB) after extraction", archive.name, size / 1e9)


def record_checksum(source: str, file: Path, url: str) -> str:
    """Append (or reuse) the sha256 of a raw download in datasets/manifests/raw_checksums.csv."""
    out = path("manifests_dir") / "raw_checksums.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = read_csv(out) if out.exists() else []
    name = file.name
    for r in rows:
        if r["source"] == source and r["file"] == name and int(r["bytes"]) == file.stat().st_size:
            return r["sha256"]
    digest = sha256_file(file)
    rows = [r for r in rows if not (r["source"] == source and r["file"] == name)]
    rows.append({"source": source, "file": name, "url": url, "bytes": file.stat().st_size,
                 "sha256": digest, "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    write_csv(out, rows, ["source", "file", "url", "bytes", "sha256", "recorded_at"])
    return digest


# --------------------------------------------------------------------------- csv helpers
def read_csv(p: Path) -> list[dict]:
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(p: Path, rows: Iterable[dict], columns: list[str]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp, p)


def split_list(s: str) -> list[str]:
    return [x for x in (s or "").split("|") if x]


def join_list(xs: Iterable[str]) -> str:
    return "|".join(sorted(set(xs)))


# --------------------------------------------------------------------------- YOLO labels
@dataclass
class Box:
    cls: int
    cx: float
    cy: float
    w: float
    h: float
    pseudo: bool = False
    conf: float | None = None

    def line(self) -> str:
        return f"{self.cls} {self.cx:.6f} {self.cy:.6f} {self.w:.6f} {self.h:.6f}"


def xyxy_to_box(cls: int, x1: float, y1: float, x2: float, y2: float, W: float, H: float,
                clip: bool = True) -> Box | None:
    """Absolute xyxy -> normalized YOLO box. Returns None for degenerate boxes."""
    if clip:
        x1, x2 = max(0.0, min(x1, W)), max(0.0, min(x2, W))
        y1, y2 = max(0.0, min(y1, H)), max(0.0, min(y2, H))
    if x2 <= x1 or y2 <= y1:
        return None
    return Box(cls, (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H)


def write_yolo(p: Path, boxes: Iterable[Box]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(b.line() + "\n" for b in boxes), encoding="utf-8")


def parse_yolo_line(line: str) -> Box:
    """Strict parser; raises ValueError on malformed lines (validate.py relies on this)."""
    parts = line.split()
    if len(parts) != 5:
        raise ValueError(f"expected 5 fields, got {len(parts)}")
    c = float(parts[0])
    if not c.is_integer():
        raise ValueError(f"non-integer class id {parts[0]}")
    return Box(int(c), *(float(x) for x in parts[1:]))


def read_yolo(p: Path) -> list[Box]:
    text = p.read_text(encoding="utf-8") if p.exists() else ""
    return [parse_yolo_line(l) for l in text.splitlines() if l.strip()]


# --------------------------------------------------------------------------- converted records
@dataclass
class Record:
    """One converted image, before harmonization. Boxes use SOURCE class ids."""

    image_id: str
    original_path: str            # relative to raw_dir (POSIX)
    width: int
    height: int
    boxes: list[Box] = field(default_factory=list)
    group_id: str = ""
    split_hint: str = ""          # e.g. coco_train2017, coco_val2017, T2, or "" (free)
    license: str = ""
    exhaustive_source_labels: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    extra: dict = field(default_factory=dict)


class RecordWriter:
    """Writes work_dir/<source>/{classes.txt, labels/, records.csv}. Use as a context manager."""

    def __init__(self, source: str, class_names: list[str]):
        self.source = source
        self.dir = work_dir(source)
        (self.dir / "labels").mkdir(parents=True, exist_ok=True)
        (self.dir / "classes.txt").write_text("\n".join(class_names) + "\n", encoding="utf-8")
        self.rows: list[dict] = []

    def add(self, r: Record) -> None:
        write_yolo(self.dir / "labels" / f"{r.image_id}.txt", r.boxes)
        self.rows.append({
            "image_id": r.image_id, "original_path": r.original_path, "width": r.width,
            "height": r.height, "group_id": r.group_id or r.image_id, "split_hint": r.split_hint,
            "license": r.license, "exhaustive_source_labels": join_list(r.exhaustive_source_labels),
            "tags": join_list(r.tags), "extra": json.dumps(r.extra, separators=(",", ":")),
        })

    def __enter__(self) -> "RecordWriter":
        return self

    def __exit__(self, *exc) -> None:
        if exc[0] is None:
            write_csv(self.dir / "records.csv", self.rows, RECORD_COLUMNS)
            log.info("%s: wrote %d records to %s", self.source, len(self.rows), rel(self.dir))


def read_records(source: str) -> tuple[list[str], list[dict]]:
    d = work_dir(source)
    names = (d / "classes.txt").read_text(encoding="utf-8").splitlines()
    return names, read_csv(d / "records.csv")


def iter_sources_with_records() -> Iterator[str]:
    base = path("work_dir")
    if base.exists():
        for d in sorted(base.iterdir()):
            if (d / "records.csv").exists() and d.name != "harmonized":
                yield d.name


def project_rel(p: Path) -> str:
    return rel(p)


__all__ = [n for n in dir() if not n.startswith("_")] + ["PROJECT_ROOT"]
