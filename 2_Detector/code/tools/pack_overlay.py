"""Pack the detector v2 overlay for Drive upload (D65): one zip in store mode (no compression), written
straight into ~2 GB parts (`<name>.zip.000`, `.001`, ...; a plain byte split, so `cat` joins them), plus
SHA256 for every part and for the joined zip in `SHA256SUMS.txt`.

Before packing it checks that every train / val / val_banknote_real image has a label file in the overlay
(images not in the overlay come from the v1 restore, cell C1). After packing it re-opens the parts as one
virtual file and checks the entry count and a CRC test of every entry.

    python -m tools.pack_overlay --src C:/AWPS_cache/phase2b/v2_overlay --out C:/AWPS_cache/phase2b/upload
"""
from __future__ import annotations

import argparse
import hashlib
import io
import os
import zipfile
from pathlib import Path

PART = 2 * 1024 ** 3


class SplitWriter(io.RawIOBase):
    """Unseekable sink that cuts the byte stream into fixed-size part files and hashes everything."""

    def __init__(self, stem: Path, part_size: int = PART):
        self.stem, self.size, self.idx, self.pos = stem, part_size, -1, 0
        self.whole, self.f, self.parts = hashlib.sha256(), None, []
        self._next()

    def _next(self):
        if self.f:
            self.f.close()
            self.parts[-1][2] = self.parts[-1][2].hexdigest()
        self.idx += 1
        p = self.stem.with_name(f"{self.stem.name}.{self.idx:03d}")
        self.f, self.left = open(p, "wb"), self.size
        self.parts.append([p, 0, hashlib.sha256()])

    def writable(self):
        return True

    def write(self, b):
        b = memoryview(b)
        n = len(b)
        while b:
            if not self.left:
                self._next()
            k = min(self.left, len(b))
            self.f.write(b[:k])
            self.parts[-1][1] += k
            self.parts[-1][2].update(b[:k])
            self.whole.update(b[:k])
            self.left -= k
            self.pos += k
            b = b[k:]
        return n

    def tell(self):
        return self.pos

    def close(self):
        if self.f:
            self.f.close()
            self.parts[-1][2] = self.parts[-1][2].hexdigest()
            self.f = None
        super().close()


class ConcatReader(io.RawIOBase):
    """Seekable read-only view of the parts as one file (verification without joining)."""

    def __init__(self, paths):
        self.fs = [open(p, "rb") for p in paths]
        self.sizes = [os.path.getsize(p) for p in paths]
        self.total, self.pos = sum(self.sizes), 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.total + off}[whence]
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, buf):
        n, out, pos = len(buf), 0, self.pos
        base = 0
        for f, s in zip(self.fs, self.sizes):
            if out < n and base <= pos < base + s:
                f.seek(pos - base)
                k = f.readinto(memoryview(buf)[out:out + min(n - out, base + s - pos)])
                out += k
                pos += k
            base += s
        self.pos = pos
        return out


def check_labels(src: Path) -> None:
    for s in ["train", "val", "val_banknote_real"]:
        L = (src / f"list_{s}.txt").read_text().split()
        nolab = [x for x in L if not (src / ("labels" + x[len("./images"):].rsplit(".", 1)[0] + ".txt")).exists()]
        in_ov = sum((src / x[2:]).exists() for x in L)
        print(f"{s}: {len(L)} images, {in_ov} in overlay, {len(L) - in_ov} from v1 restore, missing labels {len(nolab)}")
        assert not nolab, nolab[:5]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", default="C:/AWPS_cache/phase2b/v2_overlay")
    ap.add_argument("--out", default="C:/AWPS_cache/phase2b/upload")
    ap.add_argument("--name", default="awps_v2_overlay")
    a = ap.parse_args(argv)
    src, out = Path(a.src), Path(a.out)
    check_labels(src)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in src.rglob("*") if p.is_file())
    w = SplitWriter(out / f"{a.name}.zip")
    with zipfile.ZipFile(w, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for i, p in enumerate(files):
            zf.write(p, p.relative_to(src).as_posix())
            if i % 20000 == 0:
                print(f"packed {i}/{len(files)}", flush=True)
    w.close()
    whole = w.whole.hexdigest()
    lines = [f"{h}  {p.name}" for p, _, h in w.parts] + [f"{whole}  {a.name}.zip"]
    (out / "SHA256SUMS.txt").write_bytes(("\n".join(lines) + "\n").encode())
    zr = zipfile.ZipFile(ConcatReader([p for p, _, _ in w.parts]))
    names = zr.namelist()
    assert len(names) == len(files), (len(names), len(files))
    bad = zr.testzip()
    assert bad is None, f"CRC error in {bad}"
    print(f"OK: {len(files)} files, {w.pos} bytes, {len(w.parts)} parts, testzip clean")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
