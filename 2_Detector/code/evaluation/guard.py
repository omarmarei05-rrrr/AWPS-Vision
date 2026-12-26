"""Test-set lock. Every evaluation entry point calls `require_split_access(split, final)`.

    val            -> always allowed
    test, test_T2  -> refused unless final=True (the one approved final evaluation), and the
                      manifest must still match the hash recorded in datasets/LOCK_test.json
"""

from __future__ import annotations

import hashlib
import json

from awps_od.utils.config import PROJECT_ROOT, path

LOCKED = ("test", "test_T2")


class TestSetLocked(PermissionError):
    pass


def locked_manifest(entry: dict):
    """The locked split csv: in the active manifests_dir (Colab: processed_dir/manifests, where
    build.py copies it) or, failing that, at the path recorded when the lock was made."""
    p = path("manifests_dir") / entry["manifest"].replace("\\", "/").rsplit("/", 1)[-1]
    return p if p.exists() else PROJECT_ROOT / entry["manifest"]


def require_split_access(split: str, final: bool = False) -> None:
    if split not in LOCKED:
        return
    if not final:
        raise TestSetLocked(
            f"split {split!r} is locked. Use val for development; test/test_T2 are only for the "
            "final, approved evaluation (pass --final).")
    lock = json.loads(path("lock_file").read_text(encoding="utf-8"))
    entry = lock["splits"][split]
    digest = hashlib.sha256(locked_manifest(entry).read_bytes()).hexdigest()
    if digest != entry["manifest_sha256"]:
        raise TestSetLocked(f"{entry['manifest']} changed since it was locked - refusing.")
