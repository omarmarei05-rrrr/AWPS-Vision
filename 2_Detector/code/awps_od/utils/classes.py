"""Access to the AWPS taxonomy in config/classes.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from awps_od.utils.config import load_yaml, path, resolve_path


@dataclass(frozen=True)
class AwpsClass:
    id: int
    name: str
    tier: str
    description: str


@lru_cache(maxsize=None)
def load_classes() -> tuple[AwpsClass, ...]:
    data = load_yaml(path("classes"))
    entries = list(data.get("classes", []))
    if "base" in data:                                 # classes_v2p.yaml: v1 file + added ids (D56)
        entries = list(load_yaml(resolve_path(data["base"]))["classes"]) + list(data.get("added", []))
    out = tuple(
        AwpsClass(int(c["id"]), str(c["name"]), str(c["tier"]), str(c.get("description", "")))
        for c in entries
    )
    ids = [c.id for c in out]
    if ids != list(range(len(ids))):
        raise ValueError(f"class ids must be contiguous 0..N-1, got {ids}")
    if len({c.name for c in out}) != len(out):
        raise ValueError("duplicate class names in classes.yaml")
    return out


def names() -> list[str]:
    return [c.name for c in load_classes()]


def name_to_id() -> dict[str, int]:
    return {c.name: c.id for c in load_classes()}


def id_to_name() -> dict[int, str]:
    return {c.id: c.name for c in load_classes()}


def tier_of() -> dict[str, str]:
    return {c.name: c.tier for c in load_classes()}
