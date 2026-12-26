"""Map every converted source onto the AWPS taxonomy and build datasets/manifests/all.csv.

    python -m pipeline.harmonize [--sources coco2017 openimages_v7 ...]

Per source (work_dir/<source>/ from convert_<source>.py):
  * refuses sources whose registry status is not 'verified'
  * maps source labels with config/class_mapping/<source>.yaml; unmapped labels are dropped and
    counted (no manual relabeling, ever)
  * merges duplicate same-class boxes (IoU >= harmonize.same_class_merge_iou)
  * resolves which AWPS classes the image is exhaustively labeled for (drives pseudo-labeling
    and class-masked evaluation)
  * overlay sources (LVIS) add boxes/exhaustive classes to the COCO image they annotate
  * person-only downsampling and class-aware subsampling (config/pipeline.yaml -> select)
Writes work_dir/harmonized/labels/*.txt, datasets/manifests/all.csv, reports/harmonize_report.md.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from awps_od.utils.classes import name_to_id, names
from awps_od.utils.config import load_yaml, path
from pipeline.common import (
    MANIFEST_COLUMNS, Box, harmonized_dir, iter_sources_with_records, join_list, load_registry,
    pipeline_config, read_records, read_yolo, require_verified, setup_logging, split_list,
    work_dir, write_csv, write_yolo,
)

log = setup_logging("harmonize")


# --------------------------------------------------------------------------- mapping
class Mapping:
    def __init__(self, source: str):
        f = path("class_mapping_dir") / f"{source}.yaml"
        if not f.exists():
            raise FileNotFoundError(f"missing class mapping {f}")
        cfg = load_yaml(f)
        self.source = source
        self.casefold = cfg.get("match", "exact") == "casefold"
        valid = set(names())
        self.map: dict[str, str] = {}
        for k, v in (cfg.get("map") or {}).items():
            if v in (None, "drop"):
                continue
            if v not in valid:
                raise ValueError(f"{f.name}: {k!r} maps to unknown AWPS class {v!r}")
            self.map[self._key(str(k))] = v
        self.policy = cfg.get("exhaustive_policy", "none")
        self.fixed = set(cfg.get("exhaustive_classes") or [])
        self.never = set(cfg.get("never_exhaustive") or [])
        for c in self.fixed | self.never:
            if c not in valid:
                raise ValueError(f"{f.name}: unknown class {c!r} in exhaustive lists")
        # AWPS class -> all source labels that feed it (for per_image policy)
        self.sources_of: dict[str, set[str]] = defaultdict(set)
        for k, v in self.map.items():
            self.sources_of[v].add(k)

    def _key(self, label: str) -> str:
        return " ".join(label.casefold().split()) if self.casefold else label

    def target(self, label: str) -> str | None:
        return self.map.get(self._key(label))

    def exhaustive(self, present: set[str], exhaustive_src: list[str],
                   non_exhaustive_src: list[str]) -> set[str]:
        blocked = {self.target(l) for l in non_exhaustive_src} - {None}
        if self.policy == "fixed":
            out = set(self.fixed)
        elif self.policy == "present":
            out = set(present)
        elif self.policy == "per_image":
            ex = {self._key(l) for l in exhaustive_src}
            out = {c for c, srcs in self.sources_of.items() if srcs <= ex}
        else:
            out = set()
        return out - self.never - blocked


def iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a.cx - a.w / 2, a.cy - a.h / 2, a.cx + a.w / 2, a.cy + a.h / 2
    bx1, by1, bx2, by2 = b.cx - b.w / 2, b.cy - b.h / 2, b.cx + b.w / 2, b.cy + b.h / 2
    iw, ih = max(0.0, min(ax2, bx2) - max(ax1, bx1)), max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


def merge_duplicates(boxes: list[Box], thr: float) -> tuple[list[Box], int]:
    kept: list[Box] = []
    dropped = 0
    for b in boxes:
        if any(k.cls == b.cls and iou(k, b) >= thr for k in kept):
            dropped += 1
        else:
            kept.append(b)
    return kept, dropped


# --------------------------------------------------------------------------- selection
def class_aware_select(items: list[dict], max_images: int | None, quota: int | None,
                       seed: int) -> list[dict]:
    """Rarest-class-first quota fill, then random fill up to max_images. Deterministic."""
    if not max_images or len(items) <= max_images:
        return items
    rng = random.Random(seed)
    order = items[:]
    rng.shuffle(order)
    by_class: dict[int, list[int]] = defaultdict(list)
    for i, it in enumerate(order):
        for c in set(b.cls for b in it["boxes"]):
            by_class[c].append(i)
    chosen: set[int] = set()
    quota = quota or max_images
    for c in sorted(by_class, key=lambda c: len(by_class[c])):
        have = sum(1 for i in chosen if c in {b.cls for b in order[i]["boxes"]})
        for i in by_class[c]:
            if len(chosen) >= max_images or have >= quota:
                break
            if i not in chosen:
                chosen.add(i)
                have += 1
    for i in range(len(order)):
        if len(chosen) >= max_images:
            break
        chosen.add(i)
    return [order[i] for i in sorted(chosen)]


def select_cfg(source: str, registry_entry: dict) -> dict:
    srcs = pipeline_config().get("sources", {})
    fam = registry_entry.get("family", source)
    return srcs.get(source, srcs.get(fam, {})) or {}


# --------------------------------------------------------------------------- main
def harmonize_source(source: str, cfg: dict, n2i: dict[str, int], i2n: list[str],
                     stats: dict) -> list[dict]:
    reg = require_verified(source)
    m = Mapping(source)
    src_names, records = read_records(source)
    thr = cfg["harmonize"]["same_class_merge_iou"]
    unmapped = Counter()
    mapped = Counter()
    merged = 0
    items = []
    for r in records:
        boxes_src = read_yolo(work_dir(source) / "labels" / f"{r['image_id']}.txt")
        out: list[Box] = []
        for b in boxes_src:
            label = src_names[b.cls]
            tgt = m.target(label)
            if tgt is None:
                unmapped[label] += 1
                continue
            mapped[f"{label} -> {tgt}"] += 1
            out.append(Box(n2i[tgt], b.cx, b.cy, b.w, b.h))
        out, d = merge_duplicates(out, thr)
        merged += d
        extra = json.loads(r["extra"] or "{}")
        present = {i2n[b.cls] for b in out}
        exhaustive = m.exhaustive(present, split_list(r["exhaustive_source_labels"]),
                                  extra.get("non_exhaustive_source_labels", []))
        items.append({"rec": r, "boxes": out, "exhaustive": exhaustive, "extra": extra,
                      "source": source, "license": r["license"] or reg.get("license", "")})
    stats[source] = {"records": len(records), "mapped": mapped, "unmapped": unmapped,
                     "merged_duplicates": merged, "policy": m.policy}
    return items


def apply_overlay(base: dict[str, dict], overlay_items: list[dict], stats: dict, name: str,
                  thr: float) -> None:
    hit = miss = added = 0
    for it in overlay_items:
        tgt = it["extra"].get("target_image_id")
        if tgt not in base:
            miss += 1
            continue
        hit += 1
        b = base[tgt]
        before = len(b["boxes"])
        b["boxes"], _ = merge_duplicates(b["boxes"] + it["boxes"], thr)
        added += len(b["boxes"]) - before
        b["exhaustive"] |= it["exhaustive"]
        b.setdefault("overlays", []).append(name)
    stats[name].update({"overlay_hits": hit, "overlay_misses": miss, "overlay_boxes_added": added})


def select_all(sources: list[str], stats: dict, refused: dict) -> dict[str, list[dict]]:
    """Harmonize + select. Returns {source: selected items}. A source's selection depends only on
    that source and its overlay sources, so stage.py can run it per source."""
    cfg = pipeline_config()
    n2i, i2n = name_to_id(), names()
    registry = load_registry()
    thr = cfg["harmonize"]["same_class_merge_iou"]

    per_source: dict[str, list[dict]] = {}
    for s in sources:
        try:
            per_source[s] = harmonize_source(s, cfg, n2i, i2n, stats)
        except Exception as e:  # noqa: BLE001 - report and continue with other sources
            refused[s] = str(e)
            log.error("%s refused: %s", s, e)

    # overlays (LVIS -> COCO)
    for s in list(per_source):
        base_name = select_cfg(s, registry.get(s, {})).get("overlay_on")
        if base_name:
            items = per_source.pop(s)
            if base_name in per_source:
                base = {it["rec"]["image_id"]: it for it in per_source[base_name]}
                apply_overlay(base, items, stats, s, thr)
            else:
                refused[s] = f"overlay target {base_name} not harmonized"

    person = n2i["person"]
    selected: dict[str, list[dict]] = {}
    for s, items in per_source.items():
        sc = select_cfg(s, registry.get(s, {}))
        # Images bound for val/test/T2 (COCO val2017, T2 source) are never subsampled.
        is_free = lambda it: it["rec"]["split_hint"] in ("", "coco_train2017")  # noqa: E731
        free = [it for it in items if is_free(it)]
        fixed = [it for it in items if not is_free(it)]
        keep_frac = sc.get("person_only_keep_fraction")
        dropped_person_only = 0
        if keep_frac is not None:
            rng = random.Random(cfg["seed"])
            kept = []
            for it in free:
                if {b.cls for b in it["boxes"]} == {person} and rng.random() >= keep_frac:
                    dropped_person_only += 1
                else:
                    kept.append(it)
            free = kept
        sel = sc.get("select", {})
        chosen = class_aware_select(free, sel.get("max_images"), sel.get("per_class_image_quota"),
                                    cfg["seed"])
        # cap background-only (empty) images among train candidates
        max_empty = cfg["harmonize"].get("max_empty_fraction")
        dropped_empty = 0
        if max_empty is not None:
            empty = [it for it in chosen if not it["boxes"]]
            allowed = int(max_empty * (len(chosen) - len(empty)) / (1 - max_empty))
            if len(empty) > allowed:
                rng = random.Random(cfg["seed"] + 7)
                drop = {id(it) for it in rng.sample(empty, len(empty) - allowed)}
                dropped_empty = len(drop)
                chosen = [it for it in chosen if id(it) not in drop]
        stats[s]["empty_dropped"] = dropped_empty
        stats[s].update({"person_only_dropped": dropped_person_only,
                         "selected": len(chosen) + len(fixed),
                         "not_selected": len(free) - len(chosen) - dropped_empty})
        selected[s] = chosen + fixed
    return selected


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sources", nargs="*", help="default: every source with converted records")
    args = ap.parse_args(argv)
    registry = load_registry()
    sources = args.sources or list(iter_sources_with_records())
    stats: dict[str, dict] = {}
    refused: dict[str, str] = {}
    selected = select_all(sources, stats, refused)
    rows = []
    out_labels = harmonized_dir() / "labels"
    out_labels.mkdir(parents=True, exist_ok=True)
    for s, items in selected.items():
        t2_group = registry.get(s, {}).get("t2_group")  # street / crossing / indoor / egypt (T2)
        for it in items:
            r = it["rec"]
            tags = split_list(r["tags"]) + ([f"t2:{t2_group}"] if t2_group else [])
            write_yolo(out_labels / f"{r['image_id']}.txt", it["boxes"])
            rows.append({
                "image_id": r["image_id"], "source": s,
                "original_path": f"{s}/{r['original_path']}", "sha256": "", "phash": "",
                "width": r["width"], "height": r["height"], "split": "",
                "group_id": r["group_id"], "license": it["license"],
                "exhaustive_classes": join_list(it["exhaustive"]), "n_boxes": len(it["boxes"]),
                "has_pseudo_labels": 0, "tags": join_list(tags), "split_hint": r["split_hint"],
                "status": "ok",
            })
    write_csv(path("manifests_dir") / "all.csv", rows, MANIFEST_COLUMNS)
    write_report(stats, refused, len(rows))
    log.info("harmonized %d images from %d sources (%d refused)", len(rows), len(selected),
             len(refused))


def write_report(stats: dict, refused: dict, n_rows: int) -> None:
    out = path("reports_dir") / "harmonize_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    L = ["# Harmonization report", "", f"Images in manifest: **{n_rows}**", ""]
    if refused:
        L += ["## Refused sources", ""] + [f"- `{s}`: {why}" for s, why in refused.items()] + [""]
    for s, st in stats.items():
        L += [f"## {s}", "", f"- exhaustive policy: `{st['policy']}`",
              f"- converted records: {st['records']}"]
        for k in ("selected", "not_selected", "person_only_dropped", "empty_dropped",
                  "merged_duplicates",
                  "overlay_hits", "overlay_misses", "overlay_boxes_added"):
            if k in st:
                L.append(f"- {k.replace('_', ' ')}: {st[k]}")
        L += ["", "| mapped label | boxes |", "|---|---:|"]
        L += [f"| {k} | {v} |" for k, v in st["mapped"].most_common()]
        L += ["", f"Unmapped (dropped) labels: {sum(st['unmapped'].values())} boxes", "",
              "| dropped label | boxes |", "|---|---:|"]
        L += [f"| {k} | {v} |" for k, v in st["unmapped"].most_common(40)]
        L.append("")
    out.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
