"""Expand a trained detector's class head from N to N+k classes, keeping the trained rows (D56).

Builds the same architecture with the new nc, loads every tensor whose shape matches, and for the
final class convs (cv3.*.2 and one2one_cv3.*.2) copies rows 0..N-1 from the checkpoint; new rows keep
the fresh initialisation (Detect.bias_init prior). Writes an Ultralytics checkpoint usable as
`model:` for training. CPU, seconds.

    python -m training.expand_head --weights best.pt --out init_36cls.pt
    python -m training.expand_head --weights v2p_best.pt --data-yaml <overlay>/data_v2.yaml --out init_47cls.pt
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
import yaml


def v2p_names() -> list[str]:
    from awps_od.utils.classes import names
    root = Path(__file__).resolve().parents[1]
    y = yaml.safe_load((root / "config" / "classes_v2p.yaml").read_text(encoding="utf-8"))
    return names() + [c["name"] for c in sorted(y["added"], key=lambda c: c["id"])]


def expand(weights: str, names: list[str], out: str) -> dict:
    from ultralytics.nn.tasks import DetectionModel

    ck = torch.load(weights, map_location="cpu", weights_only=False)
    old = (ck.get("ema") or ck["model"]).float()
    n_old, n_new = old.model[-1].nc, len(names)
    cfg = copy.deepcopy(old.yaml)
    cfg["nc"] = n_new
    new = DetectionModel(cfg, nc=n_new, verbose=False)
    osd, nsd = old.state_dict(), new.state_dict()
    copied = partial = 0
    for k, v in nsd.items():
        if k not in osd:
            continue
        o = osd[k]
        if o.shape == v.shape:
            nsd[k] = o.clone()
            copied += 1
        elif o.shape[0] == n_old and v.shape[0] == n_new and o.shape[1:] == v.shape[1:]:
            t = v.clone()
            t[:n_old] = o
            nsd[k] = t
            partial += 1
    new.load_state_dict(nsd)
    new.names = dict(enumerate(names))
    new.args = getattr(old, "args", {})
    ck2 = {"model": new.half(), "ema": None, "optimizer": None, "epoch": -1, "best_fitness": None,
           "train_args": ck.get("train_args", {}), "date": ck.get("date"), "version": ck.get("version"),
           "note": f"expand_head: {weights} nc {n_old} -> {n_new}"}
    torch.save(ck2, out)
    return {"copied": copied, "partial_rows": partial, "nc_old": n_old, "nc_new": n_new}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-yaml", help="take the class names from this data yaml (default: v2p 36 names)")
    a = ap.parse_args(argv)
    if a.data_yaml:
        y = yaml.safe_load(Path(a.data_yaml).read_text(encoding="utf-8"))["names"]
        names = [y[i] for i in sorted(y)] if isinstance(y, dict) else list(y)
    else:
        names = v2p_names()
    print(expand(a.weights, names, a.out))


if __name__ == "__main__":
    main()
