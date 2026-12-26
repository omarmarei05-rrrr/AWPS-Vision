"""Estimate hours + CU of the training plan from the measured E0 timings (summary.json).

    python -m training.estimate_plan --summary $DRIVE_ROOT/runs/E0_timing/summary.json \
        $DRIVE_ROOT/runs/E0_timing_640/summary.json --full-train-images 50646 --cu-per-hour 1.54

E0 is measured at imgsz 416 and 640 (D47). Per epoch = train seconds per image x images +
validation seconds. A measured imgsz is used as is; any other imgsz (512) is interpolated
linearly in pixel count between the two measurements. E0 epoch 1 includes warm-up, so the LAST
epoch is the basis. Steps not yet defined by an experiment file (improve_1/2, final) use the
assumptions printed in the table. Early stopping (patience) can only make a run shorter.
"""

from __future__ import annotations

import argparse
import json

from awps_od.utils.config import PROJECT_ROOT, load_yaml

EXP = PROJECT_ROOT / "training" / "configs" / "experiments"


def plan(full: int) -> list[tuple[str, str, int, int, int]]:
    """(step, run, images, epochs, imgsz); imgsz 416 = placeholder until A2 decides."""
    rows = []
    for f in ("A2_416", "A2_512", "A2_640", "A1_scratch",
              "A1_transfer", "B_baselineA"):
        e = load_yaml(EXP / f"{f}.yaml")
        step = "baseline_A" if f == "B_baselineA" else f.split("_")[0]
        rows.append((step, f, e.get("subset_images") or full, e["train"]["epochs"],
                     e["train"]["imgsz"]))
    rows += [("improve_1", "assumed: full set, 50 ep", full, 50, 416),
             ("improve_2", "assumed: full set, 50 ep", full, 50, 416),
             ("final", "assumed: full set, 150 ep", full, 150, 416)]
    return rows


def measured(summary: dict) -> tuple[float, float]:
    """(train seconds per image, validation seconds) of the last epoch. epoch_seconds has one
    extra entry (Ultralytics' final validation of best.pt also fires on_fit_epoch_end), so the
    epoch is matched by index, not taken as epoch_seconds[-1]."""
    i = len(summary["train_seconds"]) - 1
    tr = summary["train_seconds"][i]
    return tr / summary["train_images"], summary["epoch_seconds"][i] - tr


def per_image(points: dict[int, tuple[float, float]], imgsz: int) -> tuple[float, float]:
    """Measured value, else linear in pixel count through the two nearest measured sizes."""
    if imgsz in points:
        return points[imgsz]
    (a, pa), (b, pb) = sorted(points.items(), key=lambda kv: abs(kv[0] - imgsz))[:2]
    t = (imgsz ** 2 - a ** 2) / (b ** 2 - a ** 2)
    return tuple(x + t * (y - x) for x, y in zip(pa, pb))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--summary", nargs="+", required=True, help="E0 summary.json, one per imgsz")
    ap.add_argument("--full-train-images", type=int, required=True)
    ap.add_argument("--cu-per-hour", type=float, required=True)
    a = ap.parse_args(argv)
    points = {}
    print("| E0 run | imgsz | batch | last epoch train s | ms/img | val s | GPU mem peak / total GB |")
    print("|---|---|---|---|---|---|---|")
    for p in a.summary:
        s = json.loads(open(p, encoding="utf-8").read())
        points[s["imgsz"]] = measured(s)
        s_img, val_s = points[s["imgsz"]]
        print(f"| {s['run_id']} | {s['imgsz']} | {s['batch']} | {s['train_seconds'][-1]:.0f} | "
              f"{1000 * s_img:.2f} | {val_s:.0f} | {s.get('gpu_mem_peak_gb')} / "
              f"{s.get('gpu_mem_total_gb')} |")
    if len(points) < 2:
        raise SystemExit("need E0 summaries at two image sizes (416 and 640) - D47")
    print(f"\n| step | run | images | epochs | imgsz | basis | min/epoch | hours | "
          f"CU @ {a.cu_per_hour} |")
    print("|---|---|---|---|---|---|---|---|---|")
    tot_h = 0.0
    for step, run, n, epochs, imgsz in plan(a.full_train_images):
        s_img, val_s = per_image(points, imgsz)
        per_ep = s_img * n + val_s
        h = per_ep * epochs / 3600
        tot_h += h
        basis = "measured" if imgsz in points else "interpolated"
        print(f"| {step} | {run} | {n} | {epochs} | {imgsz} | {basis} | {per_ep / 60:.1f} | "
              f"{h:.2f} | {h * a.cu_per_hour:.2f} |")
    print(f"| **total** | | | | | | | **{tot_h:.2f}** | **{tot_h * a.cu_per_hour:.2f}** |")


if __name__ == "__main__":
    main()
