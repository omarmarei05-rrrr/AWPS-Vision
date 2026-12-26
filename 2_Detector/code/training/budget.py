"""Recompute the Colab CU budget from the LIVE usage rates Colab shows.

    python -m training.budget --gpu-cu-per-hour 1.71 --cpu-cu-per-hour 0.07

Reads training/configs/budget.yaml (hours per step) and experiments/compute_log.csv (CU already
spent). If the plan does not fit, lists which steps to cut, in the configured cut order
(improvement runs first; baseline A and the final run are never cut).
"""

from __future__ import annotations

import argparse
import csv

from awps_od.utils.config import PROJECT_ROOT, load_yaml, path


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gpu-cu-per-hour", type=float, required=True, help="live L4 rate from Colab")
    ap.add_argument("--cpu-cu-per-hour", type=float, required=True, help="live CPU rate from Colab")
    a = ap.parse_args(argv)
    b = load_yaml(PROJECT_ROOT / "training" / "configs" / "budget.yaml")
    log = path("experiments_dir") / "compute_log.csv"
    spent = 0.0
    if log.exists():
        with open(log, newline="", encoding="utf-8") as f:
            spent = sum(float(r["cu_used"] or 0) for r in csv.DictReader(f))
    rate = {"gpu": a.gpu_cu_per_hour, "cpu": a.cpu_cu_per_hour}
    rows, total = [], 0.0
    for s in b["steps"]:
        cu = s["hours"] * rate[s["runtime"]]
        total += cu
        rows.append((s["id"], s["runtime"], s["hours"], cu, "measured" if s["measured"] else "estimate", s["what"]))
    available = b.get("warn_cu", b["total_cu"] - b["reserve_cu"]) - spent
    print(f"Rates: L4 {a.gpu_cu_per_hour} CU/h, CPU {a.cpu_cu_per_hour} CU/h | already spent: {spent:.2f} CU")
    print(f"{'step':<14}{'rt':<5}{'hours':>6}{'CU':>8}  basis     what")
    for i, rt, h, cu, basis, what in rows:
        print(f"{i:<14}{rt:<5}{h:>6.2f}{cu:>8.2f}  {basis:<9} {what}")
    print(f"{'planned':<25}{total:>8.2f}  (+ reserve {b['reserve_cu']} CU = {total + b['reserve_cu']:.2f} of {b['total_cu']})")
    print(f"available for the plan (warn line {b.get('warn_cu')} of {b['total_cu']} CU, minus spent): {available:.2f} CU")
    if spent + total > b.get("warn_cu", 1e9):
        print(f"WARNING: spent + planned = {spent + total:.2f} CU > warn line {b['warn_cu']} CU")
    if total > available:
        over, cut = total - available, []
        by_id = {r[0]: r for r in rows}
        for sid in b["cut_order"]:
            if over <= 0:
                break
            cut.append(sid)
            over -= by_id[sid][3]
        print(f"OVER BUDGET -> cut in this order: {cut}" + ("" if over <= 0 else " (still over!)"))
    else:
        print(f"fits: {available - total:.2f} CU spare")


if __name__ == "__main__":
    main()
