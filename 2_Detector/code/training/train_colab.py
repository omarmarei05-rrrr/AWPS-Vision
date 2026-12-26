"""Colab training entrypoint (written in Phase 2, NOT run until Omar approves each run).

    python -m training.train_colab --exp training/configs/experiments/E0_timing.yaml \
        --cu-per-hour <value shown in Colab>

Guarantees
  * refuses to run if the installed ultralytics differs from the pinned version
  * W&B / other loggers off; no auto-install of export deps mid-run
  * mirrors last.pt / best.pt / results.csv to Drive at EVERY epoch end (disconnects wipe
    /content) and resumes from the Drive copy if the run id already exists there
  * logs which optimizer Ultralytics actually used (optimizer=auto -> MuSGD above 10k
    iterations, else AdamW) into the run summary
  * appends experiments/compute_log.csv and experiments/experiment_log.csv
  * subsets are built reproducibly from the train manifest (class-aware, seeded)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import time
from datetime import datetime
from pathlib import Path

import yaml

from awps_od.utils.config import PROJECT_ROOT, load_yaml, path, resolve_path

PINNED_ULTRALYTICS = "8.4.165"
COMPUTE_COLS = ["run_id", "gpu", "start", "end", "hours", "cu_per_hour", "cu_used", "cumulative_cu",
                "notes"]
EXP_COLS = ["run_id", "date", "exp_file", "model", "pretrained", "imgsz", "epochs", "batch",
            "optimizer_requested", "optimizer_used", "train_images", "seconds_per_epoch",
            "val_map50_95", "val_map50", "notes"]


def append_csv(p: Path, row: dict, cols: list[str]) -> None:
    new = not p.exists()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def cumulative_cu(p: Path) -> float:
    """Sum of cu_used; unreadable values ('?', '', '~2') count as 0 - a log row must never crash a run."""
    if not p.exists():
        return 0.0
    total = 0.0
    with open(p, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                total += float(r.get("cu_used") or 0)
            except ValueError:
                print(f"[awps] compute_log: unreadable cu_used {r.get('cu_used')!r} "
                      f"in {r.get('run_id')} - counted as 0")
    return total


def build_subset(data_yaml: Path, n: int, seed: int, out: Path) -> Path:
    """Class-aware subset of the train split -> txt list of image paths + a data yaml."""
    from pipeline.common import Box, read_yolo
    from pipeline.harmonize import class_aware_select

    root = data_yaml.parent
    imgs = sorted((root / "images" / "train").iterdir())
    items = [{"img": p, "boxes": read_yolo(root / "labels" / "train" / f"{p.stem}.txt")}
             for p in imgs]
    chosen = class_aware_select(items, n, max(1, n // 20), seed)
    out.mkdir(parents=True, exist_ok=True)
    lst = out / f"train_subset_{n}_s{seed}.txt"
    lst.write_text("\n".join(str(it["img"]) for it in chosen) + "\n", encoding="utf-8")
    d = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    d["train"] = str(lst)
    for k in ("val", "test"):
        d[k] = str(root / d[k])
    y = out / f"data_subset_{n}_s{seed}.yaml"
    y.write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
    return y


def per_class(metrics) -> dict:
    """{class name: {map50, map50_95}} from the final (best.pt) validation; {} if unavailable."""
    try:
        box, names = metrics.box, metrics.names
        return {names[int(c)]: {"map50": round(float(box.ap50[i]), 4),
                                "map50_95": round(float(box.ap[i]), 4)}
                for i, c in enumerate(box.ap_class_index)}
    except Exception as e:                             # never lose a finished run over a report
        print(f"[awps] per-class metrics unavailable: {e!r}")
        return {}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--exp", required=True)
    ap.add_argument("--cu-per-hour", type=float, required=True,
                    help="live CU/h shown in Colab for the connected GPU (re-check every session)")
    ap.add_argument("--notes", default="")
    a = ap.parse_args(argv)
    from pipeline.review_gate import require_review_approval, require_training_approval

    exp = load_yaml(a.exp)
    run_id = exp["run_id"]
    require_review_approval("Training")
    require_training_approval(run_id)

    import ultralytics
    if ultralytics.__version__ != PINNED_ULTRALYTICS:
        raise SystemExit(f"ultralytics {ultralytics.__version__} installed, {PINNED_ULTRALYTICS} "
                         "pinned. pip install -r requirements-colab.txt, then RESTART the runtime.")
    os.environ["WANDB_MODE"] = "disabled"
    from ultralytics import settings
    off = ("wandb", "mlflow", "comet", "clearml", "neptune", "dvc", "tensorboard")
    settings.update({k: False for k in off if k in settings})   # keys differ by version

    drive = Path(os.environ.get("DRIVE_ROOT", "/content/drive/MyDrive/AWPS_OD")) / "runs" / run_id
    drive.mkdir(parents=True, exist_ok=True)
    for m in ("DONE", "FAILED"):
        (drive / m).unlink(missing_ok=True)
    try:
        train(a, exp, run_id, drive)
    except BaseException:
        import traceback
        (drive / "FAILED").write_text(traceback.format_exc())
        raise
    (drive / "DONE").write_text((drive / "summary.json").read_text())


def train(a, exp: dict, run_id: str, drive: Path) -> None:
    import ultralytics
    from ultralytics import YOLO
    data = resolve_path(exp["data"])
    if exp.get("subset_images"):
        # ALWAYS rebuilt (seeded, deterministic): a resumed checkpoint points at this yaml, and a
        # Colab disconnect wipes /content
        data = build_subset(data, exp["subset_images"], exp.get("seed", 0),
                            path("processed_dir") / "subsets")
    project = Path("/content/runs") if Path("/content").exists() else path("experiments_dir")

    resume_ckpt = drive / "weights" / "last.pt"
    if resume_ckpt.exists():
        model = YOLO(str(resume_ckpt))
        train_kw = {"resume": True}
        print(f"[awps] resuming {run_id} from {resume_ckpt}")
    else:
        m = exp["model"]
        model = YOLO(str(resolve_path(m)) if "${" in str(m) else m)   # ${DRIVE_ROOT} in v2_preview (D56)
        train_kw = dict(exp["train"])
        train_kw.update({"data": str(data), "project": str(project), "name": run_id,
                         "exist_ok": True, "seed": exp.get("seed", 0), "plots": True})

    info = {"optimizer_used": None, "epoch_times": [], "train_times": []}

    def on_train_start(trainer):
        info["optimizer_used"] = type(trainer.optimizer).__name__
        info["train_images"] = len(trainer.train_loader.dataset)
        print(f"[awps] optimizer actually used: {info['optimizer_used']}")

    def on_train_epoch_start(trainer):
        info["t_epoch"] = time.time()

    def on_train_epoch_end(trainer):
        info["train_times"].append(time.time() - info.get("t_epoch", time.time()))

    def on_fit_epoch_end(trainer):
        info["epoch_times"].append(time.time() - info.get("t_epoch", time.time()))
        wdir = Path(trainer.save_dir) / "weights"
        (drive / "weights").mkdir(parents=True, exist_ok=True)
        for f in ("last.pt", "best.pt"):
            if (wdir / f).exists():
                shutil.copy2(wdir / f, drive / "weights" / f".{f}.tmp")
                os.replace(drive / "weights" / f".{f}.tmp", drive / "weights" / f)
        rc = Path(trainer.save_dir) / "results.csv"
        if rc.exists():
            shutil.copy2(rc, drive / "results.csv")
        # live progress on Drive (readable while the run goes on, e.g. for session 2)
        (drive / "progress.json").write_text(json.dumps({
            "run_id": run_id, "epoch": trainer.epoch + 1, "epochs": trainer.epochs,
            "last_epoch_s": round(info["epoch_times"][-1], 1),
            "updated": datetime.now().isoformat(timespec="seconds")}))

    model.add_callback("on_train_start", on_train_start)
    model.add_callback("on_train_epoch_start", on_train_epoch_start)
    model.add_callback("on_train_epoch_end", on_train_epoch_end)
    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

    import torch
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    start = datetime.now()
    metrics = model.train(**train_kw)
    end = datetime.now()
    # training is finished and its weights are on Drive: from here on, bookkeeping errors are
    # recorded in the summary instead of failing the run (v2_preview 2026-10-11 lost its DONE this way)
    try:
        bookkeeping(a, exp, run_id, drive, info, metrics, start, end, gpu, train_kw)
    except Exception as e:
        import traceback
        traceback.print_exc()
        (drive / "summary.json").write_text(json.dumps({
            "run_id": run_id, "gpu": gpu, "hours": (end - start).total_seconds() / 3600,
            "epoch_seconds": info["epoch_times"], "train_images": info.get("train_images"),
            "bookkeeping_error": repr(e)}, indent=2))


def bookkeeping(a, exp, run_id, drive, info, metrics, start, end, gpu, train_kw) -> None:
    import torch
    import ultralytics
    hours = (end - start).total_seconds() / 3600
    cu = hours * a.cu_per_hour
    clog = path("experiments_dir") / "compute_log.csv"
    crow = {"run_id": run_id, "gpu": gpu, "start": start.isoformat(timespec="seconds"),
            "end": end.isoformat(timespec="seconds"), "hours": f"{hours:.3f}",
            "cu_per_hour": a.cu_per_hour, "cu_used": f"{cu:.2f}",
            "cumulative_cu": f"{cumulative_cu(clog) + cu:.2f}",
            "notes": a.notes + (" (resumed: hours = this session only)" if "resume" in train_kw else "")}
    append_csv(clog, crow, COMPUTE_COLS)
    append_csv(drive / "compute_rows.csv", crow, COMPUTE_COLS)       # survives the runtime
    et = info["epoch_times"]
    rd = getattr(metrics, "results_dict", {}) or {}
    append_csv(path("experiments_dir") / "experiment_log.csv", {
        "run_id": run_id, "date": start.date().isoformat(), "exp_file": a.exp,
        "model": exp["model"], "pretrained": str(exp["model"]).endswith(".pt"),
        "imgsz": exp["train"].get("imgsz"), "epochs": exp["train"].get("epochs"),
        "batch": exp["train"].get("batch"), "optimizer_requested": exp["train"].get("optimizer", "auto"),
        "optimizer_used": info["optimizer_used"], "train_images": info.get("train_images"),
        "seconds_per_epoch": f"{sum(et) / len(et):.1f}" if et else "",
        "val_map50_95": rd.get("metrics/mAP50-95(B)", ""), "val_map50": rd.get("metrics/mAP50(B)", ""),
        "notes": a.notes}, EXP_COLS)
    shutil.copy2(path("experiments_dir") / "experiment_log.csv", drive / "experiment_log_session.csv")
    summary = {"run_id": run_id, "gpu": gpu, "hours": hours, "cu_used": cu,
               "optimizer_used": info["optimizer_used"], "epoch_seconds": et,
               "train_seconds": info["train_times"], "train_images": info.get("train_images"),
               "imgsz": exp["train"].get("imgsz"), "batch": exp["train"].get("batch"),
               "gpu_mem_peak_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2)
               if torch.cuda.is_available() else None,
               "gpu_mem_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
               if torch.cuda.is_available() else None,
               "torch": torch.__version__, "ultralytics": ultralytics.__version__,
               "val_map50": rd.get("metrics/mAP50(B)"), "val_map50_95": rd.get("metrics/mAP50-95(B)"),
               "val_per_class": per_class(metrics)}
    (drive / "summary.json").write_text(json.dumps(summary, indent=2))
    out = path("experiments_dir") / run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("[awps] done", json.dumps(summary))


if __name__ == "__main__":
    main()
