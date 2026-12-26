"""Run the whole dataset pipeline for every VERIFIED source, in order. Identical on laptop/Colab.

    python -m pipeline.run_all                 # fetch -> convert -> harmonize -> validate -> split -> analyze
    python -m pipeline.run_all --from harmonize
    python -m pipeline.run_all --skip-fetch    # raw data already in DATA_CACHE

With AWPS_STAGE_DIR set (Colab), every finished source unit is checkpointed to Drive
(pipeline/stage.py) and restored instead of re-downloaded after a disconnect: just re-run.

Pseudo-labelling (GPU, needs approval) and build (materialize) are separate commands:
    python -m pipeline.pseudo_label --device 0 --batch 16
    python -m pipeline.build --zip
"""

from __future__ import annotations

import argparse
import subprocess
import sys

from pipeline.common import load_registry, setup_logging
from pipeline.stage import EMPTY_UNIT, restore, stage_root, units

log = setup_logging("run_all")

FETCH_CONVERT = {
    "coco2017": [["pipeline.fetch_coco"], ["pipeline.convert_coco"]],
    "lvis_v1": [["pipeline.fetch_lvis"], ["pipeline.convert_lvis"]],
    "openimages_v7": [["pipeline.fetch_openimages"], ["pipeline.convert_openimages"]],
    "objects365_v2": [["pipeline.fetch_objects365"], ["pipeline.convert_objects365"]],
    "rdd2022": [["pipeline.fetch_rdd2022"], ["pipeline.convert_rdd2022"]],
    "hf_sidewalk_semantic": [["pipeline.fetch_hf_sidewalk"], ["pipeline.convert_hf_sidewalk"]],
}
ORDER = ["fetch", "convert", "harmonize", "validate", "split", "analyze"]


def run(mod_and_args: list[str]) -> None:
    cmd = [sys.executable, "-m", *mod_and_args]
    log.info("$ %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--from", dest="start", choices=ORDER, default="fetch")
    ap.add_argument("--skip-fetch", action="store_true")
    ap.add_argument("--workers", default="4")
    ap.add_argument("--pretrain-ref", action="store_true")
    a = ap.parse_args(argv)
    reg = load_registry()
    verified = [n for n, e in reg.items() if e["status"] == "verified"]
    log.info("verified sources: %s", verified)
    steps = ORDER[ORDER.index(a.start):]
    failed: dict[str, str] = {}
    staging = stage_root() is not None
    for unit in units(verified):
        # Colab: a unit finished in an earlier (disconnected) session is restored from Drive
        if staging and "fetch" in steps and restore(unit):
            continue
        for n in unit:
            fc = FETCH_CONVERT.get(n)
            if fc is None:
                e = reg[n]
                conv = ["pipeline.convert_yolo_folder", "--source", n,
                        *map(str, e.get("convert_args", []))]
                if e["role"] == "T2_domain_shift":
                    conv += ["--split-hint", "T2"]
                fetch = {"roboflow": ["pipeline.fetch_roboflow", "--sources", n]}.get(
                    e.get("family"), [f"pipeline.fetch_{n}"])
                fc = [fetch, conv]
            try:
                if "fetch" in steps and not a.skip_fetch and fc[0]:
                    run(fc[0])
                if "convert" in steps:
                    run(fc[1])
            except subprocess.CalledProcessError as e:
                # one broken source (e.g. a missing token) must not kill a multi-hour build
                failed[n] = f"{' '.join(e.cmd[2:])} exited {e.returncode}"
                log.error("SOURCE FAILED, continuing without it: %s (%s)", n, failed[n])
        if staging and "convert" in steps and not any(n in failed for n in unit):
            # checkpoint to Drive; a failure here (e.g. Drive full) stops the run on purpose,
            # except an empty unit (nothing converted), which is reported as a failed source
            try:
                run(["pipeline.stage", "--pack", *unit] + (["--pretrain-ref"] if a.pretrain_ref else []))
            except subprocess.CalledProcessError as e:
                if e.returncode != EMPTY_UNIT:
                    raise
                for n in unit:
                    failed[n] = "converted to 0 images (fetch incomplete?) - not staged"
                log.error("SOURCE FAILED, continuing without it: %s (0 images)", unit)
    ok = [n for n in verified if n not in failed]
    if "harmonize" in steps:
        run(["pipeline.harmonize", "--sources", *ok])
    if "validate" in steps:
        run(["pipeline.validate", "--workers", a.workers] + (["--pretrain-ref"] if a.pretrain_ref else []))
    if "split" in steps:
        run(["pipeline.split"])
    if "analyze" in steps:
        run(["pipeline.analyze"])
    if failed:
        log.error("FAILED SOURCES (not in this build): %s", failed)
        print("\n*** FAILED SOURCES - not in this build:")
        for n, why in failed.items():
            print(f"***   {n}: {why}")
    else:
        log.info("all %d verified sources built", len(ok))


if __name__ == "__main__":
    main()
