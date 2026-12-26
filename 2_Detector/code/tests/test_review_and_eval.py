"""Review packs / aggregation, evaluation CIs and scene slices, stage helpers, review gate."""

from collections import Counter

import numpy as np
import pytest


def _items(n_strata=6, per=20):
    return [{"item_id": f"img{s}_{i}|c{s}", "stratum": f"src x c{s}"} for s in range(n_strata)
            for i in range(per)]


def test_assign_gives_every_reviewer_every_stratum_and_10pct_overlap():
    from pipeline.review_pack import assign

    items = _items()
    out = assign(items, ["r1", "r2", "r3"], 0.10, seed=0)
    assert round(0.10 * len(items)) == sum(c["overlap"] for c in out["r1"] + out["r2"] + out["r3"]) // 2
    sizes = [len(v) for v in out.values()]
    assert max(sizes) - min(sizes) <= 6                          # balanced workload
    for v in out.values():
        assert {c["stratum"] for c in v} == {it["stratum"] for it in items}
    for it in items:                                               # overlap goes to a 2nd person
        if it.get("second"):
            assert it["second"] != it["primary"]


def test_wilson_and_kappa():
    from evaluation.review_aggregate import kappa, wilson

    lo, hi = wilson(4, 40)
    assert lo < 0.10 < hi and 0 <= lo and hi < 0.3
    assert kappa([(True, True), (False, False)] * 5) == 1.0
    assert abs(kappa([(True, False), (False, True)] * 5) - (-1.0)) < 1e-9


def test_aggregate_actions_follow_thresholds():
    from evaluation.review_aggregate import action

    rcfg = {"accept_max_error": 0.10, "reject_min_error": 0.25}
    assert action(0.05, Counter(), "", rcfg) == "accept"
    assert action(0.30, Counter(bad_box=12), "", rcfg).startswith("REJECT")
    assert "remap" in action(0.2, Counter(wrong_class=8), "", rcfg)
    assert "filter" in action(0.2, Counter(irrelevant=8), "", rcfg)
    assert action(0.2, Counter(bad_box=4, wrong_class=4), "", rcfg) == "accept with documented note"
    assert "correction" in action(0.4, Counter(bad_box=9), "test_T2", rcfg)   # never rejected
    assert action(0.0, Counter(), "", rcfg, n=2).startswith("too few cards")


def _rec(gt, pred, group):
    return {"gt": {0: np.array(gt, float).reshape(-1, 4)}, "pred": {0: np.array(pred, float).reshape(-1, 5)},
            "exhaustive": {0}, "group": group}


def test_bootstrap_point_matches_plain_evaluation_and_ci_brackets_it():
    from evaluation.class_masked_eval import (bootstrap_ci, evaluate, map_from_counts, precompute,
                                              summarize)

    rng = np.random.default_rng(1)
    recs = []
    for k in range(40):
        gt = [[10, 10, 50, 50]]
        good = [[11, 11, 50, 50, rng.uniform(.5, 1)]]
        bad = [[200, 200, 240, 240, rng.uniform(0, .8)]] if k % 3 == 0 else []
        recs.append(_rec(gt, good + bad if k % 5 else bad, f"g{k // 4}"))
    plain = summarize(evaluate(recs, [0]))
    m50, _ = map_from_counts(precompute(recs, [0]), np.ones(len(recs)))
    assert abs(plain["map50"] - m50) < 1e-9
    ci = bootstrap_ci(recs, [0], 200)
    assert ci["groups"] == 10
    assert ci["map50_ci95"][0] <= plain["map50"] <= ci["map50_ci95"][1]


def test_scene_from_ground_truth_classes():
    from awps_od.utils.classes import name_to_id
    from evaluation.class_masked_eval import scene_of
    from pipeline.common import pipeline_config

    n2i, sc = name_to_id(), pipeline_config()["scene"]
    assert scene_of({n2i["bed"], n2i["person"]}, sc, n2i) == "indoor"
    assert scene_of({n2i["car"], n2i["person"]}, sc, n2i) == "outdoor"
    assert scene_of({n2i["tv"], n2i["car"]}, sc, n2i) == "unknown"
    assert scene_of({n2i["person"]}, sc, n2i) == "unknown"


def test_roboflow_original_name():
    from pipeline.fetch_roboflow import original_name

    assert original_name("cairo_frame10560_jpg.rf.0123456789abcdef0123456789abcdef.jpg") == "cairo_frame10560.jpg"
    assert original_name("a_b_c_png.rf.0123456789abcdef0123456789abcdef.jpg") == "a_b_c.png"
    assert original_name("plain.jpg") is None


def test_stage_units_group_overlays_with_their_base():
    from pipeline.stage import units

    u = units(["coco2017", "lvis_v1", "cdset"])
    assert ["coco2017", "lvis_v1"] in u and ["cdset"] in u


def test_stage_resize_keeps_aspect(tmp_path):
    from PIL import Image

    from pipeline.stage import _resize_in_place

    p = tmp_path / "a.jpg"
    Image.new("RGB", (1920, 1080), "red").save(p)
    assert _resize_in_place(p, 1280, 90) == (1280, 720)
    assert Image.open(p).size == (1280, 720)
    assert _resize_in_place(p, 1280, 90) is None                  # idempotent


def test_review_gate_blocks_without_approval(monkeypatch, tmp_path):
    import pipeline.review_gate as g

    monkeypatch.delenv("AWPS_SAMPLE_RUN", raising=False)
    monkeypatch.setattr(g, "APPROVAL", tmp_path / "REVIEW_APPROVAL.md")
    with pytest.raises(g.ReviewNotApproved):
        g.require_review_approval("Training")
    g.APPROVAL.write_text("status: pending\napproved_by: Omar\n")
    with pytest.raises(g.ReviewNotApproved):
        g.require_review_approval("Training")
    g.APPROVAL.write_text("status: approved\napproved_by: Omar\nreview_summary: x\n")
    g.require_review_approval("Training")


def test_training_gate_refuses_runs_not_listed(tmp_path, monkeypatch):
    from pipeline import review_gate as g
    monkeypatch.delenv("AWPS_SAMPLE_RUN", raising=False)
    f = tmp_path / "REVIEW_APPROVAL.md"
    f.write_text("status: approved\napproved_by: Omar\ntraining: approved\n"
                 "training_runs: E0_timing, E0_timing_640\n", encoding="utf-8")
    monkeypatch.setattr(g, "APPROVAL", f)
    g.require_training_approval("E0_timing_640")
    with pytest.raises(g.ReviewNotApproved):
        g.require_training_approval("B_baselineA")


def test_estimate_plan_uses_measured_sizes_and_interpolates_between():
    from training.estimate_plan import per_image
    pts = {416: (0.010, 20.0), 640: (0.020, 40.0)}
    assert per_image(pts, 640) == (0.020, 40.0)
    s_img, val = per_image(pts, 512)
    t = (512 ** 2 - 416 ** 2) / (640 ** 2 - 416 ** 2)
    assert s_img == pytest.approx(0.010 + 0.010 * t) and val == pytest.approx(20 + 20 * t)


def test_per_class_maps_class_index_to_names_and_tolerates_missing_metrics():
    from types import SimpleNamespace

    from training.train_colab import per_class
    box = SimpleNamespace(ap_class_index=np.array([0, 3]), ap50=np.array([0.5, 0.25]),
                          ap=np.array([0.3, 0.1]))
    m = SimpleNamespace(box=box, names={0: "person", 3: "pole"})
    assert per_class(m) == {"person": {"map50": 0.5, "map50_95": 0.3},
                            "pole": {"map50": 0.25, "map50_95": 0.1}}
    assert per_class(None) == {}


# --- Phase 1 v2 (D52): IoU-consistent masking, raw / masked / clean -----------------------------
def _r(gt, pred, exh, source="s"):
    return {"gt": {0: np.array(gt, float).reshape(-1, 4)}, "pred": {0: np.array(pred, float).reshape(-1, 5)},
            "exhaustive": exh, "source": source}


def test_mask_ignores_far_pred_at_every_iou_but_scores_overlapping_ones():
    from evaluation.class_masked_eval import match_image

    gt = np.array([[0, 0, 100, 100]], float)
    pred = np.array([[0, 0, 100, 100, .9],      # TP everywhere
                     [0, 0, 100, 60, .8],       # IoU 0.6 with GT: duplicate -> must count (FP)
                     [300, 300, 400, 400, .7]], float)   # far: ignored at every threshold
    _, tp, keep = match_image(pred, gt, exhaustive=False)
    assert keep.tolist() == [True, True, False]
    assert tp[0].all() and not tp[1].any()


def test_localisation_error_counts_at_high_iou_only():
    from evaluation.class_masked_eval import IOU_THRS, match_image

    gt = np.array([[0, 0, 100, 100]], float)
    pred = np.array([[0, 0, 100, 72, .9]], float)    # IoU 0.72
    _, tp, keep = match_image(pred, gt, exhaustive=False)
    assert keep.all()
    assert tp[0].tolist() == [t <= 0.72 for t in IOU_THRS]


def test_masked_never_below_raw_and_gt_copies_score_100():
    from evaluation.class_masked_eval import evaluate, evaluate_clean

    rng = np.random.default_rng(0)
    recs = []
    for k in range(30):
        gt = [[10, 10, 60, 60]]
        pred = [[10, 10, 60, 60, rng.uniform(.3, 1)], [200, 200, 260, 260, rng.uniform(.3, 1)]]
        recs.append(_r(gt, pred, {0} if k % 2 else set(), "a" if k < 15 else "b"))
    raw, masked = evaluate(recs, [0], "raw")[0], evaluate(recs, [0], "masked")[0]
    assert masked["ap50_95"] >= raw["ap50_95"]
    copies = [_r([[10, 10, 60, 60]], [[10, 10, 60, 60, .9]], {0}, "a") for _ in range(60)]
    cl = evaluate_clean(copies, [0], min_gt=50)[0]
    assert cl["ap50_95"] == pytest.approx(1.0) and cl["n_sources"] == 1
    # random boxes on non-exhaustive images do not change masked or clean AP
    noisy = copies + [_r([], [[0, 0, 5, 5, .99]], set(), "a") for _ in range(20)]
    assert evaluate(noisy, [0], "masked")[0]["ap50_95"] == pytest.approx(1.0)
    assert evaluate_clean(noisy, [0], min_gt=50)[0]["ap50_95"] == pytest.approx(1.0)


def test_clean_excludes_small_and_biased_sources():
    from evaluation.class_masked_eval import evaluate_clean

    recs = [_r([[0, 0, 10, 10]], [[0, 0, 10, 10, .9]], {0}, "big") for _ in range(60)]
    recs += [_r([[0, 0, 10, 10]], [], {0}, "small") for _ in range(10)]
    cl = evaluate_clean(recs, [0], min_gt=50)[0]
    assert cl["n_sources"] == 1 and cl["ap50_95"] == pytest.approx(1.0)
    assert evaluate_clean(recs, [0], min_gt=50, biased={(0, "big")})[0]["n_sources"] == 0


def test_gold_collect_kept_edited_added_deleted(tmp_path, monkeypatch):
    import csv as _csv
    import zipfile

    from tools import gold_collect
    from tools.gold_subset import SCHEMA

    monkeypatch.setenv("REPORTS_DIR", str(tmp_path / "rep"))
    from awps_od.utils import config as cfg
    cfg.paths.cache_clear()
    pack = tmp_path / "pack_A"
    (pack / "labels").mkdir(parents=True)
    (pack / "labels.txt").write_text("person\ncar\ntruck\n")
    # gold_001: person kept, car relabelled truck, one car deleted; gold_002: empty, 1 car added
    (pack / "labels" / "gold_001.txt").write_text(
        "0 0.25 0.25 0.2 0.2\n1 0.75 0.75 0.2 0.2\n1 0.5 0.1 0.1 0.1\n")
    (pack / "labels" / "gold_002.txt").write_text("")
    base = {"pack": "A", "img_w": 100, "img_h": 100}
    with open(pack / "labels_A_prefill.csv", "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=SCHEMA, restval="")
        w.writeheader()
        w.writerow({**base, "gold_id": "gold_001", "image_file": "gold_001.jpg"})
        w.writerow({**base, "gold_id": "gold_002", "image_file": "gold_002.jpg"})
    (pack / "checklist_A.csv").write_text("gold_id,image_file,done,notes\ngold_001,,x,\ngold_002,,x,\n")
    z = tmp_path / "ret.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("gold_001.txt", "0 0.25 0.25 0.2 0.2\n2 0.75 0.75 0.2 0.2\n")
        zf.writestr("gold_002.txt", "1 0.5 0.5 0.3 0.3\n")
    gold_collect.main(["--pack", str(pack), "--zip", str(z), "--annotator", "t"])
    rows = list(_csv.DictReader(open(pack / "labels_A.csv")))
    assert [(r["gold_id"], r["class_name"], r["origin"]) for r in rows] == [
        ("gold_001", "person", "dataset"), ("gold_001", "truck", "edited"), ("gold_002", "car", "added")]
    md = (tmp_path / "rep" / "gold" / "review_A.md").read_text()
    assert "| car | 0 | 0 | 1 | 1 |" in md and "| truck | 0 | 1 | 0 | 0 |" in md
    cfg.paths.cache_clear()
