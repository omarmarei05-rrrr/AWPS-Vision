import numpy as np
import pytest


def test_make_image_id_is_safe_and_bounded():
    from pipeline.common import make_image_id

    iid = make_image_id("rf_x", "a b/c:d" + "x" * 300)
    assert len(iid) <= 96
    assert all(ch.isalnum() or ch in "_.-" for ch in iid)
    assert make_image_id("s", "abc") == make_image_id("s", "abc")


def test_xyxy_to_box_clips_and_rejects_degenerate():
    from pipeline.common import xyxy_to_box

    b = xyxy_to_box(3, -10, 0, 50, 100, 100, 100)
    assert b.cls == 3 and b.cx == pytest.approx(0.25) and b.w == pytest.approx(0.5)
    assert xyxy_to_box(0, 10, 10, 10, 50, 100, 100) is None


@pytest.mark.parametrize("line", ["0 0.5 0.5 0.1", "a 0.5 0.5 0.1 0.1", "1.5 0.5 0.5 0.1 0.1",
                                  "0 0.5 0.5 0.1 0.1 9"])
def test_parse_yolo_line_rejects_malformed(line):
    from pipeline.common import parse_yolo_line

    with pytest.raises(ValueError):
        parse_yolo_line(line)


def test_mapping_exhaustive_policies():
    from pipeline.harmonize import Mapping

    coco = Mapping("coco2017")
    assert coco.target("stop sign") == "traffic_sign"
    assert coco.target("airplane") is None
    ex = coco.exhaustive({"person"}, [], ["person"])     # crowd dropped -> person not exhaustive
    assert "person" not in ex and "traffic_sign" not in ex and "car" in ex

    oi = Mapping("openimages_v7")
    ex = oi.exhaustive({"door", "person"}, [], [])
    assert ex == {"door"}                                  # person is a multi-label merge

    lvis = Mapping("lvis_v1")
    # pole needs ALL of pole/lamppost/telephone_pole checked in this image
    assert "pole" not in lvis.exhaustive(set(), ["pole", "lamppost"], [])
    assert "pole" in lvis.exhaustive(set(), ["pole", "lamppost", "telephone_pole"], [])

    o365 = Mapping("objects365_v2")
    assert o365.target("Trash bin Can") == "trash_bin" and o365.target("trash bin/can") == "trash_bin"


def test_merge_duplicates_same_class_only():
    from pipeline.common import Box
    from pipeline.harmonize import merge_duplicates

    a = Box(0, 0.5, 0.5, 0.2, 0.2)
    b = Box(0, 0.501, 0.5, 0.2, 0.2)
    c = Box(1, 0.5, 0.5, 0.2, 0.2)
    kept, dropped = merge_duplicates([a, b, c], 0.9)
    assert dropped == 1 and len(kept) == 2


def test_class_aware_select_prefers_rare_classes():
    from pipeline.common import Box
    from pipeline.harmonize import class_aware_select

    items = [{"boxes": [Box(0, .5, .5, .1, .1)]} for _ in range(100)]
    items += [{"boxes": [Box(7, .5, .5, .1, .1)]} for _ in range(5)]
    sel = class_aware_select(items, 20, 10, seed=0)
    assert len(sel) == 20
    assert sum(1 for it in sel if it["boxes"][0].cls == 7) == 5


def test_hamming_pairs_matches_bruteforce():
    from pipeline.validate import hamming_pairs

    rng = np.random.default_rng(0)
    h = rng.integers(0, 2**63, size=300, dtype=np.uint64)
    h[10] = h[5] ^ np.uint64(0b111)           # distance 3
    got = {(i, j) for i, j, d in hamming_pairs(h, None, 3)}
    want = {(i, j) for i in range(300) for j in range(i + 1, 300)
            if bin(int(h[i]) ^ int(h[j])).count("1") <= 3}
    assert got == want and (5, 10) in got


def test_stratify_respects_ratios_and_keeps_groups_whole():
    from collections import Counter

    from pipeline.split import stratify

    groups = [{"id": f"g{i}", "counts": Counter({"person": 3}), "n": 1} for i in range(100)]
    groups += [{"id": f"r{i}", "counts": Counter({"hole": 1}), "n": 1} for i in range(10)]
    out = stratify(groups, {"train": .8, "val": .1, "test": .1}, seed=0)
    assert set(out) == {g["id"] for g in groups}
    rare = Counter(out[f"r{i}"] for i in range(10))
    assert rare["val"] >= 1 and rare["test"] >= 1        # rare class reaches every split
    assert 70 <= Counter(out.values())["train"] <= 95


def test_mask_to_boxes_components_and_min_area():
    from pipeline.convert_hf_sidewalk import mask_to_boxes

    lab = np.zeros((100, 200), np.uint8)
    lab[10:40, 10:30] = 5          # component A (600 px)
    lab[60:90, 150:190] = 5        # component B (1200 px)
    lab[0:2, 0:2] = 5              # speckle, removed by opening / min area
    lab[50:70, 50:60] = 7          # other class
    boxes = sorted(mask_to_boxes(lab, 5, open_kernel=3, min_area=50))
    assert boxes == [(10, 10, 30, 40), (150, 60, 190, 90)]
    assert list(mask_to_boxes(lab, 5, open_kernel=3, min_area=1000)) == [(150, 60, 190, 90)]


def test_split_removes_t2_images_that_duplicate_non_t2(tmp_path, monkeypatch):
    """A T2 image grouped with a train-candidate image must leave T2; the other stays."""
    import csv
    import importlib

    from pipeline.common import MANIFEST_COLUMNS

    man = tmp_path / "man"
    man.mkdir()
    monkeypatch.setenv("MANIFESTS_DIR", str(man))
    monkeypatch.setenv("LOCK_FILE", str(tmp_path / "LOCK.json"))
    monkeypatch.setenv("REPORTS_DIR", str(tmp_path / "rep"))
    monkeypatch.setenv("DATA_CACHE", str(tmp_path / "cache"))
    import awps_od.utils.config as cfg
    cfg.paths.cache_clear()
    rows = [
        {"image_id": "a", "split_hint": "T2", "group_id": "g1", "phash": "0" * 16, "sha256": "1"},
        {"image_id": "b", "split_hint": "", "group_id": "g1", "phash": "0" * 16, "sha256": "2"},
        {"image_id": "c", "split_hint": "T2", "group_id": "g2", "phash": "f" * 16, "sha256": "3"},
    ]
    with open(man / "all.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({**{k: "" for k in MANIFEST_COLUMNS}, **r, "status": "ok"})
    import pipeline.split as split
    importlib.reload(split)
    split.main(["--force"])
    out = {r["image_id"]: r for r in csv.DictReader(open(man / "all.csv"))}
    assert out["a"]["status"] == "excluded_t2_dup" and out["a"]["split"] == ""
    assert out["b"]["split"] in ("train", "val", "test")
    assert out["c"]["split"] == "test_T2"
    cfg.paths.cache_clear()


def test_class_masked_eval_ignores_unmatched_preds_of_non_exhaustive_class():
    from evaluation.class_masked_eval import evaluate

    gt = {0: np.array([[0, 0, 10, 10]])}
    pred = {0: np.array([[0, 0, 10, 10, 0.9], [50, 50, 60, 60, 0.95]])}  # 1 TP + 1 unmatched
    exh = evaluate([{"gt": gt, "pred": pred, "exhaustive": {0}}], [0])[0]
    masked = evaluate([{"gt": gt, "pred": pred, "exhaustive": set()}], [0])[0]
    assert masked["ap50"] == pytest.approx(1.0)       # unmatched pred ignored
    assert exh["ap50"] < 0.6                          # counted as FP ranked above the TP
    empty = evaluate([{"gt": {}, "pred": pred, "exhaustive": set()}], [0])[0]
    assert empty["n_gt"] == 0


def test_yolo_folder_names_and_nested_labels(tmp_path):
    from pipeline.convert_yolo_folder import find_names, label_for

    (tmp_path / "labels.txt").write_text("0 crosswalk\n1 guide_arrows\n")
    assert find_names(tmp_path, "labels.txt") == ["crosswalk", "guide_arrows"]
    img = tmp_path / "ds" / "images" / "train" / "a.jpg"
    lab = tmp_path / "ds" / "labels" / "train" / "a.txt"
    img.parent.mkdir(parents=True)
    lab.parent.mkdir(parents=True)
    img.write_bytes(b"x")
    lab.write_text("0 0.5 0.5 0.1 0.1\n")
    assert label_for(img) == lab


def _merge_cfg():
    from awps_od.utils.classes import name_to_id
    n2i = name_to_id()
    return n2i, {"keep_iou": 0.3, "keep_conf": 0.1, "add_conf": {n2i["truck"]: 0.5},
                 "iou_suppress": 0.6, "cross_class_iou": 0.8, "per_class_conf": {},
                 "fill_conf": {"o365": 0.5, "yoloe": 0.3}}


def test_relabel_keeps_matched_real_drops_unmatched_adds_new():
    from pipeline.common import Box
    from pipeline.pseudo_label import merge_image
    n2i, c = _merge_cfg()
    t = n2i["truck"]
    matched = Box(t, 0.2, 0.2, 0.2, 0.2)
    unmatched = Box(t, 0.8, 0.8, 0.1, 0.1)
    preds = [(Box(t, 0.23, 0.2, 0.2, 0.2, True, 0.12), "o365"),   # IoU ~0.74, conf >= 0.1
             (Box(t, 0.5, 0.5, 0.2, 0.2, True, 0.9), "o365"),     # new truck -> added
             (Box(t, 0.8, 0.8, 0.1, 0.1, True, 0.9), "yoloe")]    # wrong teacher: no keep/add
    kept, dropped, added, _, _ = merge_image([matched, unmatched], preds, {t: "o365"}, c)
    assert kept == [matched] and dropped == [unmatched]
    assert [(b.cx, tk, m) for b, tk, m in added] == [(0.5, "o365", "b1")]


def test_relabel_low_conf_or_low_iou_teacher_box_does_not_keep():
    from pipeline.common import Box
    from pipeline.pseudo_label import merge_image
    n2i, c = _merge_cfg()
    t = n2i["truck"]
    q = Box(t, 0.2, 0.2, 0.2, 0.2)
    for p in (Box(t, 0.2, 0.2, 0.2, 0.2, True, 0.09), Box(t, 0.34, 0.2, 0.2, 0.2, True, 0.9)):
        kept, dropped, added, _, _ = merge_image([q], [(p, "o365")], {t: "o365"}, c)
        assert dropped == [q] and not kept   # conf < 0.1, or IoU 0.18 < 0.3


def test_fill_skips_same_class_overlap_and_cross_class_cover():
    from pipeline.common import Box
    from pipeline.pseudo_label import merge_image
    n2i, c = _merge_cfg()
    car, truck, pole = n2i["car"], n2i["truck"], n2i["pole"]
    real = [Box(car, 0.5, 0.5, 0.4, 0.4)]
    preds = [(Box(truck, 0.5, 0.5, 0.4, 0.38, True, 0.9), "o365"),   # covers the car -> cross
             (Box(pole, 0.1, 0.5, 0.05, 0.6, True, 0.4), "yoloe"),   # new pole -> b2
             (Box(pole, 0.1, 0.5, 0.05, 0.6, True, 0.6), "o365")]    # same pole, 2nd teacher
    kept, dropped, added, sup, cross = merge_image(real, preds, {}, c)
    assert kept == real and not dropped and cross == 1 and sup == 1
    assert [(names_of(b), tk, m) for b, tk, m in added] == [("pole", "o365", "b2")]


def names_of(b):
    from awps_od.utils.classes import names
    return names()[b.cls]


def test_relabel_strata_config_is_valid_and_no_teacher_relabels_its_own_source():
    from pipeline.common import pipeline_config
    from pipeline.pseudo_label import relabel_strata
    pcfg = pipeline_config()["pseudo_label"]
    keys = {s["key"]: s["teacher"] for s in relabel_strata(pcfg)}
    assert keys == {"dog/objects365_v2": "coco", "sofa/objects365_v2": "coco",
                    "truck/coco2017": "o365", "traffic_sign/coco2017": "o365"}   # D46: no pole
    bad = {**pcfg, "relabel": {**pcfg["relabel"], "strata": [
        {"class": "truck", "source": "coco2017", "teacher": "coco"}]}}
    with pytest.raises(ValueError, match="trained on"):
        relabel_strata(bad)


def test_o365_teacher_truck_and_sign_names_all_mapped():
    # every truck / traffic-sign class name of yolo26x-objv1-150.pt (read from the weights)
    from pipeline.harmonize import Mapping
    m = Mapping("objects365_v2")
    for n in ("truck", "pickup truck", "fire truck"):
        assert m.target(n) == "truck"
    for n in ("traffic sign", "stop sign", "crosswalk sign"):
        assert m.target(n) == "traffic_sign"

def test_teacher_predict_feeds_model_batch_sized_lists():
    # D46: ultralytics runs a whole file list as ONE batch, so predict() must slice it
    from pipeline.pseudo_label import Teacher
    calls = []

    class Model:
        def predict(self, files, **kw):
            calls.append((len(files), kw["batch"]))
            return iter(files)

    t = Teacher.__new__(Teacher)
    t.model, t.imgsz, t.device, t.seconds, t.images = Model(), 640, "cpu", 0.0, 0
    files = [f"f{i}" for i in range(37)]
    assert list(t.predict(files, 0.5, 16)) == files
    assert calls == [(16, 16), (16, 16), (5, 5)] and t.images == 37


def test_yoloe_has_no_pole_barrier_stairs_prompts():
    from pipeline.common import pipeline_config
    assert not {"pole", "barrier", "stairs"} & set(pipeline_config()["pseudo_label"]["yoloe_prompts"])


def test_b2_never_fills_crowd_blocked_coco_class():
    # D46: a dropped iscrowd person region makes person non-exhaustive, but COCO labels person
    # exhaustively -> no B2 person; traffic_sign (COCO: stop sign only) is still filled
    from awps_od.utils.classes import name_to_id
    from pipeline.common import pipeline_config
    from pipeline.pseudo_label import needed_classes
    n2i, pcfg = name_to_id(), pipeline_config()["pseudo_label"]
    rows = [{"image_id": s, "source": s, "exhaustive_classes": "car|dog"}
            for s in ("coco2017", "openimages_v7")]
    need = needed_classes(rows, pcfg)
    assert n2i["person"] not in need["coco2017"] and n2i["traffic_sign"] in need["coco2017"]
    assert n2i["person"] in need["openimages_v7"] and n2i["car"] not in need["openimages_v7"]
