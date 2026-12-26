from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_taxonomy_is_34_contiguous_without_dropped_classes():
    from awps_od.utils.classes import load_classes

    cls = load_classes()
    assert len(cls) == 34
    assert [c.id for c in cls] == list(range(34))
    assert not {"escalator", "street_cart"} & {c.name for c in cls}      # D31, D32
    assert {c.tier for c in cls} == {"S", "A", "B", "C"}


def test_every_mapping_targets_valid_classes():
    from awps_od.utils.classes import names

    v2p = yaml.safe_load((ROOT / "config" / "classes_v2p.yaml").read_text(encoding="utf-8"))
    valid = set(names()) | {c["name"] for c in v2p["added"]}   # v2-preview trigger classes (D56)
    for f in (ROOT / "config" / "class_mapping").glob("*.yaml"):
        m = yaml.safe_load(f.read_text(encoding="utf-8"))
        for src, dst in (m.get("map") or {}).items():
            assert dst in valid, f"{f.name}: {src} -> {dst}"
        for c in (m.get("exhaustive_classes") or []) + (m.get("never_exhaustive") or []):
            assert c in valid, f"{f.name}: {c}"


def test_pipeline_config_names_only_valid_classes():
    from awps_od.utils.classes import names

    valid = set(names())
    cfg = yaml.safe_load((ROOT / "config" / "pipeline.yaml").read_text(encoding="utf-8"))
    used = set(cfg["pseudo_label"]["yoloe_prompts"]) | set(cfg["pseudo_label"]["per_class_conf"])
    for k, v in cfg["viability"]["merge_candidates"].items():
        used |= {k, v["into"]}
    assert used <= valid, used - valid


def test_paths_resolve_without_hardcoded_absolute_paths():
    text = (ROOT / "config" / "paths.yaml").read_text(encoding="utf-8")
    assert "C:\\" not in text and "/content" not in text
    from awps_od.utils.config import paths

    p = paths()
    assert p["classes"].is_file()
    assert p["registry"].is_file()


def test_registry_entries_complete():
    reg = yaml.safe_load((ROOT / "datasets" / "registry.yaml").read_text(encoding="utf-8"))
    required = {"name", "url", "license", "license_url", "license_checked_on", "attribution",
                "restrictions", "version", "n_images", "n_annotations", "classes_used",
                "image_resolution", "environment", "exhaustive_classes", "role", "status", "notes"}
    for s in reg["sources"]:
        assert required <= set(s), f"{s.get('name')} missing {required - set(s)}"
        assert s["status"] in {"verified", "unverified", "rejected"}
        assert s["role"] in {"train", "T2_domain_shift", "eval_only"}   # eval_only: D56 banknote-test


def test_unverified_source_is_refused():
    from pipeline.common import SourceNotVerified, require_verified

    with pytest.raises(SourceNotVerified):
        require_verified("vidvip")             # unverified until access is granted
    with pytest.raises(SourceNotVerified):
        require_verified("ieee_dataport_vi_obstacles")   # rejected
    with pytest.raises(SourceNotVerified):
        require_verified("not_in_registry")
    assert require_verified("coco2017")["status"] == "verified"
