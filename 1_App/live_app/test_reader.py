"""Run: python test_reader.py  (awps venv)"""
import json
from pathlib import Path

import reader as R

CFG = json.loads((Path(__file__).parent / "config.json").read_text(encoding="utf-8"))["ocr"]


def box(x, y, w=40, h=20):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def res(*items):
    return {"rec_texts": [i[0] for i in items], "rec_scores": [i[1] for i in items], "rec_polys": [i[2] for i in items]}


BOTTLE = {"name": "bottle", "conf": .8, "box": [100, 100, 200, 400]}
TABLE = {"name": "table", "conf": .8, "box": [0, 0, 600, 600]}


def test_text_goes_to_smallest_object():
    r = R.read_groups({"en": res(("Dasani", .95, box(120, 200)))}, [TABLE, BOTTLE], CFG)
    assert [x["object"] for x in r] == ["bottle"]
    assert " ".join(t for _, t in R.sentence(r[0])) == "I can see a bottle with text Dasani on its label"


def test_two_objects_and_free_text_stay_apart():
    cup = {"name": "cup", "conf": .8, "box": [300, 100, 400, 200]}
    r = R.read_groups({"en": res(("Dasani", .95, box(120, 200)), ("Nescafe", .95, box(320, 150)), ("EXIT", .95, box(700, 50)))},
                      [BOTTLE, cup], CFG)
    assert {x["object"]: x["text"] for x in r} == {"bottle": "Dasani", "cup": "Nescafe", None: "EXIT"}


def test_arabic_right_to_left_and_routing():
    r = R.read_groups({"ar": res(("\u0645\u0627\u0621", .9, box(110, 200)), ("\u0645\u064a\u0627\u0647", .9, box(155, 200))),
                       "en": res(("olo", .6, box(110, 200)))}, [BOTTLE], CFG)
    assert (r[0]["lang"], r[0]["text"]) == ("ar", "\u0645\u064a\u0627\u0647 \u0645\u0627\u0621")


def test_unsure_text_is_not_ok():
    r = R.read_groups({"en": res(("Dsni", .6, box(120, 200)))}, [BOTTLE], CFG)
    assert r[0]["status"] == "low_confidence"


def test_lines_top_to_bottom():
    r = R.read_groups({"en": res(("water", .9, box(120, 240)), ("Dasani", .9, box(120, 200)))}, [BOTTLE], CFG)
    assert r[0]["text"] == "Dasani water"


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("PASS", k)
