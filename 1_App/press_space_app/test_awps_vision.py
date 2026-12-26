"""Quick checks without camera, models or internet:  python -m pytest -q test_awps_vision.py"""
import numpy as np

import awps_vision as V
import ocr_reader as ocr


def box(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def res(*lines):
    return {"rec_texts": [t for t, _, _ in lines], "rec_scores": [s for _, s, _ in lines],
            "rec_polys": [p for _, _, p in lines]}


EMPTY = res()
BOTTLE = {"name": "bottle", "conf": 0.9, "box": [100, 100, 300, 600]}
TABLE = {"name": "table", "conf": 0.8, "box": [0, 50, 1000, 900]}


def test_text_goes_to_the_smallest_object():
    r = {"en": res(("Dasani", 0.98, box(120, 300, 280, 340))), "ar": EMPTY}
    out = V.read_groups(r, [TABLE, BOTTLE])
    assert [(x["object"], x["text"]) for x in out] == [("bottle", "Dasani")]
    said = V.sentences([TABLE, BOTTLE], out, "ok")
    assert " ".join(w for _, w in said[0]) == "I can see a bottle with text Dasani on its label"
    assert said[1] == [("en", "I can see a table")]


def test_text_outside_objects_is_said_alone():
    out = V.read_groups({"en": res(("EXIT", 0.99, box(1100, 10, 1200, 50))), "ar": EMPTY}, [BOTTLE])
    assert V.sentences([], out, "ok") == [[("en", "I can see text:"), ("en", "EXIT")]]


def test_arabic_is_read_right_to_left_with_the_arabic_voice():
    ar = res(("مصر", 0.9, box(10, 10, 100, 50)), ("بنك", 0.9, box(120, 10, 200, 50)))
    en = res(("juo", 0.95, box(10, 10, 100, 50)))
    c = ocr.choose({"ar": ar, "en": EMPTY})
    assert (c["lang"], c["text"]) == ("ar", "بنك مصر")
    assert ocr.choose({"ar": EMPTY, "en": en})["lang"] == "en"


def test_unsure_text_is_never_spoken():
    out = V.read_groups({"en": res(("G4rb1e", 0.6, box(120, 300, 280, 340))), "ar": EMPTY}, [BOTTLE])
    said = V.sentences([BOTTLE], out, out[0]["status"])
    assert "G4rb1e" not in str(said) and "not sure" in str(said)


def test_blurry_frame_is_refused_before_the_ocr_runs():
    class Never:
        def read(self, _):
            raise AssertionError("OCR must not run on a blurry frame")
    r = V.analyse(np.full((2160, 3840, 3), 90, np.uint8), None, Never(), [BOTTLE])
    assert r["status"] == "blurry" and "too blurry" in str(r["said"])
