"""Quick checks without models, camera or window:  python test_gui.py"""
import json
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent / "live_app"))
import gui
import photos as P

CFG = json.loads((gui.LIVE_APP / "config.json").read_text(encoding="utf-8"))
BUS = {"name": "bus", "conf": 0.9, "box": [10, 10, 300, 200]}


def reading(text, status="ok", obj="bus"):
    return {"lang": "en", "text": text, "conf": 0.9, "status": status, "object": obj, "polys": [[[20, 20], [90, 20], [90, 50], [20, 50]]]}


def said(status, readings, objects=(BUS,)):
    return [" ".join(w for _, w in ln) for ln in P.spoken_lines({"status": status, "readings": readings, "objects": list(objects)})]


def test_sentences():
    assert said("ok", [reading("Cairo")]) == ["I can see a bus with text Cairo on it"]
    assert said("blurry", []) == ["I can see a bus", "The image is too blurry to read."]
    assert said("no_text", [], []) == ["I cannot see any object or text I know."]


def test_unsure_text_is_never_said():
    assert said("low_confidence", [reading("Cxyro", "low_confidence")]) == ["I can see a bus", "There is text I am not confident about."]


def test_photo_is_read_remembered_and_saved():
    class Ocr:
        def read(self, *a):
            return {"status": "ok", "sharpness": 99, "ms": 5, "readings": [reading("Cairo")]}
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        jpg = cv2.imencode(".jpg", np.full((240, 320, 3), 90, np.uint8))[1].tobytes()
        done = threading.Event()
        ph = P.Photos(CFG, d / "saved" / "r.json", lambda: ph_done())

        def ph_done():
            if ph.items and ph.items[0]["status"] == "done":
                done.set()
        ph.add("bus.jpg", jpg)
        ph.start(lambda img: ([BUS], []), Ocr())
        assert done.wait(5)
        folder, n = ph.save(d / "output")
        assert n == 1 and "Cairo" in (folder / "results.csv").read_text(encoding="utf-8-sig")
        assert len(list(folder.glob("*.jpg"))) == 1
        again = P.Photos(CFG, d / "saved" / "r.json", lambda: None)
        again.add("bus.jpg", jpg)
        assert again.items[0]["status"] == "done"
        try:
            ph.add("notes.txt", b"hello")
            raise AssertionError("a text file was accepted")
        except ValueError:
            pass


def test_only_our_window_gets_in():
    s = ThreadingHTTPServer(("127.0.0.1", 0), gui.Handler)
    gui.Handler.prog, gui.Handler.key, gui.Handler.port = gui.Program(), "secret", s.server_port
    threading.Thread(target=s.serve_forever, daemon=True).start()

    def code(path, cookie=""):
        try:
            return urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{s.server_port}{path}", headers={"Cookie": cookie})).status
        except urllib.error.HTTPError as e:
            return e.code
    good = "awps_vision=secret"
    assert code("/index.html") == 403 and code("/index.html", "awps_vision=wrong") == 403
    assert code("/index.html", good) == 200 and code("/../gui.py", good) == 404 and code("/api/results", good) == 200
    s.shutdown()


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("PASS", k)
