"""AWPS-Vision (Image Processing course): our YOLO26n detector + the OCR, on a laptop.

  python awps_vision.py --source 0             webcam: SPACE = read the text, Q = quit
  python awps_vision.py --source photo.jpg     one photo
  python awps_vision.py --source photos        every photo in a folder

It says, for example: "I can see a bottle with text Dasani on its label".

How the two models work together
  1. The 4K frame is shrunk (INTER_AREA) and the detector finds the objects; boxes go back to 4K pixels.
  2. A blurry frame is refused before any reading.
  3. The OCR finds text and reads each line from the full-resolution frame.
  4. Each text goes to the smallest object that contains it; text outside every object is said on its own.
  5. Each object's text is put in reading order, given a language, and checked. Unsure text is never spoken.
"""
import argparse
import json
import os
import queue
import sys
import threading
import time
import wave
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO            # imported before paddle on purpose (both load CUDA files)

import ocr_reader as ocr

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
SCENE_SIDE = 1920           # longest side of the frame given to the detector
OVERLAP_MIN = 0.7           # share of a text box that must lie inside an object
PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".bmp"}
VOICES = {"en": "en_US-lessac-medium", "ar": "ar_JO-kareem-medium"}

# Minimum confidence per class: v3 validation thresholds, never below 0.25 for objects.
CLASS_CONF = {"car": 0.28, "pole": 0.695, "traffic_sign": 0.305, "sofa": 0.31, "bed": 0.36, "trash_bin": 0.295,
              "fire_hydrant": 0.5, "cat": 0.55, "toilet": 0.575, "sink": 0.255, "refrigerator": 0.54,
              "microwave": 0.405, "tv": 0.265, "bottle": 0.275, "cup": 0.275, "cell_phone": 0.285, "laptop": 0.35,
              "bowl": 0.315, "keyboard": 0.435, "clock": 0.325, "lamp": 0.295, "text": 0.23}


# ---------------------------------------------------------------- detector
class Detector:
    def __init__(self, weights):
        self.model = YOLO(str(weights))

    def __call__(self, frame):
        """-> (objects, text boxes), each {name, conf, box}, in full-resolution pixels."""
        k = min(1.0, SCENE_SIDE / max(frame.shape[:2]))
        scene = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else frame
        b = self.model.predict(scene, imgsz=640, conf=0.23, iou=0.7, verbose=False)[0].boxes
        objects, texts = [], []
        for xy, c, s in zip(b.xyxy.tolist(), b.cls.tolist(), b.conf.tolist()):
            name = self.model.names[int(c)]
            if s >= CLASS_CONF.get(name, 0.25):
                item = {"name": name, "conf": round(s, 2), "box": [round(v / k, 1) for v in xy]}
                (texts if name == "text" else objects).append(item)
        return objects, texts


# ---------------------------------------------------------------- integration
def owner(poly, objects):
    """Index of the smallest object that holds at least OVERLAP_MIN of the text box, or None."""
    p = np.array(poly, dtype=float)
    x0, y0, x1, y1 = p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()
    area, best = max((x1 - x0) * (y1 - y0), 1e-6), None
    for i, o in enumerate(objects):
        a, b, c, d = o["box"]
        inter = max(0, min(x1, c) - max(x0, a)) * max(0, min(y1, d) - max(y0, b))
        size = (c - a) * (d - b)
        if inter / area >= OVERLAP_MIN and (best is None or size < best[0]):
            best = (size, i)
    return None if best is None else best[1]


def read_groups(results, objects):
    """OCR results of a frame -> one reading per object that carries text, plus one for text on no object."""
    groups = {}
    for lang, res in results.items():
        for t, s, p in zip(res["rec_texts"], res["rec_scores"], res["rec_polys"]):
            g = groups.setdefault(owner(p, objects), {})
            r = g.setdefault(lang, {"rec_texts": [], "rec_scores": [], "rec_polys": []})
            r["rec_texts"].append(t)
            r["rec_scores"].append(s)
            r["rec_polys"].append(p)
    out = []
    for i, by_lang in groups.items():
        c = ocr.choose(by_lang)
        if c:
            c["object"] = None if i is None else objects[i]["name"]
            c["polys"] = by_lang[c["lang"]]["rec_polys"]
            out.append(c)
    return out


def a_or_an(name):
    name = name.replace("_", " ")
    return ("an " if name[0] in "aeiou" else "a ") + name


def sentences(objects, readings, status):
    """-> [[(voice language, words), ...], ...]"""
    good = [r for r in readings if r["status"] == "ok"]
    said = []
    for r in good:
        if r["object"] is None:
            said.append([("en", "I can see text:"), (r["lang"], r["text"])])
        else:
            said.append([("en", f"I can see {a_or_an(r['object'])} with text"), (r["lang"], r["text"]),
                         ("en", "on its label" if r["object"] == "bottle" else "on it")])
    rest = sorted({o["name"] for o in objects} - {r["object"] for r in good})
    said += [[("en", "I can see " + a_or_an(n))] for n in rest]
    if status == "blurry":
        said.append([("en", "The image is too blurry to read.")])
    elif any(r["status"] == "low_confidence" for r in readings):
        said.append([("en", "There is text I am not sure about.")])
    return said or [[("en", "I cannot see any object or text I know.")]]


def analyse(frame, detector, reader, objects=None):
    t0 = time.perf_counter()
    if objects is None:
        objects, _ = detector(frame)
    t1 = time.perf_counter()
    sharp, readings = ocr.sharpness(frame), []
    if sharp < ocr.SHARPNESS_MIN:
        status = "blurry"
    else:
        readings = read_groups(reader.read(frame), objects)
        status = ("no_text" if not readings else
                  "ok" if any(r["status"] == "ok" for r in readings) else "low_confidence")
    return {"objects": objects, "readings": readings, "status": status, "sharpness": round(sharp),
            "said": sentences(objects, readings, status),
            "detect_s": round(t1 - t0, 2), "read_s": round(time.perf_counter() - t1, 2)}


# ---------------------------------------------------------------- picture
def draw(frame, objects, readings=(), note=""):
    """Green = object, orange = text that was read. Returns a view at most 1280 pixels wide."""
    k = min(1.0, 1280 / frame.shape[1])
    view = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else frame.copy()
    for o in objects:
        a, b, c, d = (int(v * k) for v in o["box"])
        cv2.rectangle(view, (a, b), (c, d), (0, 200, 0), 2)
        cv2.putText(view, f"{o['name']} {o['conf']:.2f}", (a + 4, max(18, b + 20)), 0, 0.6, (0, 200, 0), 2)
    for r in readings:
        for p in r["polys"]:
            cv2.polylines(view, [(np.array(p) * k).astype(np.int32)], True, (0, 160, 255), 2)
    if note:
        cv2.putText(view, note, (10, view.shape[0] - 14), 0, 0.7, (0, 0, 0), 5)
        cv2.putText(view, note, (10, view.shape[0] - 14), 0, 0.7, (255, 255, 255), 2)
    return view


# ---------------------------------------------------------------- voice (offline)
class Voice:
    """Piper, offline: English and Arabic voices from the folder voices/. Without them the text is only printed."""

    def __init__(self, on=True):
        self.voices = {}
        files = {k: HERE / "voices" / f"{v}.onnx" for k, v in VOICES.items()}
        if not on:
            return
        missing = [f.name for f in files.values() if not f.exists()]
        if missing:
            print("VOICE OFF: missing in voices/:", ", ".join(missing))
            return
        try:
            from piper_tts import PiperVoice
        except ImportError:                  # older piper-tts
            from piper import PiperVoice
        self.voices = {k: PiperVoice.load(str(f)) for k, f in files.items()}

    def say(self, said):
        if not self.voices:
            return
        path = OUT / "say.wav"
        for parts in said:
            for lang, words in parts:
                with wave.open(str(path), "wb") as w:
                    self.voices[lang].synthesize_wav(words, w)
                play(path)


def play(path):
    if sys.platform == "win32":
        import winsound
        winsound.PlaySound(str(path), winsound.SND_FILENAME)
    else:
        import subprocess
        subprocess.run(["aplay", "-q", str(path)], check=False)


def report(name, r):
    print(f"\n=== {name}: {r['status']}  (sharpness {r['sharpness']}, detector {r['detect_s']} s, OCR {r['read_s']} s)")
    print("Objects:", ", ".join(f"{o['name']} {o['conf']:.2f}" for o in r["objects"]) or "none")
    for x in r["readings"]:
        print(f"Text on {x['object'] or 'no object'} [{x['lang']}, {x['conf']:.2f}, {x['status']}]: {x['text']}")
    print("SAYS:", *("  " + " ".join(w for _, w in parts) for parts in r["said"]), sep="\n")


# ---------------------------------------------------------------- photos
def load_photo(path):
    """Works with Arabic file names on Windows; phone photos are turned upright."""
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def run_photos(paths, detector, reader, voice):
    rows = []
    for p in paths:
        img = load_photo(p)
        if img is None:
            print(p.name, "could not be opened. Use .jpg or .png (not .heic).")
            continue
        r = analyse(img, detector, reader)
        report(p.name, r)
        cv2.imencode(".jpg", draw(img, r["objects"], r["readings"]))[1].tofile(str(OUT / f"{p.stem}_result.jpg"))
        rows.append({"photo": p.name, **r})
        voice.say(r["said"])
    (OUT / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nSaved in {OUT}")


# ---------------------------------------------------------------- webcam
class Camera:
    """Reads the camera all the time and keeps only the newest frame."""

    def __init__(self, source, size):
        self.live = str(source).isdigit()
        self.cap = cv2.VideoCapture(int(source) if self.live else str(source),
                                    cv2.CAP_DSHOW if self.live and sys.platform == "win32" else cv2.CAP_ANY)
        if self.live:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        self.frame, self.n, self.ok = None, 0, self.cap.isOpened()
        self.pause = 0 if self.live else 1 / (self.cap.get(cv2.CAP_PROP_FPS) or 30)
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.ok:
            ok, f = self.cap.read()
            if not ok:
                self.ok = False
                break
            self.frame, self.n = f, self.n + 1
            time.sleep(self.pause)

    def close(self):
        self.ok = False
        self.thread.join(2)
        self.cap.release()


class ReadWorker:
    """OCR and voice run here, so the picture never freezes while a text is being read."""

    def __init__(self, reader, voice):
        self.reader, self.voice, self.busy, self.last = reader, voice, False, None
        self.jobs = queue.Queue(maxsize=1)
        threading.Thread(target=self._loop, daemon=True).start()

    def start(self, frame, objects):
        self.busy = True
        self.jobs.put((frame, objects))

    def _loop(self):
        while True:
            frame, objects = self.jobs.get()
            try:
                r = analyse(frame, None, self.reader, objects)
                report(time.strftime("%H:%M:%S"), r)
                stem = OUT / time.strftime("cam_%Y%m%d_%H%M%S")
                cv2.imencode(".jpg", draw(frame, r["objects"], r["readings"]))[1].tofile(str(stem) + ".jpg")
                self.last = r
                self.voice.say(r["said"])
            except Exception as e:                   # keep the camera running, but show the error
                print("READING FAILED:", type(e).__name__, e)
            finally:
                self.busy = False


def run_camera(source, detector, reader, voice, size, auto=0.0, window=True, seconds=0.0):
    cam, worker = Camera(source, size), ReadWorker(reader, voice)
    t0 = last_t = time.perf_counter()
    seen, fps, last_auto, text_hits, told = 0, 0.0, 0.0, 0, False
    while cam.ok or cam.n > seen:
        if cam.n == seen:
            time.sleep(0.002)
            continue
        seen, frame = cam.n, cam.frame
        if not told:
            told = True
            print(f"Camera frame: {frame.shape[1]}x{frame.shape[0]}")
        objects, texts = detector(frame)
        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - last_t, 1e-6)
        last_t = now
        text_hits = min(10, text_hits + 1) if texts else max(0, text_hits - 1)
        note = ("Reading..." if worker.busy else
                f"{fps:.0f} fps   " + ("TEXT SEEN: press SPACE to read" if text_hits >= 5 else "SPACE = read   Q = quit"))
        key = -1
        if window:
            cv2.imshow("AWPS-Vision", draw(frame, objects, (), note))
            key = cv2.waitKey(1) & 0xFF
        want = key == 32 or (auto and now - last_auto >= auto)
        if want and not worker.busy:
            last_auto = now
            best, best_sharp, n, t_end = frame, ocr.sharpness(frame), cam.n, now + 0.4
            while time.perf_counter() < t_end and cam.ok:      # keep the sharpest frame of the next 0.4 s
                if cam.n != n:
                    n, f = cam.n, cam.frame
                    s = ocr.sharpness(f)
                    if s > best_sharp:
                        best, best_sharp = f, s
                time.sleep(0.005)
            worker.start(best, detector(best)[0])
        if key in (ord("q"), 27) or (seconds and now - t0 > seconds):
            break
    if not seen:
        print("The camera gave no picture. Try --source 1, or close other programs that use it.")
    while worker.busy:
        time.sleep(0.05)
    cam.close()
    if window:
        cv2.destroyAllWindows()
    return worker.last, fps


def main():
    ap = argparse.ArgumentParser(description="Detector + OCR on a laptop")
    ap.add_argument("--source", default="0", help="webcam number, photo, folder of photos, or video")
    ap.add_argument("--weights", default=str(HERE.parents[1] / "2_Detector" / "model" / "best.pt"))
    ap.add_argument("--ocr-device", choices=["gpu", "cpu"], help="default: gpu when Paddle has it")
    ap.add_argument("--max-side", type=int, default=1920, help="image size for finding text (bigger = smaller text, slower)")
    ap.add_argument("--fast", action="store_true", help="smaller OCR text finder, for laptops without Paddle GPU")
    ap.add_argument("--size", default="3840x2160", help="webcam size")
    ap.add_argument("--auto", type=float, default=0, help="read by itself every N seconds (webcam)")
    ap.add_argument("--no-voice", action="store_true")
    a = ap.parse_args()
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")          # Arabic in the Windows terminal
    src = Path(a.source)
    if not a.source.isdigit() and not src.exists():
        raise SystemExit(f"Not found: {src}")
    if not os.path.exists(a.weights):
        raise SystemExit(f"Detector weights not found: {a.weights}")
    OUT.mkdir(exist_ok=True)
    detector = Detector(a.weights)
    reader = ocr.PaddleReader(a.ocr_device, a.max_side, a.fast)
    voice = Voice(not a.no_voice)
    print(f"Ready. Detector: {len(detector.model.names)} classes. OCR on {reader.device}.")
    if src.is_dir():
        run_photos(sorted(p for p in src.iterdir() if p.suffix.lower() in PHOTO_TYPES), detector, reader, voice)
    elif src.suffix.lower() in PHOTO_TYPES:
        run_photos([src], detector, reader, voice)
    else:
        run_camera(a.source, detector, reader, voice, tuple(int(v) for v in a.size.split("x")), a.auto)


if __name__ == "__main__":
    main()
