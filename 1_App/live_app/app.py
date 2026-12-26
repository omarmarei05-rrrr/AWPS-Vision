"""AWPS: YOLO26n object detection + OCR. Says what it sees and the text on it:
"I can see a bottle with text Dasani on its label".

  python app.py                    live camera (Q quits)
  python app.py --cam 1            the other camera
  python app.py --image a.jpg ...  photos
Run it with .venv (made by setup.bat); the OCR runs in its own process, so a slow read never stops detection."""
import argparse
import base64
import collections
import difflib
import json
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

import reader as R

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))


def find(*paths):
    """First of these files that exists. Relative paths start at this folder, ~ is the user's folder."""
    tried = [HERE / Path(p).expanduser() for p in paths]
    for p in tried:
        if p.exists():
            return str(p)
    sys.exit("Not found: " + " or ".join(map(str, tried)))


NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class Detector:
    def __init__(self):
        self.model = YOLO(find(CFG["detector_weights"]))
        thr = json.loads(Path(find(CFG["detector_thresholds"])).read_text(encoding="utf-8"))["classes"]
        self.conf = {k: max((v["recommended"] or {}).get("conf", 0.25), CFG["object_conf_min"]) for k, v in thr.items()}
        self.conf["text"] = CFG["text_box_conf"]

    def __call__(self, img):
        """-> (objects, text boxes)"""
        b = self.model.predict(img, imgsz=640, conf=min(self.conf.values()), iou=0.7, verbose=False)[0].boxes
        objs, texts = [], []
        for xy, c, s in zip(b.xyxy.tolist(), b.cls.tolist(), b.conf.tolist()):
            n = self.model.names[int(c)]
            if s >= self.conf[n]:
                (texts if n == "text" else objs).append({"name": n, "conf": round(s, 2), "box": xy})
        return objs, texts


class Ocr:
    """The OCR process. read() blocks; it restarts the process after a crash or timeout."""

    def __init__(self):
        self.p, self.n, self.quit = None, 0, False

    def _line(self, timeout):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None

    def start(self):
        self.close()
        log = open(HERE / "ocr_worker.log", "a", encoding="utf-8")
        self.p = subprocess.Popen([find(*CFG["ocr_python"]), str(HERE / "ocr_worker.py")], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=log, creationflags=NO_WINDOW)
        self.q = queue.Queue()

        def pump(p=self.p, q=self.q):
            for ln in p.stdout:
                q.put(json.loads(ln))
            q.put(None)
        threading.Thread(target=pump, daemon=True).start()
        if not self._line(90):
            self.close()
            raise RuntimeError("OCR process did not start, see ocr_worker.log")

    def read(self, img, objects, max_side, sharp_min=None, prefer=0, retry=True):
        c = CFG["ocr"]
        sh = R.sharpness(img)
        base = {"sharpness": round(sh), "readings": [], "ms": 0}
        if sh < (c["sharpness_min"] if sharp_min is None else sharp_min):
            return {**base, "status": "blurry"}
        try:
            if self.p is None or self.p.poll() is not None:
                self.start()
            self.n += 1
            png = cv2.imencode(".png", img)[1].tobytes()
            self.p.stdin.write(json.dumps({"id": self.n, "size": len(png), "max_side": max_side, "prefer": prefer}).encode() + b"\n" + png)
            self.p.stdin.flush()
            a = self._line(c["timeout_s"])
        except (OSError, RuntimeError) as e:
            a = {"error": str(e)}
        if a is None or a["error"]:
            code = self.p.poll() if self.p else None
            self.close()                       # the next read starts a fresh process
            if retry and not self.quit:
                print(f"[OCR] restarting (exit code {code})", flush=True)
                return self.read(img, objects, max_side, sharp_min, prefer, retry=False)
            return {**base, "status": "error", "error": a["error"] if a else f"OCR stopped (exit code {code})"}
        rd = R.read_groups(a["results"], objects, c)
        st = "no_text" if not rd else "ok" if any(r["status"] == "ok" for r in rd) else "low_confidence"
        return {**base, "status": st, "readings": rd, "ms": a["ms"]}

    def close(self):
        if self.p and self.p.poll() is None:
            self.p.kill()
        self.p = None


class Voice:
    """One queue, offline Windows voices. Readings go before plain object names."""

    def __init__(self, mute=False):
        self.mute, self.last, self.q, self.k = mute, {}, queue.PriorityQueue(), 0
        self.p = None if mute else subprocess.Popen(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(HERE / "voice.ps1")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, creationflags=NO_WINDOW)
        if self.p:
            print("[voice]", self.p.stdout.readline().decode(errors="replace").strip(), flush=True)
            threading.Thread(target=self._run, daemon=True).start()

    def say(self, parts, key, prio=0, every=None):
        now = time.monotonic()
        if now - self.last.get(key, -1e9) < (every or CFG["repeat_after_s"]):
            return
        self.last[key] = now
        print("[SAY]", " ".join(t for _, t in parts), flush=True)
        self.k += 1
        if self.p:
            self.q.put((prio, self.k, now, parts))

    def _run(self):
        while True:
            prio, _, t, parts = self.q.get()
            if not (prio and time.monotonic() - t > 4):      # an old object name is no longer true
                msg = [[lang, base64.b64encode(s.encode()).decode()] for lang, s in parts]
                self.p.stdin.write(json.dumps(msg).encode() + b"\n")
                self.p.stdin.flush()
                a = self.p.stdout.readline().decode(errors="replace").strip()
                if not a.startswith("ok") and self.p.poll() is None:
                    print("[voice]", a or "voice process ended", flush=True)
            self.q.task_done()

    def close(self, wait=False):
        if self.p:
            if wait:
                self.q.join()
            self.p.kill()


def speak_readings(voice, res):
    """Each accepted reading once; the same text read again with a letter or two different is not repeated."""
    every = CFG["repeat_text_after_s"]
    for r in res["readings"]:
        if r["status"] == "ok" and sum(ch.isalnum() for ch in r["text"]) >= 2:
            key = ("read", r["object"], r["text"].lower())
            for k in list(voice.last):
                if k[:2] == key[:2] and difflib.SequenceMatcher(None, k[2], key[2], autojunk=False).ratio() > 0.8:
                    key = k
            voice.say(R.sentence(r), key, every=every)


def draw(img, objs, texts, res, status):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(img[:, :, ::-1])
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype("arial.ttf", max(16, img.shape[0] // 40))
    for o in objs:
        d.rectangle(o["box"], outline=(0, 200, 0), width=3)
        d.text((o["box"][0] + 4, o["box"][1] + 2), f"{o['name']} {o['conf']:.2f}", font=f, fill=(0, 255, 0),
               stroke_width=2, stroke_fill=(0, 0, 0))
    for t in texts:
        d.rectangle(t["box"], outline=(255, 160, 0), width=2)
    lines = [status]
    for r in (res or {}).get("readings", []):
        lines.append(f"{r['object'] or 'text'}: {r['text']}  ({r['conf']:.2f}{'' if r['status'] == 'ok' else ', not sure'})")
    for i, s in enumerate(lines[:8]):
        d.text((10, 8 + i * int(f.size * 1.3)), s[:110], font=f, fill=(255, 255, 0), stroke_width=2, stroke_fill=(0, 0, 0))
    return np.asarray(im)[:, :, ::-1].copy()


def photos(paths, det, ocr, voice, max_side):
    out = HERE / "output"
    out.mkdir(exist_ok=True)
    files = []
    for p in map(Path, paths):                 # a folder = every photo in it
        files += sorted(f for f in p.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png")) if p.is_dir() else [p]
    if not files:
        print("No .jpg or .png photos found in", *paths)
    for p in files:
        img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            print(p, "is not a readable image")
            continue
        k = CFG["ocr"]["photo_shrink_to"] / max(img.shape[:2])
        if k < 1:                              # phone photos: too slow and wrongly "blurry" at full size
            img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        objs, texts = det(img)
        res = ocr.read(img, objs, max_side)
        print(f"\n{Path(p).name}: objects {[(o['name'], o['conf']) for o in objs]}, text boxes {len(texts)}, "
              f"OCR {res['status']} in {res['ms'] / 1000:.1f} s, sharpness {res['sharpness']} {res.get('error', '')}")
        for r in res["readings"]:
            print("   ", r["object"], "|", r["lang"], r["conf"], r["status"], "|", r["text"])
        speak_readings(voice, res)
        done = {r["object"] for r in res["readings"] if r["status"] == "ok"}
        for n in sorted({o["name"] for o in objs} - done):
            voice.say([("en", f"I can see {R.article(n.replace('_', ' '))}")], ("object", n))
        cv2.imwrite(str(out / f"{Path(p).stem}_read.jpg"), draw(img, objs, texts, res, res["status"]))


def live(a, det, ocr, voice, max_side):
    cap = cv2.VideoCapture(a.cam, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CFG["camera"]["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CFG["camera"]["height"])
    ok, img = cap.read()
    if not ok:
        sys.exit(f"camera {a.cam} did not open")
    print(f"[camera {a.cam}] {img.shape[1]}x{img.shape[0]}", flush=True)
    box = {"job": None, "res": None, "reads": 0, "stop": False, "since": None, "new": True}

    def ocr_loop():
        try:
            ocr.start()                        # load the OCR models now, not at the first read
        except RuntimeError as e:
            print("[OCR]", e, flush=True)
        shown = None
        while not box["stop"]:
            job, box["job"] = box["job"], None
            if job is None:
                time.sleep(0.02)
                continue
            box["since"] = time.monotonic()
            if box["new"]:                     # not again while the same text stays in view
                voice.say([("en", "Reading text, please hold still")], ("cue", "reading"), every=5)
                box["new"] = False
            box["res"] = res = ocr.read(*job, max_side, CFG["ocr"]["live_sharpness_min"], CFG["ocr"]["conf_prefer"])
            box["since"] = None
            if box["stop"]:
                return
            box["reads"] += 1
            if res["status"] != "blurry" or shown != "blurry":
                print(f"[OCR] {res['status']} {res['ms'] / 1000:.1f} s sharpness {res['sharpness']} {res.get('error', '')}", flush=True)
            shown = res["status"]
            speak_readings(voice, res)
            if res["status"] in ("no_text", "low_confidence", "blurry"):
                voice.say([("en", "I can see text but I cannot read it. Move closer.")], ("cue", "unreadable"))
            if res["status"] in ("blurry", "error"):
                time.sleep(0.5)
    threading.Thread(target=ocr_loop, daemon=True).start()
    has_text = collections.deque(maxlen=5)
    seen, t0, n, tick, fps = collections.deque(maxlen=5), time.monotonic(), 0, time.monotonic(), 0.0
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                print("camera stopped")
                break
            objs, texts = det(img)
            has_text.append(bool(texts))
            box["new"] = box["new"] or not any(has_text)
            # newest frame, and only while text is in view: a read takes seconds, so none is spent on empty frames
            box["job"] = (img, objs) if sum(has_text) >= 3 else None
            seen.append({o["name"] for o in objs})
            if CFG["speak_objects"]:
                for name, k in collections.Counter(x for s in seen for x in s).items():
                    if k >= 3:
                        voice.say([("en", f"I can see {R.article(name.replace('_', ' '))}")], ("object", name), prio=1)
            n += 1
            now = time.monotonic()
            fps, tick = 0.9 * fps + 0.1 / max(now - tick, 1e-3), now
            if not a.headless:
                res = box["res"]
                st = f"{fps:.0f} fps | OCR: " + (
                    f"READING, hold still ({now - box['since']:.0f} s)" if box["since"] else
                    f"{res['status']}" if res else "waiting for text")
                k = 1280 / img.shape[1]        # draw on the small view: much cheaper than on the full frame
                small = [[{**o, "box": [v * k for v in o["box"]]} for o in g] for g in (objs, texts)]
                cv2.imshow("AWPS objects + text (Q quits)", draw(cv2.resize(img, None, fx=k, fy=k), *small, res, st))
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                    break
            if a.seconds and now - t0 > a.seconds:
                break
    finally:
        box["stop"] = True
        cap.release()
        cv2.destroyAllWindows()
        print(f"[done] {n} frames, {n / (time.monotonic() - t0):.1f} fps, {box['reads']} OCR reads", flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", nargs="+")
    ap.add_argument("--cam", type=int, default=CFG["camera"]["index"])
    ap.add_argument("--mute", action="store_true")
    ap.add_argument("--headless", action="store_true", help="no window")
    ap.add_argument("--seconds", type=float, default=0, help="stop after N seconds")
    ap.add_argument("--max-side", type=int, help="OCR detection size, 0 = full size as in the notebook")
    a = ap.parse_args()
    det, ocr, voice = Detector(), Ocr(), Voice(a.mute)
    side = a.max_side if a.max_side is not None else CFG["ocr"]["photo_max_side" if a.image else "live_max_side"]
    try:
        photos(a.image, det, ocr, voice, side) if a.image else live(a, det, ocr, voice, side)
    finally:
        ocr.quit = True
        voice.close(wait=bool(a.image))
        ocr.close()


if __name__ == "__main__":
    main()
