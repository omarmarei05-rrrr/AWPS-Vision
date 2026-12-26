"""The Live camera screen. Same rules as the live app: detection on every frame, reading in its own thread and only
while text is in view (or when asked), so the picture never waits for the reader."""
import collections
import sys
import threading
import time

import cv2

import reader as R

VIEW_WIDTH = 1280


class Live:
    def __init__(self, cfg, det, ocr, voice, speak_readings, changed):
        self.cfg, self.det, self.ocr, self.voice, self.changed = cfg, det, ocr, voice, changed
        self.speak_readings = speak_readings
        self.on, self.auto, self.error, self.cam = False, True, None, cfg["camera"]["index"]
        self.since, self.reading, self.size = None, None, None
        self.frame, self.n, self.new = None, 0, threading.Condition()
        self.run, self.threads = 0, []

    def view(self):
        return {"on": self.on, "auto": self.auto, "error": self.error, "cam": self.cam, "since": self.since,
                "reading": self.reading, "size": self.size}

    def start(self, cam):
        self.stop()
        self.run += 1
        self.on, self.error, self.cam, self.reading, self.size = True, None, cam, None, None
        self.frame = None
        self.job, self.want, self.first_look = None, False, True
        self.voice.log.clear()
        self.voice.last.clear()
        self.threads = [threading.Thread(target=f, args=(self.run,), daemon=True) for f in (self._see, self._read)]
        for t in self.threads:
            t.start()
        self.changed()

    def stop(self):
        self.on = False
        self.run += 1
        if self.threads and self.threads[0] is not threading.current_thread():
            self.threads[0].join(5)             # the camera must be free before it is opened again
        self.threads, self.since = [], None
        self.changed()

    def read_now(self):
        self.want = True

    def next_frame(self, after, timeout=2.0):
        """-> (number, jpeg, boxes) of a frame newer than `after`, or None"""
        with self.new:
            self.new.wait_for(lambda: self.frame and self.frame[0] > after, timeout)
            return self.frame if self.frame and self.frame[0] > after else None

    def _open(self):
        if not str(self.cam).isdigit():
            return cv2.VideoCapture(str(self.cam))
        cap = cv2.VideoCapture(int(self.cam), cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg["camera"]["width"])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg["camera"]["height"])
        return cap

    def _see(self, run):
        cap = self._open()
        has_text, seen = collections.deque(maxlen=5), collections.deque(maxlen=5)
        try:
            ok, img = cap.read()
            if not ok:
                self.error = "The camera did not open. Close other programs that use it, or choose another camera."
            while ok and run == self.run:
                if self.size is None:
                    self.size = [img.shape[1], img.shape[0]]
                    self.changed()
                objs, texts = self.det(img)
                has_text.append(bool(texts))
                self.first_look = self.first_look or not any(has_text)
                self.job = (img, objs) if self.want or (self.auto and sum(has_text) >= 3) else None
                seen.append({o["name"] for o in objs})
                if self.cfg["speak_objects"]:
                    for name, k in collections.Counter(x for s in seen for x in s).items():
                        if k >= 3:
                            self.voice.say([("en", f"I can see {R.article(name.replace('_', ' '))}")], ("object", name), prio=1)
                k = min(1.0, VIEW_WIDTH / img.shape[1])
                small = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img
                jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()
                boxes = {"w": small.shape[1], "h": small.shape[0],
                         "objects": [{**o, "box": [round(v * k, 1) for v in o["box"]]} for o in objs],
                         "texts": [[round(v * k, 1) for v in t["box"]] for t in texts]}
                with self.new:
                    self.n += 1
                    self.frame = (self.n, jpg, boxes)
                    self.new.notify_all()
                ok, img = cap.read()
            if not ok and run == self.run and not self.error:
                self.error = "The camera stopped sending pictures. Check its cable, then start it again."
        except Exception as e:
            print("[camera]", type(e).__name__, e, flush=True)
            self.error = f"The camera view stopped: {e}"
        finally:
            cap.release()
            if run == self.run:
                self.on = False
                self.changed()

    def _read(self, run):
        c = self.cfg["ocr"]
        while run == self.run:
            job, self.job = self.job, None
            if job is None:
                time.sleep(0.02)
                continue
            asked, self.want = self.want, False
            self.since = round(time.time() * 1000)
            self.changed()
            if self.first_look or asked:        # not again while the same text stays in view
                self.voice.say([("en", "Reading text, please hold still")], ("cue", "reading"), every=5)
                self.first_look = False
            res = self.ocr.read(*job, c["live_max_side"], c["live_sharpness_min"], c["conf_prefer"])
            if run != self.run:
                return
            self.since = None
            self.reading = {"status": res["status"], "error": res.get("error"), "sharpness": res["sharpness"],
                            "seconds": round(res["ms"] / 1000, 1), "when": time.strftime("%H:%M:%S"),
                            "readings": [{k: r[k] for k in ("lang", "text", "conf", "status", "object")}
                                         for r in res["readings"]]}
            self.speak_readings(self.voice, res)
            if res["status"] in ("no_text", "low_confidence", "blurry"):
                self.voice.say([("en", "I can see text but I cannot read it. Move closer.")], ("cue", "unreadable"))
            self.changed()
            if res["status"] in ("blurry", "error"):
                time.sleep(0.5)
