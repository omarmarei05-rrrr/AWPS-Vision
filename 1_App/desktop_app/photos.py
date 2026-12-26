"""The Photos screen: photos wait in a line, are read one by one, and finished readings are remembered on disk."""
import csv
import hashlib
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np

import reader as R


def spoken_lines(res):
    """Everything that is said about one photo: [[(voice language, words), ...], ...]"""
    if res["status"] == "error":
        return []
    ok = [r for r in res["readings"] if r["status"] == "ok"]
    lines = [R.sentence(r) for r in ok]
    named = {r["object"] for r in ok}
    lines += [[("en", "I can see " + R.article(n.replace("_", " ")))]
              for n in sorted({o["name"] for o in res["objects"]} - named)]
    if res["status"] == "blurry":
        lines.append([("en", "The image is too blurry to read.")])
    elif any(r["status"] != "ok" for r in res["readings"]):
        lines.append([("en", "There is text I am not confident about.")])
    return lines or [[("en", "I cannot see any object or text I know.")]]


def bounds(poly):
    p = np.asarray(poly, dtype=float)
    return [round(float(v), 1) for v in (p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max())]


class Photos:
    def __init__(self, cfg, saved_file, changed):
        self.cfg, self.saved_file, self.changed = cfg, saved_file, changed
        self.items, self.lock = [], threading.RLock()
        self.wake = threading.Event()
        self.det = self.ocr = None
        self.stamp = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:8]
        try:
            self.saved = json.loads(saved_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.saved = {}

    def start(self, det, ocr):
        self.det, self.ocr = det, ocr
        threading.Thread(target=self._run, daemon=True).start()
        self.wake.set()

    # ---- the list
    def add(self, name, data):
        """-> id. Raises ValueError with a message for the person when the file is not a usable picture."""
        pid = hashlib.sha256(data).hexdigest()[:16]
        with self.lock:
            if any(p["id"] == pid for p in self.items):
                return pid
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
        if img is None:
            raise ValueError(f"{name} could not be opened. Use a .jpg or .png photo.")
        k = self.cfg["ocr"]["photo_shrink_to"] / max(img.shape[:2])
        if k < 1:                               # same as the live app: phone photos are read at this size
            img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        res = self.saved.get(f"{pid}-{self.stamp}")
        p = {"id": pid, "name": Path(name).stem[:80], "img": img, "w": img.shape[1], "h": img.shape[0],
             "status": "done" if res else "waiting", "since": None, "result": res, "force": False}
        with self.lock:
            if not any(q["id"] == pid for q in self.items):
                self.items.append(p)
        self.wake.set()
        self.changed()
        return pid

    def get(self, pid):
        with self.lock:
            return next((p for p in self.items if p["id"] == pid), None)

    def remove(self, pid):
        with self.lock:
            self.items = [p for p in self.items if p["id"] != pid]
        self.changed()

    def again(self, pid, force):
        p = self.get(pid)
        if p and p["status"] in ("done", "error"):
            p.update(status="waiting", force=force)
            self.wake.set()
            self.changed()

    def view(self):
        with self.lock:
            return [{k: v for k, v in p.items() if k not in ("img", "force")} for p in self.items]

    def jpeg(self, pid, side=None):
        p = self.get(pid)
        if p is None:
            return None
        img = p["img"]
        if side and side < max(img.shape[:2]):
            k = side / max(img.shape[:2])
            img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()

    # ---- reading
    def _run(self):
        while True:
            self.wake.wait()
            with self.lock:
                p = next((p for p in self.items if p["status"] == "waiting"), None)
                if p is None:
                    self.wake.clear()
                    continue
                p.update(status="reading", since=round(time.time() * 1000))
            self.changed()
            try:
                p["result"] = self._read(p)
                p["status"] = "error" if p["result"]["status"] == "error" else "done"
            except Exception as e:              # one bad photo must not stop the others
                print("[photo]", p["name"], type(e).__name__, e, flush=True)
                p["result"], p["status"] = {"status": "error", "error": str(e)}, "error"
            p["since"] = None
            if p["status"] == "done":
                self.saved[f"{p['id']}-{self.stamp}"] = p["result"]
                self.saved_file.parent.mkdir(exist_ok=True)
                self.saved_file.write_text(json.dumps(self.saved, ensure_ascii=False), encoding="utf-8")
            self.changed()

    def _read(self, p):
        t0 = time.time()
        objs, _ = self.det(p["img"])
        res = self.ocr.read(p["img"], objs, self.cfg["ocr"]["photo_max_side"], 0 if p["force"] else None)
        if res["status"] == "error":
            return {"status": "error", "error": res.get("error", "")}
        out = {"status": res["status"], "objects": objs, "sharpness": res["sharpness"],
               "readings": [{k: r[k] for k in ("lang", "text", "conf", "status", "object")} |
                            {"boxes": [bounds(q) for q in r["polys"]]} for r in res["readings"]],
               "limit": self.cfg["ocr"]["sharpness_min"], "forced": p["force"],
               "seconds": round(time.time() - t0, 1), "when": time.strftime("%d %b %Y, %H:%M")}
        out["lines"] = spoken_lines(out)
        return out

    # ---- "Save results"
    def save(self, folder):
        """Marked pictures + results.json + results.csv in a new folder. -> (folder, number of photos)"""
        with self.lock:
            done = [p for p in self.items if p["status"] == "done"]
        out = folder / time.strftime("%Y-%m-%d_%H-%M-%S")
        out.mkdir(parents=True, exist_ok=True)
        rows = []
        for n, p in enumerate(done, 1):
            r = p["result"]
            cv2.imencode(".jpg", mark(p["img"], r))[1].tofile(str(out / f"{n:02d}_{p['id'][:6]}.jpg"))
            rows.append({"picture": f"{n:02d}_{p['id'][:6]}.jpg", "photo": p["name"], "status": r["status"],
                         "objects": ", ".join(f"{o['name']} {o['conf']:.2f}" for o in r["objects"]),
                         "text": " | ".join(x["text"] for x in r["readings"] if x["status"] == "ok"),
                         "says": " | ".join(" ".join(w for _, w in ln) for ln in r["lines"]),
                         "sharpness": r["sharpness"], "seconds": r["seconds"]})
        (out / "results.json").write_text(json.dumps([{"photo": p["name"], **p["result"]} for p in done],
                                                     ensure_ascii=False, indent=1), encoding="utf-8")
        with open(out / "results.csv", "w", newline="", encoding="utf-8-sig") as f:   # -sig: Arabic opens right in Excel
            w = csv.DictWriter(f, ["picture", "photo", "status", "objects", "text", "says", "sharpness", "seconds"])
            w.writeheader()
            w.writerows(rows)
        return out, len(done)


def mark(img, res):
    """The picture with white object boxes and yellow text boxes, like on the screen."""
    v = img.copy()
    t = max(2, round(max(v.shape[:2]) / 500))
    for r in res["readings"]:
        for b in r["boxes"]:
            cv2.rectangle(v, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (61, 197, 255), t)
    s = max(v.shape[:2]) / 1500
    for o in res["objects"]:
        a, b, c, d = map(int, o["box"])
        cv2.rectangle(v, (a, b), (c, d), (43, 26, 10), t + 3)
        cv2.rectangle(v, (a, b), (c, d), (255, 255, 255), t)
        label = f"{o['name'].replace('_', ' ')} {o['conf']:.0%}"
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, s, max(1, t // 2))
        y = b if b - h - 12 > 0 else b + h + 12
        x = max(0, min(a, v.shape[1] - w - 12))
        cv2.rectangle(v, (x, y - h - 12), (x + w + 12, y), (255, 255, 255), -1)
        cv2.putText(v, label, (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX, s, (117, 58, 11), max(1, t // 2), cv2.LINE_AA)
    return v
