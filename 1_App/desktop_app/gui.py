"""AWPS-Vision desktop program. Double-click AWPS-Vision.bat.

The window is a page shown by Microsoft Edge in app mode (no address bar). This program serves that page on this
computer only (127.0.0.1) and runs the models of ../live_app behind it. Nothing is sent to the internet.

  python gui.py                 normal start
  python gui.py --no-window     only prints the address (for tests)
"""
import argparse
import http.cookies
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIVE_APP = HERE.parent / "live_app"
WEB = HERE / "web"
ROOT = HERE.parent.parent
TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".svg": "image/svg+xml", ".woff2": "font/woff2", ".txt": "text/plain; charset=utf-8"}
MAX_UPLOAD = 60 * 1024 * 1024


class Program:
    """Everything behind the window. `phase`: loading -> ready, or error."""

    def __init__(self, camera=None):
        self.phase, self.message, self.version = "loading", "Starting", 0
        self.cond = threading.Condition()
        self.photos = self.live = self.voice = self.ocr = None
        self.camera = camera
        self.windows, self.had_window, self.left = 0, False, 0.0

    def changed(self):
        with self.cond:
            self.version += 1
            self.cond.notify_all()

    def step(self, text):
        self.message = text
        print("[start]", text, flush=True)
        self.changed()

    def load(self):
        try:
            self.step("Loading the object detector")
            sys.path.append(str(LIVE_APP))
            import app as live_app              # the working app: detector, OCR process, speaking rules
            from live import Live
            from photos import Photos
            from voice import Voice
            cfg = live_app.CFG
            self.photos = Photos(cfg, HERE / "saved" / "readings.json", self.changed)
            for f in sorted((HERE / "samples").glob("*")):
                if f.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    self.photos.add(re.sub(r"^\d+ ", "", f.name), f.read_bytes())
            det_lock, ocr_lock = threading.Lock(), threading.Lock()
            detector = live_app.Detector()

            def det(img):                       # photos and camera share one model
                with det_lock:
                    return detector(img)
            import numpy as np
            det(np.zeros((640, 640, 3), np.uint8))   # the first run is slow, so do it now
            self.step("Loading the voices")
            self.voice = Voice(LIVE_APP / "voice.ps1", cfg["repeat_after_s"], live_app.NO_WINDOW, self.changed)
            self.step("Loading the text reader")
            self.ocr = ocr = live_app.Ocr()
            ocr.start()
            plain_read = ocr.read

            class Shared:
                def read(self, *a):
                    with ocr_lock:
                        return plain_read(*a)
            self.live = Live(cfg, det, Shared(), self.voice, live_app.speak_readings, self.changed)
            if self.camera is not None:
                self.live.cam = self.camera
            self.photos.start(det, Shared())
            self.phase = "ready"
            self.step("Ready")
        except BaseException as e:              # SystemExit too: the live app uses it for a missing file
            traceback.print_exc()
            self.phase, self.message = "error", str(e) or type(e).__name__
            self.changed()

    def state(self):
        v = self.voice
        return {"phase": self.phase, "message": self.message,
                "voice": v and {"on": v.on, "langs": v.langs, "error": v.error, "speaking": v.speaking, "log": list(v.log)},
                "photos": self.photos.view() if self.photos else [], "live": self.live and self.live.view()}

    def close(self):
        for part in (self.live and self.live.stop, self.voice and self.voice.close, self.ocr and self._close_ocr):
            try:
                part and part()
            except Exception:
                traceback.print_exc()

    def _close_ocr(self):
        self.ocr.quit = True
        self.ocr.close()


def results():
    """The Results screen, read from the project's own result files."""
    rows = []
    for ln in (ROOT / "2_Detector" / "results" / "class_table_v3.md").read_text(encoding="utf-8").splitlines():
        if re.match(r"\| \d+ \|", ln):
            c = [x.strip().strip("*") for x in ln.split("|")]
            if c[4] != "-":
                rows.append([c[2].replace("_", " "), float(c[4]), c[7] == "yes"])
    return {"classes": sorted(rows, key=lambda r: -r[1])}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    prog = key = port = None

    def log_message(self, *a):
        pass

    def send(self, body=b"", kind="application/json", code=200, extra=()):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def allowed(self):
        """Only our own window: right address, and the secret it got when it was opened."""
        if self.headers.get("Host") != f"127.0.0.1:{self.port}":
            return False
        c = http.cookies.SimpleCookie(self.headers.get("Cookie", "")).get("awps_vision")
        return bool(c) and secrets.compare_digest(c.value, self.key)

    def do_GET(self):
        url = urllib.parse.urlsplit(self.path)
        q = dict(urllib.parse.parse_qsl(url.query))
        path = url.path
        if path == "/" and secrets.compare_digest(q.get("k", ""), self.key):
            return self.send(b"", "text/plain", 302, [("Location", "/index.html"), ("Set-Cookie",
                             f"awps_vision={self.key}; HttpOnly; SameSite=Strict; Path=/")])
        if not self.allowed():
            return self.send({"error": "Open the program with AWPS-Vision.bat."}, code=403)
        p = self.prog
        if path == "/api/events":
            return self.events()
        if path == "/api/results":
            return self.send(results())
        if path == "/api/frame":
            f = p.live and p.live.next_frame(int(q.get("after", 0)))
            if not f:
                return self.send(b"", "text/plain", 204)
            return self.send(f[1], "image/jpeg", extra=[("X-Frame", str(f[0])), ("X-Boxes", json.dumps(f[2]))])
        if path.startswith("/photo/"):
            jpg = p.photos and p.photos.jpeg(path[7:], 240 if "thumb" in q else None)
            return self.send(jpg, "image/jpeg") if jpg else self.send({"error": "Photo not found"}, code=404)
        f = (WEB / path.lstrip("/")).resolve()
        if f.is_file() and WEB in f.parents and f.suffix in TYPES:
            return self.send(f.read_bytes(), TYPES[f.suffix])
        self.send({"error": "Not found"}, code=404)

    def events(self):
        """The state, sent again after every change. When this connection ends, the window was closed."""
        p, sent, tick = self.prog, -1, 0.0
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        with p.cond:
            p.windows, p.had_window = p.windows + 1, True
        try:
            while True:
                with p.cond:
                    p.cond.wait_for(lambda: p.version != sent, 1.0)
                    fresh, sent = p.version != sent, p.version
                if fresh:
                    self.wfile.write(b"data: " + json.dumps(p.state(), ensure_ascii=False).encode() + b"\n\n")
                else:
                    self.wfile.write(b": still here\n\n")
                self.wfile.flush()
                time.sleep(0.04)
        except OSError:
            pass
        finally:
            with p.cond:
                p.windows -= 1
                p.left = time.monotonic()

    def do_POST(self):
        size = int(self.headers.get("Content-Length") or 0)
        if not self.allowed() or size > MAX_UPLOAD:
            self.close_connection = True
            return self.send({"error": "This file is too large (limit 60 MB)." if size > MAX_UPLOAD else "Not allowed"}, code=403)
        body = self.rfile.read(size)
        p, path = self.prog, urllib.parse.urlsplit(self.path).path
        try:
            if p.phase != "ready":
                raise ValueError("The program is still loading.")
            if path == "/api/photos":
                name = urllib.parse.unquote(self.headers.get("X-Name", "photo"))
                return self.send({"id": p.photos.add(name, body)})
            d = json.loads(body or b"{}")
            if path == "/api/live/start":
                p.live.start(d.get("cam", p.live.cam))
            elif path == "/api/live/stop":
                p.live.stop()
            elif path == "/api/live/read":
                p.live.read_now()
            elif path == "/api/live/auto":
                p.live.auto = bool(d["on"])
            elif path == "/api/voice":
                p.voice.set_on(d["on"])
            elif path == "/api/say":
                self.say(d["id"])
            elif path == "/api/say/stop":
                p.voice.stop()
            elif path == "/api/photos/again":
                p.photos.again(d["id"], bool(d.get("force")))
            elif path == "/api/photos/remove":
                p.photos.remove(d["id"])
            elif path == "/api/save":
                folder, n = p.photos.save(HERE / "output")
                if hasattr(os, "startfile") and d.get("open", True):
                    os.startfile(folder)
                return self.send({"folder": str(folder), "count": n})
            else:
                return self.send({"error": "Not found"}, code=404)
            p.changed()
            self.send({"ok": True})
        except ValueError as e:
            self.send({"error": str(e)}, code=400)
        except Exception as e:
            traceback.print_exc()
            self.send({"error": f"{type(e).__name__}: {e}"}, code=500)

    def say(self, pid):
        import reader as R
        p = self.prog
        if pid == "live":
            r = [x for x in (p.live.reading or {}).get("readings", []) if x["status"] == "ok"]
            lines = [R.sentence(x) for x in r]
        else:
            photo = p.photos.get(pid)
            lines = photo["result"]["lines"] if photo and photo["status"] == "done" else []
        if not p.voice.on:
            raise ValueError("The voice is off. Turn it on at the top first.")
        if not p.voice.p:
            raise ValueError("The Windows voice did not start, so nothing can be spoken.")
        p.voice.say_lines(lines, pid)


def open_window(url):
    """Edge (or Chrome) as a window of its own; else the normal browser."""
    places = [Path(os.environ.get(v, "")) / rest for v in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")
              if os.environ.get(v) for rest in ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe")]
    exe = next((str(x) for x in sorted(places, key=lambda x: "chrome.exe" in x.name) if x.exists()), None) or shutil.which("msedge")
    if exe:
        profile = Path(os.environ.get("LOCALAPPDATA", str(HERE))) / "AWPS_Vision" / "window"
        return subprocess.Popen([exe, f"--app={url}", f"--user-data-dir={profile}", "--window-size=1380,900", "--no-first-run",
                          "--no-default-browser-check", "--hide-crash-restore-bubble", "--disable-background-mode", "--disable-features=Translate,msEdgeSidebarV2"])
    else:
        import webbrowser
        webbrowser.open(url)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--camera", help="camera number, or a video file for tests")
    a = ap.parse_args()
    if sys.stdout is None or not a.no_window:   # started without a console: keep the messages in a file
        sys.stdout = sys.stderr = open(HERE / "gui.log", "w", encoding="utf-8", buffering=1)
    prog = Program(a.camera)
    server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    server.daemon_threads = True
    Handler.prog, Handler.key, Handler.port = prog, secrets.token_urlsafe(24), server.server_port
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/?k={Handler.key}"
    window = None
    if a.no_window:
        print("URL", url, flush=True)
    else:
        window = open_window(url)
    threading.Thread(target=prog.load, daemon=True).start()
    try:
        while a.no_window or not (prog.had_window and prog.windows == 0 and time.monotonic() - prog.left > 4):
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    prog.close()
    if window and window.poll() is None and sys.platform == "win32":   # Edge stays in the background after its window closes
        subprocess.run(["taskkill", "/PID", str(window.pid), "/T", "/F"], creationflags=subprocess.CREATE_NO_WINDOW,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os._exit(0)                                 # the model threads do not stop by themselves


if __name__ == "__main__":
    main()
