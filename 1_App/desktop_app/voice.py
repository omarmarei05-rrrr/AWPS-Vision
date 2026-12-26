"""Speech for the window: the live app's offline Windows voices (voice.ps1), plus on/off, stop,
a log of what was said, and which line is being spoken now (so the screen can highlight it)."""
import base64
import collections
import json
import queue
import subprocess
import threading
import time


class Voice:
    def __init__(self, script, repeat_after_s, no_window=0, changed=lambda: None):
        self.script, self.repeat, self.no_window, self.changed = script, repeat_after_s, no_window, changed
        self.on, self.p, self.langs, self.error = True, None, [], None
        self.last = {}                          # key -> time it was last said (used by speak_readings too)
        self.log = collections.deque(maxlen=8)  # [clock time, parts], newest first
        self.speaking = None                    # {"key", "line"} while a line is spoken
        self.q, self.k, self.round, self.lock = queue.PriorityQueue(), 0, 0, threading.Lock()
        self._start()
        threading.Thread(target=self._run, daemon=True).start()

    def _start(self):
        try:
            p = subprocess.Popen(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(self.script)],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, creationflags=self.no_window)
            first = p.stdout.readline().decode(errors="replace").strip()
            if not first.startswith("ready"):
                raise RuntimeError(first or "the voice process closed")
            self.langs = [x for x in first[5:].strip().split(",") if x]
            self.p, self.error = p, None
        except (OSError, RuntimeError) as e:
            self.p, self.error = None, str(e)

    # ---- live camera: each thing once, then not again for a while (same rules as the live app)
    def say(self, parts, key, prio=0, every=None):
        now = time.monotonic()
        if now - self.last.get(key, -1e9) < (every or self.repeat):
            return
        self.last[key] = now
        self.log.appendleft([time.strftime("%H:%M:%S"), parts])
        self._put(prio, parts, "live", 0)
        self.changed()

    # ---- "Say it" button: these lines now, instead of anything still waiting
    def say_lines(self, lines, key):
        self.stop()
        for j, parts in enumerate(lines):
            self._put(0, parts, key, j)

    def _put(self, prio, parts, key, line):
        if self.on and self.p:
            self.k += 1
            self.q.put((prio, self.k, time.monotonic(), self.round, parts, key, line))

    def set_on(self, on):
        self.on = bool(on)
        if not self.on:
            self.stop()

    def stop(self):
        """Stops at once. A sentence cannot be cut in the middle in the voice process, so it is replaced."""
        with self.lock:
            self.round += 1
            busy = self.speaking is not None
            self.speaking = None
            if busy and self.p:
                self.p.kill()
                self._start()
        self.changed()

    def _run(self):
        while True:
            prio, _, t, rnd, parts, key, line = self.q.get()
            with self.lock:
                p = self.p
                if rnd != self.round or p is None or (prio and time.monotonic() - t > 4):
                    continue                    # stopped meanwhile, or an old object name that is no longer true
                self.speaking = {"key": key, "line": line}
            self.changed()
            try:
                can = [[g if g in self.langs else "en", s] for g, s in parts if g in self.langs or g == "en"]
                msg = [[g, base64.b64encode(s.encode()).decode()] for g, s in can]
                p.stdin.write(json.dumps(msg).encode() + b"\n")
                p.stdin.flush()
                a = p.stdout.readline().decode(errors="replace").strip()
                if a and not a.startswith("ok"):
                    print("[voice]", a, flush=True)
            except OSError:
                pass                            # stop() replaced the process
            with self.lock:
                if rnd == self.round:
                    self.speaking = None
            self.changed()

    def close(self):
        if self.p:
            self.p.kill()
