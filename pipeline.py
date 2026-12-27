"""Background worker for the HEAVY models (YOLO, pose, face, emotion, gaze...).

Problem: swipe.py must stay fast, or swipes stop working well.
The heavy models are slow, so they must NOT run inside the swipe loop.

Idea: each heavy model is a small "module" with its OWN background thread.
The thread takes the newest camera frame, runs the model, and keeps the latest result.
The swipe loop never waits. The latest result of every module is available at any time
with  worker.snapshot().

How to add a new feature:
  1. Make a class that extends SlowModule.
  2. Set  name  and  every  (minimum seconds between runs).
  3. Write  process(self, frame)  ->  return a small dict with plain numbers / text / lists.
  4. Add the class to the list of modules (in swipe.py).
A module is switched on and off while the program runs with  worker.set_enabled(name, True / False).
swipe.py does this AUTOMATICALLY from policy.py (which screen is open, teacher or student ...),
so a heavy model only costs CPU while some screen really needs it. Nobody presses a key.
The dict you return is shown in the "extra" part of the state and is saved in the experiment log.
"""
import threading, time


class SlowModule:
    name = "module"       # unique name, used as the key in the results
    every = 0.5           # run at most once every this many seconds
    enabled = True        # False = this module is switched off (it costs nothing)
    broken = False        # True = it could not load (missing package ...): it is never switched on again
    INSTALL_HINT = ""     # shown when the model cannot load, e.g. "pip install ultralytics"

    _load_lock = threading.Lock()      # models load one at a time (two big imports at once would freeze the PC)

    def process(self, frame):
        """frame = the newest camera image (BGR, mirrored like the preview). Do not draw on it.
        Return a dict (numbers / text / lists only)."""
        return {}

    # ---- loading: the heavy model is loaded ONCE, the first time it is needed (or a bit earlier: warm-up) ----
    def is_loaded(self):
        return True                    # a module without a heavy model is always "loaded"

    def _load(self):
        pass                           # override: load the model (called by ensure_loaded only)

    def ensure_loaded(self):
        """Load the model if it is not loaded yet. Safe to call from two threads. Returns True when ready."""
        if self.broken:
            return False
        if self.is_loaded():
            return True                # fast path: no lock, so a running module never waits for another one's load
        with SlowModule._load_lock:
            if self.is_loaded():
                return True
            try:
                self._load()
                return True
            except Exception as e:
                print(f"[{self.name.upper()}] could not start: {e}{self.INSTALL_HINT}")
                self.broken, self.enabled = True, False
                return False

    # ---- called when the worker switches the module on / off ----
    def on_enable(self):
        pass                           # override: forget old tracking state

    def on_disable(self):
        pass


class SlowWorker:
    def __init__(self, modules):
        self.modules = list(modules)
        self.results = {}                       # name -> latest result dict
        self.ms = {}                            # name -> how many ms the last run took
        self._frame, self._frame_id = None, 0
        self._last_submit = 0.0
        self._warming = set()
        self._lock = threading.Lock()
        self._stop = threading.Event()

    def get(self, name):
        for m in self.modules:
            if m.name == name:
                return m
        return None

    def start(self):
        for m in self.modules:                  # one thread for each module
            threading.Thread(target=self._run, args=(m,), daemon=True).start()
        return self

    def stop(self):
        self._stop.set()

    def set_enabled(self, name, on):
        """Switch ONE module on / off. Returns True when its state really changed.
        Switching off also deletes its last result, so an old result is never mistaken for a new one."""
        m = self.get(name)
        if m is None or m.enabled == on or (on and m.broken):
            return False
        if on:
            m.on_enable()
            self._last_submit = 0.0                 # hand it a fresh frame at once
            m.enabled = True
        else:
            m.enabled = False
            m.on_disable()
            with self._lock:
                self.results.pop(name, None)
                self.ms.pop(name, None)
        return True

    def warm(self, name):
        """Load the model of a module in the background WITHOUT running it (so it starts instantly later).
        It costs memory, but no CPU per frame."""
        m = self.get(name)
        if m is None or m.broken or m.is_loaded() or name in self._warming:
            return
        self._warming.add(name)

        def job():
            try:
                m.ensure_loaded()
            finally:
                self._warming.discard(name)
        threading.Thread(target=job, daemon=True).start()

    def submit(self, frame):
        """Called by the swipe loop with every new camera frame (cheap: it only stores a copy).
        When only slow modules are on (for example brightness once a second) most frames are not even copied."""
        pace = min((m.every for m in self.modules if m.enabled), default=None)
        now = time.time()
        if pace is None or now - self._last_submit < pace:
            return
        self._last_submit = now
        with self._lock:
            self._frame = frame.copy()          # copy, because the loop draws on its own frame afterwards
            self._frame_id += 1

    def snapshot(self):
        """Latest results of all modules (safe to send as JSON)."""
        if not self.modules:
            return {}
        with self._lock:
            out = dict(self.results)
            out["_ms"] = dict(self.ms)          # timing of each module (useful for your report)
            return out

    def _run(self, m):
        seen, last, retry_at = 0, 0.0, 0.0
        while not self._stop.is_set():
            with self._lock:
                frame, fid = self._frame, self._frame_id
            now = time.time()
            if frame is None or fid == seen or not m.enabled or now < retry_at:
                time.sleep(0.01)
                continue
            seen = fid
            if now - last < m.every:
                continue
            last = now
            t0 = time.time()
            try:
                out = m.process(frame) or {}
            except Exception as e:             # a broken module must never stop the swipes
                print(f"[PIPELINE] module '{m.name}' failed: {e}")
                out = {"error": str(e)}
                retry_at = time.time() + 5     # wait 5 seconds before trying again
            with self._lock:
                if not m.enabled:                 # switched off while it was running: throw the result away
                    continue
                self.results[m.name] = out
                self.ms[m.name] = round((time.time() - t0) * 1000)


# ---------------------------------------------------------------------------
# Example module (it shows the pattern, and it is a useful check of the light)
# ---------------------------------------------------------------------------
class BrightnessModule(SlowModule):
    name = "brightness"
    every = 1.0

    def process(self, frame):
        return {"mean": round(float(frame.mean()), 1)}


def default_modules():
    """Modules that always run (tiny). The big ones are added in swipe.py and are switched on only when policy.py says so."""
    return [BrightnessModule()]
