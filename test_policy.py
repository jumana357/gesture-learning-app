"""Quick self-test of the automatic model switching (no camera, no big models needed).
Run:  python test_policy.py
"""
import time, threading
import policy
from pipeline import SlowModule, SlowWorker


def ctx(stage, role="", q_open=False, condition="adaptive", server_up=True):
    return dict(stage=stage, role=role, q_open=q_open, condition=condition, server_up=server_up)


def test_table():
    w = policy.wanted
    assert w(ctx("signin")) == {"face"}
    assert w(ctx("role", role="teacher")) == {"face"}          # a stale role from the last user must not matter
    assert w(ctx("calibration", "student")) == set()
    assert w(ctx("slides", "teacher")) == {"pose", "yolo"}
    assert w(ctx("slides", "student")) == {"gaze"}
    assert w(ctx("quiz", "student", q_open=True)) == {"gaze", "yolo", "emotion"}
    assert w(ctx("quiz", "student", q_open=False)) == {"gaze", "yolo"}       # answered: emotion stops
    assert w(ctx("summary", "student")) == set()
    assert w(ctx("editor", "teacher")) == set()
    # a teacher never gets gaze / emotion / phone check, on any screen
    for st in ("signin", "role", "calibration", "slides", "quiz", "summary", "editor"):
        assert not (w(ctx(st, "teacher", q_open=True)) & {"gaze", "emotion"}), st
    # non-adaptive condition: no emotion, no gaze - the phone check stays (it is not an adaptation)
    assert w(ctx("quiz", "student", q_open=True, condition="non_adaptive")) == {"yolo"}
    assert w(ctx("slides", "student", condition="non_adaptive")) == set()
    assert w(ctx("quiz", "student", q_open=True, condition="none")) == {"gaze", "yolo", "emotion"}   # 'none' is NOT non-adaptive
    # server down -> sign-in screen
    assert w(dict(stage="signin", role="", q_open=False, condition="none", server_up=False)) == {"face"}
    assert policy.warm(ctx("slides", "student")) == {"yolo", "emotion"}
    assert policy.warm(ctx("slides", "teacher")) == set()
    assert policy.hands_needed(ctx("signin")) is False
    assert policy.hands_needed(ctx("signin", server_up=False)) is True
    assert policy.hands_needed(ctx("role")) is True
    print("policy table ok")


class Fake(SlowModule):
    loads = 0

    def __init__(self, name, every=0.01, load_s=0.0):
        self.name, self.every, self.enabled, self.load_s, self.ready = name, every, False, load_s, False

    def is_loaded(self):
        return self.ready

    def _load(self):
        Fake.loads += 1
        time.sleep(self.load_s)
        self.ready = True

    def process(self, frame):
        if not self.ensure_loaded():
            return {}
        return {"t": time.time(), "found": True}


class Broken(Fake):
    def _load(self):
        raise RuntimeError("no package")


def test_worker():
    import numpy as np
    mods = [Fake(n) for n in policy.AUTO]
    worker = SlowWorker(mods).start()
    frame = np.zeros((4, 4, 3), np.uint8)
    assert worker.submit(frame) is None and worker._frame is None       # everything off: no frame is even copied
    # switch on -> results appear; switch off -> the result is deleted at once
    assert worker.set_enabled("gaze", True) and not worker.set_enabled("gaze", True)
    for _ in range(30):
        worker.submit(frame); time.sleep(0.02)
    assert "gaze" in worker.snapshot() and "face" not in worker.snapshot()
    assert worker.set_enabled("gaze", False)
    assert "gaze" not in worker.snapshot()
    time.sleep(0.1)
    assert "gaze" not in worker.snapshot(), "a switched-off module wrote a result"
    # apply(): exactly the wanted models run, and the changes are reported
    ch = policy.apply(worker, ctx("quiz", "student", q_open=True))
    assert sorted(ch) == [("emotion", True), ("gaze", True), ("yolo", True)], ch
    assert policy.apply(worker, ctx("quiz", "student", q_open=True)) == []          # nothing changed: nothing to do
    ch = policy.apply(worker, ctx("quiz", "student", q_open=False))
    assert ch == [("emotion", False)], ch
    ch = policy.apply(worker, ctx("slides", "teacher"))
    assert sorted(ch) == [("gaze", False), ("pose", True)], ch
    # veto: --no-pose
    assert policy.apply(worker, ctx("slides", "teacher"), veto={"pose"}) == [("pose", False)]
    worker.stop()
    print("worker on/off ok")


def test_warm_and_broken():
    a, b = Fake("a", load_s=0.3), Fake("b", load_s=0.0)
    w = SlowWorker([a, b])
    Fake.loads = 0
    assert b.ensure_loaded()                                   # b is loaded first
    w.warm("a"); w.warm("a"); w.warm("a")                      # three warm-ups -> one slow load in the background
    time.sleep(0.05)
    t0 = time.time()
    assert b.ensure_loaded() is True and time.time() - t0 < 0.1    # a running module never waits for another module's load
    th = [threading.Thread(target=a.ensure_loaded) for _ in range(4)]
    [t.start() for t in th]; [t.join() for t in th]
    assert a.ready and Fake.loads == 2, Fake.loads                  # a loaded once (not 4 or 7 times) + b once
    bad = Broken("bad")
    w2 = SlowWorker([bad])
    assert bad.ensure_loaded() is False and bad.broken and bad.enabled is False
    assert w2.set_enabled("bad", True) is False                      # a broken module is never switched on again
    print("warm-up / broken ok")


if __name__ == "__main__":
    test_table()
    test_worker()
    test_warm_and_broken()
    print("ALL OK")
