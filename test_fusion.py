"""Self-test of the confusion fusion rule (no camera, no models). Run:  python test_fusion.py
The second test drives the real server with a fake clock; it writes its logs to a temporary folder."""
import json, tempfile
import logger
import server
from fusion import Fusion


def run(seconds, emotion=0.0, away=False, history=()):
    """One unanswered question for `seconds`; returns the last evaluation."""
    f = Fusion()
    f.done = dict(enumerate(history, start=10))
    f.tick(0, 0.0)
    r = None
    for i in range(1, int(seconds * 10) + 1):
        now = i / 10
        f.tick(0, now)
        if i % 7 == 0:
            f.add_emotion(emotion, now, now)
        f.add_gaze(not (away and i % 20 >= 10), now)        # away = 1 s off, 1 s on
        r = f.evaluate(now)
    return r


def test_rule():
    assert not run(5)["show"]
    assert not run(5, emotion=0.6)["show"]                          # one signal alone: no hint
    assert not run(5, away=True)["show"]
    assert not run(15)["show"]                                      # slow alone
    assert run(5, emotion=0.35, away=True)["active"] == "emotion+gaze"
    assert run(5, emotion=0.35, away=True)["show"]
    assert not run(3, emotion=0.9, away=True)["show"]               # too early in the question
    assert not run(8, emotion=0.35)["show"]                         # limit before any answer is 9 s
    assert run(10, emotion=0.35)["show"]
    assert run(10, away=True)["show"]                               # slow + gaze, neutral face
    assert not run(10, emotion=0.35, history=(10, 12))["show"]      # a slow reader: usual 11 s -> limit 16.5 s
    assert run(17, emotion=0.35, history=(10, 12))["show"]
    f = Fusion()                                                    # pause and re-visit
    f.tick(0, 0); f.tick(0, 5); f.tick(1, 6); f.tick(1, 9); f.tick(0, 10); f.tick(0, 12)
    f.tick(0, 30, paused=True); f.tick(0, 31)
    assert f.time_on == {0: 8, 1: 3}, f.time_on                     # 5 + 2 + 1; the pause is not counted
    print("fusion rule ok")


def test_server():
    logger.LOG_DIR = tempfile.mkdtemp()
    clock = [1000.0]
    server.time.time = lambda: clock[0]
    server.LOGGER.set_session("T", "adaptive")
    server._save_point = lambda x, y: None

    def start_quiz():
        server.state.update(stage="quiz", role="student", q=0, answers=[None, None], hint=None, phone=False,
                            quiz=[{"options": list("abcd"), "answer": 0, "dist": [60, 20, 10, 10]}] * 2,
                            q_start=clock[0])

    def step(seconds, confused=0.0, on=True, phone=False):
        for _ in range(int(seconds / 0.3)):
            clock[0] += 0.3
            for _ in range(3):
                server.handle({"type": "gaze", "found": True, "on": on, "x": None, "y": None})
            extra = {"emotion": {"found": True, "t": clock[0], "scores": {"fear": confused * 100}}}
            if phone:
                extra["yolo"] = {"found": True, "t": clock[0]}
            server.handle({"type": "status", "hand": True, "light": "Good", "pose": "", "hold": 0, "extra": extra})

    start_quiz()
    step(6, confused=0.6)
    assert server.state["hint"] is None and server.state["signals"] == "emotion"
    step(6, confused=0.6)
    hint = server.state["hint"]
    assert hint and hint["why"].startswith("emotion+slow") and hint["drop"] == 2, hint
    server.state["answers"][0] = 1
    step(0.6)
    assert server.state["hint"] is None
    server.state.update(stage="slides")
    step(0.6)
    start_quiz()
    step(20, confused=0.9, on=False, phone=True)                    # quiz paused: nothing is combined
    assert server.state["phone"] and server.state["hint"] is None
    server.state.update(stage="slides", phone=False)
    step(0.6)
    server.LOGGER.condition = "non_adaptive"
    start_quiz()
    step(15, confused=0.9, on=False)
    assert server.state["hint"] is None
    rows = open(server.LOGGER.path, encoding="utf-8-sig").read()
    assert "hint_shown" in rows and "emotion+slow" in rows and "confusion_signals" in rows
    print("server integration ok")


if __name__ == "__main__":
    test_rule()
    test_server()
    print("ALL OK")
