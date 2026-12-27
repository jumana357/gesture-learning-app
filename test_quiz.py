"""Self-test of changing an answer and confirming before the quiz ends (no camera). Run:  python test_quiz.py"""
import tempfile
import logger
import server

clock = [1000.0]


def g(name):
    server.handle({"type": "gesture", "name": name})


def start():
    server.state.update(stage="quiz", role="student", user="T", q=0, answers=[None, None], finish_ask=False,
                        hint=None, phone=False, help=False, q_start=clock[0],
                        quiz=[{"options": list("abcd"), "answer": 0, "dist": [60, 20, 10, 10]}] * 2)


if __name__ == "__main__":
    logger.LOG_DIR = tempfile.mkdtemp()
    server.time.time = lambda: clock[0]
    server.LOGGER.set_session("T", "adaptive")
    s = server.state
    start()
    g("finger_2"); g("finger_1")
    assert s["answers"] == [0, None]                       # changed B -> A
    g("swipe_down")
    assert s["stage"] == "quiz" and s["finish_ask"]        # asks first
    g("finger_3"); g("swipe_left")
    assert s["answers"] == [0, None] and s["q"] == 0       # nothing else works while asked
    g("swipe_up")
    assert not s["finish_ask"] and s["stage"] == "quiz"    # cancelled
    g("swipe_left"); g("swipe_left")
    assert s["finish_ask"] and s["stage"] == "quiz"        # last question also asks
    g("swipe_right")
    assert not s["finish_ask"] and s["q"] == 1
    g("swipe_down"); g("thumbs_up")
    assert s["stage"] == "summary" and not s["finish_ask"]
    clock[0] += 4; g("thumbs_up")
    assert s["stage"] == "summary"                         # a thumb still held does not change the user
    g("swipe_right")
    assert s["stage"] == "summary"                         # no way back to edit after seeing the answers
    clock[0] += 4; g("thumbs_up")
    assert s["stage"] == "role"
    rows = open(server.LOGGER.path, encoding="utf-8-sig").read()
    assert "answer_change" in rows and "finish_prompt_shown" in rows
    print("quiz flow ok")
