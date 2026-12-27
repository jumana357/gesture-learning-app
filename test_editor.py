"""Self-test of the gesture-only editor: create, read, update, delete (no camera). Run:  python test_editor.py"""
import os, tempfile
import logger
import server


def g(*names):
    for n in names:
        server.handle({"type": "gesture", "name": n})


if __name__ == "__main__":
    tmp = tempfile.mkdtemp()
    logger.LOG_DIR = tmp
    server.load_content()                                        # read the real lectures ...
    server.CONTENT_FILE = os.path.join(tmp, "content.json")      # ... but save into a temporary file
    server.LOGGER.set_session("T", "none")
    s, C = server.state, server.CONTENT
    assert not {"hana", "noor"} & set(C)

    server.handle({"type": "user", "user_id": "user1", "name": "User1", "via": "demo"})
    g("finger_1", "two_palms", "swipe_up", "thumbs_up", "finger_1", "finger_1")   # my lecture -> slides
    n = len(C["user1"]["slides"])
    g("finger_2", "thumbs_up")                                   # CREATE a slide
    assert len(C["user1"]["slides"]) == n + 1 and C["user1"]["slides"][1]["title"] == "CPU Scheduling"
    g("finger_1", "thumbs_up")                                   # UPDATE: replace it
    assert C["user1"]["slides"][1]["title"] == "Deadlocks"
    g("finger_3", "thumbs_up")                                   # DELETE it
    assert len(C["user1"]["slides"]) == n
    g("finger_2", "swipe_down")                                  # cancel changes nothing
    assert len(C["user1"]["slides"]) == n

    g("swipe_down", "finger_2")                                  # quiz
    q = len(C["user1"]["quiz"])
    g("finger_2", "swipe_left", "finger_4", "thumbs_up")         # CREATE, correct answer D
    assert len(C["user1"]["quiz"]) == q + 1 and C["user1"]["quiz"][1]["answer"] == 3
    g("finger_1", "finger_1", "thumbs_up")                       # UPDATE only the correct answer
    assert C["user1"]["quiz"][1]["answer"] == 0

    g("swipe_down", "finger_3", "thumbs_up")                     # rename
    assert C["user1"]["title"] == "Computer Networks - User1"
    g("swipe_down", "finger_2", "thumbs_up", "thumbs_up")        # CREATE a lecture: user, then topic
    assert C["user3"]["title"] == "Computer Networks - User3"
    g("finger_3", "thumbs_up")                                   # DELETE it
    assert "user3" not in C

    g("swipe_down")                                              # leave: the new question is loaded
    assert s["stage"] == "slides" and s["title"] == C["user1"]["title"] and len(s["quiz"]) == q + 1
    print("editor ok")
