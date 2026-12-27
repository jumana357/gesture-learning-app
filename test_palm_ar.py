"""Self-test of the palm review (no camera, no Unity):  python test_palm_ar.py"""
import server

server.load_content()
server.handle({"type": "user", "user_id": "user4", "name": "User4", "via": "demo"})
q = server.CONTENT["default"]["quiz"]
server.state.update(stage="quiz", quiz=q, answers=[None] * len(q))
server.to_summary()
view = lambda: server.AR.view(server.state["quiz"], server.state["answers"], server.state["stage"] == "summary")
server.handle({"type": "ar", "palm": None, "image": "x"})
assert view()["active"] and not view()["open"]
server.handle({"type": "ar", "palm": [0.5, 0.6], "image": "x"})
v = view()
assert v["open"] and "Correct:" in v["body"], v
server.handle({"type": "gesture", "name": "swipe_up"})
assert server.state["stage"] == "summary"          # no restart while the palm is up
server.AR.seen -= 1                                 # hand lowered, then shown again
server.handle({"type": "ar", "palm": [0.5, 0.6], "image": "x"})
assert view()["title"] != v["title"]                # next explanation
server.handle({"type": "ar", "palm": None, "image": "x"})
server.AR.seen -= 5
server.handle({"type": "gesture", "name": "swipe_up"})
assert server.state["stage"] == "slides" and not view()["active"]
print("palm review ok")
