import socket, json, threading, time, os, sys, webbrowser, argparse, copy, subprocess, atexit
from urllib.parse import urlparse, parse_qs
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from common import HOST, PORT
from logger import EventLogger
import policy
import options
from fusion import Fusion
from palm_ar import PalmReview

LOGGER = EventLogger()      # experiment log (CSV files in the 'logs' folder)

WEB_PORT = 8000
HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "web")      # optional: gallery + pictures


def find(name):
    """slides.html can sit right next to server.py (or inside a web folder)."""
    p = os.path.join(HERE, name)
    return p if os.path.isfile(p) else os.path.join(WEB, name)
QUIZ_SECONDS = 30
THUMBS_GUARD = 6.0         # seconds after finishing in which thumbs-up does not change the user
RESTART_AFTER = 40       # seconds the final results stay, then everything starts over


ANSWER_POSE = {"finger_1": 0, "finger_2": 1, "finger_3": 2, "finger_4": 3}   # 1 finger = A, 2 = B, 3 = C, 4 = D


def S(title, *bullets, heading=None, tip=None):
    return {"title": title, "heading": heading or title, "bullets": list(bullets), "tip": tip}


def Q(q, options, answer, dist):      # dist = demo answer distribution (%)
    return {"q": q, "options": options, "answer": answer, "dist": dist}


# Content that depends on WHO signed in (Load Different Content based on Context)
CONTENT = {
    "default": {"title": "Computer Networks", "slides": [
        S("Welcome", "Computer Networks", "Swipe left to start"),
        S("Agenda", "Network layers", "IP and routing", "TCP and UDP", "Ports and applications", "Summary and quiz"),
        S("Network Layers", "Layer1: Physical", "Layer2: Data Link", "Layer3: Network", "Layer4: Transport",
          heading="Network layers"),
        S("Physical Layer", "Bits on the wire", "Cables, Wi-Fi, signals"),
        S("Data Link Layer", "Frames and MAC addresses", "Switches forward frames inside one network"),
        S("Network Layer: IP", "Every device has an IP address", "Packets travel hop by hop"),
        S("Routing", "Routers choose the path between networks", "Routing tables decide the next hop"),
        S("Transport Layer: TCP", "Reliable and ordered", "Slower: handshake and acknowledgements"),
        S("Transport Layer: UDP", "Fast, no guarantee", "Used for video calls and games"),
        S("Ports", "A port identifies the application", "Example: HTTP 80, HTTPS 443"),
        S("Application Layer", "HTTP, DNS, SMTP", "Talks directly to the user's software"),
        S("Summary (LAST)", "Physical & Data Link layers", "Network Layers routes packets",
          "Transport Layer deliver data", heading="Network layers",
          tip="Swipe up to start the quiz"),
    ], "quiz": [
        Q("Which layer routes packets?", ["Physical", "Network", "Data link", "Transport"], 1, [10, 70, 12, 8]),
        Q("Which protocol is reliable and ordered?", ["UDP", "ICMP", "TCP", "ARP"], 2, [20, 15, 55, 10]),
        Q("What identifies an application on a computer?", ["MAC address", "Port number", "IP address", "Cable"], 1, [8, 80, 7, 5]),
        Q("Switches forward frames using...", ["IP addresses", "Port numbers", "MAC addresses", "URLs"], 2, [30, 20, 40, 10]),
        Q("HTTP works at which layer?", ["Application", "Network", "Physical", "Transport"], 0, [62, 15, 13, 10]),
    ]},
    # keys = Face ID user IDs (photo names in faces/): user3, user2, user4, user1, user5. No own lecture -> "default"
    "user1": {"title": "Operating Systems - User1", "slides": [
        S("Welcome", "Operating Systems", "User1", "Swipe left to start"),
        S("What is an OS?", "Manages the hardware for programs", "Gives each program its own memory", "Examples: Windows, Linux, Android"),
        S("Processes & Threads", "A process is a running program", "Threads share the memory of their process", "The scheduler decides who runs next"),
        S("Memory Management", "Virtual memory hides the real RAM", "Paging splits memory into fixed blocks", "A page fault loads data from disk"),
        S("Summary (LAST)", "The OS shares CPU and memory fairly", tip="Swipe up to start the quiz"),
    ], "quiz": [
        Q("What decides which process runs next?", ["Compiler", "Scheduler", "Router", "Cache"], 1, [10, 68, 12, 10]),
        Q("Threads of one process share...", ["Memory", "Nothing", "The screen only", "The keyboard only"], 0, [58, 12, 18, 12]),
        Q("Paging splits memory into...", ["Files", "Packets", "Fixed-size blocks", "Threads"], 2, [15, 20, 55, 10]),
    ]},
    "user2": {"title": "Artificial Intelligence - User2", "slides": [
        S("Welcome", "Artificial Intelligence", "User2", "Swipe left to start"),
        S("What is AI?", "Machines doing tasks that need intelligence", "Examples: vision, speech, recommendations"),
        S("Machine Learning", "Learns patterns from data", "Supervised: labeled examples", "Unsupervised: finds groups by itself"),
        S("Computer Vision", "Understands images and video", "Hand tracking finds 21 landmarks", "Used in gesture control"),
        S("Summary (LAST)", "AI learns from data", tip="Swipe up to start the quiz"),
    ], "quiz": [
        Q("Supervised learning uses...", ["Unlabeled data", "Labeled data", "No data", "Only images"], 1, [12, 66, 10, 12]),
        Q("How many landmarks does MediaPipe find on a hand?", ["5", "10", "21", "50"], 2, [8, 14, 68, 10]),
        Q("Computer vision works mainly with...", ["Images and video", "Sound only", "Text only", "Cables"], 0, [74, 10, 8, 8]),
    ]},
}

lock = threading.RLock()      # RLock: handle() can call _handle() while holding it
state = {"user_id": "", "role": "", "gender": "", "theme": "teacher", "bt": "scanning", "stage": "signin", "pending": None, "user": None, "title": "", "slides": [], "index": 0,
         "gesture": "", "gesture_ts": 0.0, "help": False, "quiz": [], "q": 0, "phase": "q", "answers": [],
         "q_start": 0.0, "hand": False, "light": "-", "pose": "", "hold": 0.0, "status_ts": 0.0,
         "quiz_seconds": QUIZ_SECONDS, "summary_ts": 0.0, "restart_after": RESTART_AFTER,
         "fps": None, "extra": {}, "editor": None, "hint": None, "dropped": {}, "confusion": 0.0, "look": False, "away_s": 0.0, "gaze_n": 0, "phone": False, "signals": "", "finish_ask": False}
INITIAL = json.loads(json.dumps(state))      # a copy of the starting state


# ---------------- emotion + time + gaze -> adaptive hint (multimodal fusion) ----------------
# DeepFace has no "confused" emotion. Confused = fear + sad + surprise + angry together (percent / 100).
# That is only a proxy, so it never decides alone: see fusion.py (2 of 3 signals must agree).
CONFUSED = ("fear", "sad", "surprise", "angry")
FUSION = Fusion()
AR = PalmReview()         # palm explanations on the result screen (shown by Unity)


def confusion_of(emo):
    if not emo or not emo.get("found"):
        return None
    return round(sum(emo["scores"].get(k, 0) for k in CONFUSED) / 100.0, 2)


# ---------------- phone during the quiz (YOLO): pause the quiz + warning ----------------
PHONE_CLEAR = 1.5        # seconds without a phone before the quiz continues
_phone = {"seen": 0.0, "last": 0.0}


def update_phone(extra):
    """Called with the lock held for every status message. A student holds up a phone during the quiz ->
    the quiz pauses (timer stops, answers are ignored) and a warning covers the screen. The teacher is never stopped."""
    now = time.time()
    y = (extra or {}).get("yolo") or {}
    seen = bool(y.get("found")) and now - y.get("t", 0) < 1.0
    active = state["stage"] == "quiz" and state["role"] != "teacher"
    if seen:
        _phone["seen"] = now
    if (state["phone"] or state["finish_ask"]) and _phone["last"]:
        state["q_start"] += now - _phone["last"]           # timer is paused while the warning is shown
    _phone["last"] = now
    if not active:
        state["phone"] = False
    elif seen and not state["phone"]:
        state["phone"] = True
        print("   >>> PHONE DETECTED: quiz paused")
    elif state["phone"] and now - _phone["seen"] >= PHONE_CLEAR:
        state["phone"] = False
        print("   >>> phone gone: quiz continues")


def update_hint(extra):
    """Called with the lock held for every status message. Combines emotion, time on the question and gaze,
    and shows a hint when at least two agree on a quiz question that is not answered yet."""
    now = time.time()
    in_quiz = state["stage"] == "quiz" and state["role"] != "teacher" and bool(state["answers"])
    if not in_quiz:
        if state["stage"] != "summary":                 # keep the pace if the student swipes back from the result
            FUSION.reset()
        else:
            FUSION.last_tick = None                     # time on the result screen is not time on a question
        state.update(hint=None, confusion=0.0, signals="")
        return
    q, paused = state["q"], state["phone"] or state["finish_ask"]
    FUSION.tick(q, now, paused)
    for i, a in enumerate(state["answers"]):
        if a is not None:
            FUSION.answered(i)
    if state["hint"] and state["hint"]["q"] != q:
        state["hint"] = None
    if state["answers"][q] is not None or LOGGER.condition.lower() in policy.NON_ADAPTIVE:
        state.update(hint=None, confusion=0.0, signals="")
        return
    if paused:
        state["signals"] = ""
        return
    emo = (extra or {}).get("emotion") or {}
    FUSION.add_emotion(confusion_of(emo), emo.get("t"), now)
    r = FUSION.evaluate(now)
    state.update(confusion=r["emotion"], signals=r["active"])
    if r["show"] and not state["hint"]:
        quiz = state["quiz"][q]
        wrong = [i for i in range(len(quiz["options"])) if i != quiz["answer"]]
        drop = min(wrong, key=lambda i: quiz["dist"][i])    # the wrong answer that fewer students pick
        state["dropped"][str(q)] = drop                 # stays removed for the rest of this attempt
        state["hint"] = {"q": q, "drop": drop, "why": r["why"],
                         "text": "Take your time. Read the question again - one wrong answer is now greyed out."}
        print(f"   >>> HINT: {r['why']} -> option {'ABCD'[drop]} greyed out")


# ---------------- gaze: heatmap + "look at the screen" (task 7) ----------------
AWAY_AFTER = 3.0        # seconds of looking away (or no face) before the message appears
BACK_AFTER = 0.6        # seconds of looking at the screen before the message disappears
SCREEN_PX = (1440, 900)  # the heatmap size (the same as Lab 7)
POINTS = []             # gaze points of this session: (x_px, y_px)
QUIZ_POINTS = []        # only the current quiz attempt, for the heatmap on the result screen
_away_start, _on_start = None, None
_gaze_file = {"path": "", "f": None}


def gaze_reset():
    """New participant / condition: forget the old points (the CSV of the old session stays on disk)."""
    global _away_start, _on_start
    POINTS.clear()
    QUIZ_POINTS.clear()
    _away_start = _on_start = None
    state.update(look=False, away_s=0.0, gaze_n=0)
    if _gaze_file["f"]:
        _gaze_file["f"].close()
    _gaze_file.update(path="", f=None)


def _save_point(x, y):
    """One line  x, y, seconds, stage  in gaze/<same name as the log>.csv  (the format of Lab 7)."""
    if _gaze_file["path"] != LOGGER.path or _gaze_file["f"] is None:
        if _gaze_file["f"]:
            _gaze_file["f"].close()
        d = os.path.join(HERE, "gaze")
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, os.path.splitext(os.path.basename(LOGGER.path or "P0_none.csv"))[0] + ".csv")
        _gaze_file["f"] = open(p, "a", encoding="utf-8")
        if os.path.getsize(p) == 0:
            _gaze_file["f"].write("x,y,seconds,stage\n")
        _gaze_file["path"] = LOGGER.path
    _gaze_file["f"].write(f"{x},{y},{round(time.time() - LOGGER.t0, 2)},{state['stage']}\n")
    _gaze_file["f"].flush()


def update_gaze(msg):
    """Called with the lock held for every gaze message (about 8 per second)."""
    global _away_start, _on_start
    now = time.time()
    active = state["stage"] in ("slides", "quiz") and state["role"] != "teacher"
    on = bool(msg.get("on"))
    if state["stage"] == "quiz" and active and not (state["phone"] or state["finish_ask"]):
        FUSION.add_gaze(on, now)                                   # third signal of the confusion hint
    if not active:
        _away_start = _on_start = None
        state["look"] = False
        return
    if on:
        _away_start = _away_start if state["look"] else None
        _on_start = _on_start or now
        if state["look"] and now - _on_start >= BACK_AFTER:
            state["look"] = False
            _on_start = _away_start = None
        if msg.get("x") is not None:                               # calibrated: keep the point for the heatmap
            px, py = int(msg["x"] * SCREEN_PX[0]), int(msg["y"] * SCREEN_PX[1])
            if 0 <= px < SCREEN_PX[0] and 0 <= py < SCREEN_PX[1]:
                POINTS.append((px, py))
                if state["stage"] == "quiz":
                    QUIZ_POINTS.append((px, py))
                state["gaze_n"] = len(POINTS)
                _save_point(px, py)
    else:
        _on_start = None
        _away_start = _away_start or now
        if now - _away_start >= AWAY_AFTER:
            state["look"] = True
        state["away_s"] = round(now - _away_start, 1)


def reset_all():
    """REFRESH: forget the user and go back to the sign-in (Face ID) screen. Called with the lock held."""
    state.clear()
    state.update(json.loads(json.dumps(INITIAL)))
    print("   >>> REFRESH: back to the sign-in screen")
    LOGGER.log("reset", "back to sign-in")



# Lecture is chosen from the Face ID UserID (= photo name in faces/) (CONTENT keys). Role decides the screens (teacher: slides only, student: slides + quiz).
# Teacher: explains only (no quiz).  Student: slides + quiz.
# To give every user a different lecture again, set LECTURE = None.
LECTURE = None


def theme_for(role, gender):
    """Dashboard colour: teacher = green, male student = blue, female student = pink."""
    if role == "student":
        return "girl" if gender == "female" else "boy"
    return "teacher"


def next_question():
    state["phase"], state["q_start"] = "q", time.time()


def to_summary():
    AR.reset()
    state.update(stage="summary", summary_ts=time.time(), help=False, finish_ask=False)


def restart():
    """Quiz finished -> start over from the first slide (user stays signed in)."""
    state.update(stage="slides", index=0, q=0, phase="q", help=False, summary_ts=0.0)
    print("   >>> RESTART: back to slide 1")


# Dynamic gestures (drawn in the air, $ recognizer) -> the action they trigger
DYNAMIC_ALIAS = {"swipe_up": "open_quiz"}   # swipe up = open the quiz (students) / start over after the result


ROLE_POSE = {"finger_1": ("teacher", ""),          # 1 finger  = teacher
             "finger_2": ("student", "female"),    # 2 fingers = student (girl)
             "finger_3": ("student", "male")}      # 3 fingers = student (boy)


def lecture_for(user_id, name):
    if LECTURE:
        return CONTENT[LECTURE]
    return CONTENT.get(user_id) or CONTENT.get(name.lower()) or CONTENT["default"]


def build_deck(c, name, teacher):
    """The slides as shown to this user: welcome heading first, closing slide last."""
    shown = name[:1].upper() + name[1:]            # the name entered at login
    slides = [dict(sl, tip=None) for sl in c["slides"]]
    first = dict(slides[0], heading=f"Welcome, {shown}!")           # "Welcome, <n>!"
    first["bullets"] = [b for b in first["bullets"] if b not in options.USERS.values()]
    slides[0] = first
    # last slide after the lecture; only the student gets the "start the quiz" tip
    slides.append(S("Slides finished", "Get ready for your exam", heading="Slides finished!",
                    tip=None if teacher else "Swipe up to start the quiz"))
    return slides


def apply_user(msg):
    """Load the lecture for this user + role (called with the lock held)."""
    c = lecture_for(msg["user_id"], msg["name"])
    role, gender = msg.get("role", "teacher"), msg.get("gender", "")
    state.update(user_id=msg["user_id"], role=role, gender=gender, theme=theme_for(role, gender))
    state.update(bt="connected", stage="calibration", user=msg["name"], title=c["title"],
                 slides=build_deck(c, msg["name"], role == "teacher"), quiz=c["quiz"], index=0, q=0, phase="q",
                 help=False, answers=[None] * len(c["quiz"]))
    print(f"[LOGIN] {msg['name']} signed in as {role} -> loaded '{c['title']}'")


# ---------------- content file + gesture-driven editor (teacher only) ----------------
# Lectures live in content.json (created from the built-in CONTENT the first time).
# A teacher opens the editor with SWIPE UP on the slides, then everything is done with gestures:
#   swipe left / right = browse | 1 finger = open / edit | 2 = new | 3 = delete | 4 = duplicate
#   thumbs-up (2 s) = yes / add | swipe down = back / cancel | fist (2 s) = editor help
# Nothing is typed: new and replacement content is picked from the cards in options.py.
CONTENT_FILE = os.path.join(HERE, "content.json")
ITEM_NAME = {"slides": "slide", "quiz": "question"}


def auto_dist(n, ans):
    """Demo class-result percentages (SIMULATED, not real answers): right answer 60 %, the rest shared."""
    others = [i for i in range(n) if i != ans]
    base, extra = divmod(40, len(others))
    d = [0] * n
    d[ans] = 60
    for k, i in enumerate(others):
        d[i] = base + (1 if k < extra else 0)
    return d


def _check_content(data):
    if not isinstance(data, dict) or "default" not in data:
        raise ValueError("a 'default' lecture is required")
    for lid, c in data.items():
        if not isinstance(c["title"], str) or not c["slides"] or not c["quiz"]:
            raise ValueError(f"lecture '{lid}' needs a title, slides and questions")
        for sl in c["slides"]:
            if not isinstance(sl["title"], str) or not isinstance(sl["bullets"], list):
                raise ValueError(f"bad slide in '{lid}'")
            sl.setdefault("heading", sl["title"])
            sl.setdefault("tip", None)
        for q in c["quiz"]:
            if not isinstance(q["q"], str) or not 2 <= len(q["options"]) <= 4 or q["answer"] not in range(len(q["options"])):
                raise ValueError(f"bad question in '{lid}'")
            q.setdefault("dist", auto_dist(len(q["options"]), q["answer"]))


def save_content():
    tmp = CONTENT_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"lectures": CONTENT}, f, ensure_ascii=False, indent=2)
    os.replace(tmp, CONTENT_FILE)             # atomic: a crash can never leave half a file


def load_content():
    """Use content.json if it exists (create it from the built-in lectures the first time)."""
    if not os.path.isfile(CONTENT_FILE):
        save_content()
        print("[CONTENT] created content.json from the built-in lectures")
        return
    try:
        with open(CONTENT_FILE, encoding="utf-8") as f:
            data = json.load(f)["lectures"]
        _check_content(data)
    except Exception as err:
        os.replace(CONTENT_FILE, CONTENT_FILE + ".broken")
        print(f"[CONTENT] content.json is not valid ({err}). Saved as content.json.broken, using the built-in lectures.")
        return
    CONTENT.clear()
    CONTENT.update(data)
    print(f"[CONTENT] loaded {len(CONTENT)} lectures from content.json")


def _log_edit(what, action, lec=""):
    LOGGER.log("content_edit", f"{what} {action}", lec, state["user_id"], "editor")


def _persist(e):
    try:
        save_content()
        return True
    except OSError as err:
        e["error"] = f"Could not write content.json ({err}); the change is kept in memory only"
        return False


def ed_refresh():
    """Fill the parts of the editor state the page shows (lists, the current item)."""
    e = state["editor"]
    e["lectures"] = [{"id": k, "title": c["title"], "slides": len(c["slides"]), "quiz": len(c["quiz"])}
                     for k, c in CONTENT.items()]
    e["sel"] = max(0, min(e["sel"], len(e["lectures"]) - 1))
    c = CONTENT.get(e["lec"])
    e["lec_title"] = c["title"] if c else ""
    arr = c[e["kind"]] if (c and e["kind"]) else []
    e["items"] = [x["title"] if e["kind"] == "slides" else x["q"] for x in arr]
    e["item"] = max(0, min(e["item"], len(arr) - 1))
    e["current"] = copy.deepcopy(arr[e["item"]]) if arr else None


def editor_open():
    keys = list(CONTENT)
    uid = state["user_id"]
    state["editor"] = {"level": "confirm", "sel": keys.index(uid) if uid in keys else 0, "lec": "", "kind": "",
                       "item": 0, "choose": None, "choices": [], "pick": 0, "back": "", "error": "", "msg": "",
                       "help": False, "del_what": "", "del_id": None, "delete_label": "",
                       "lectures": [], "items": [], "current": None, "lec_title": ""}
    state.update(stage="editor", help=False)
    ed_refresh()
    print("   >>> EDITOR: waiting for the thumbs-up to open")


def _leave():
    """Back to the slides, showing the lecture as it is now (new slides appear at once)."""
    c = lecture_for(state["user_id"], state["user"])
    slides = build_deck(c, state["user"], state["role"] == "teacher")
    state.update(stage="slides", help=False, title=c["title"], slides=slides, quiz=c["quiz"],
                 index=min(state["index"], len(slides) - 1), q=0, answers=[None] * len(c["quiz"]))
    state["editor"] = None
    print("   >>> EDITOR closed")


def _by_topic(table, lecture_title):
    """All ready-made items, the ones matching this lecture's topic first."""
    first = sorted(table, key=lambda t: t not in lecture_title)
    return [item for topic in first for item in table[topic]]


def _cards(e, kind, mode):
    """The cards the teacher can pick from."""
    if kind == "user":                       # who is the new lecture for?
        me = state["user_id"]
        free = sorted((u for u in options.USERS if u not in CONTENT), key=lambda u: u != me)
        return [{"label": options.USERS[u], "uid": u} for u in free]
    if kind == "lecture":
        return [{"label": t, "topic": t} for t in options.TOPICS]
    if kind == "title":                      # rename
        owner = options.USERS.get(e["lec"])
        titles = [f"{t} - {owner}" if owner else t for t in options.TOPICS]
        return [{"label": t} for t in titles if t != CONTENT[e["lec"]]["title"]]
    c = CONTENT[e["lec"]]
    if kind == "slides":
        used = {sl["title"] for sl in c["slides"]}
        return [{"label": s[0], "bullets": list(s[1:])}
                for s in _by_topic(options.SLIDES, c["title"]) if s[0] not in used]
    used = {q["q"] for q in c["quiz"]}
    cards = [{"label": q, "options": list(o), "answer": a}
             for q, o, a in _by_topic(options.QUESTIONS, c["title"]) if q not in used]
    if mode == "edit":                       # first card: the question itself, to change only its correct answer
        now = c["quiz"][e["item"]]
        cards.insert(0, {"label": now["q"], "options": list(now["options"]), "answer": now["answer"], "current": True})
    return cards


def _open_choose(kind, mode, back, uid=""):
    e = state["editor"]
    cards = _cards(e, kind, mode)
    if not cards:
        e["error"] = ("Every user already has a lecture: delete one first" if kind == "user"
                      else "All ready-made items are already in this lecture")
        return
    e.update(choose={"type": kind, "mode": mode, "uid": uid}, choices=cards, pick=0, back=back, level="choose")


def editor_pick():
    """Thumbs-up on a card: create or update with it."""
    e = state["editor"]
    kind, mode, uid = (e["choose"][k] for k in ("type", "mode", "uid"))
    card = e["choices"][e["pick"]]
    if kind == "user":
        _open_choose("lecture", "new", e["back"], card["uid"])
        return
    if kind == "lecture":
        topic, name = card["topic"], options.USERS[uid]
        slide, (q, o, a) = options.SLIDES[topic][0], options.QUESTIONS[topic][0]
        CONTENT[uid] = {"title": f"{topic} - {name}",
                        "slides": [S("Welcome", topic, "Swipe left to start"), S(*slide)],
                        "quiz": [Q(q, list(o), a, auto_dist(len(o), a))]}
        e["sel"] = list(CONTENT).index(uid)
        _log_edit("lecture", "create", uid)
        msg = f"Lecture for {name} created"
    elif kind == "title":
        CONTENT[e["lec"]]["title"] = card["label"]
        _log_edit("lecture", "update", e["lec"])
        msg = "Lecture renamed"
    else:
        arr = CONTENT[e["lec"]][kind]
        if kind == "slides":
            item = S(card["label"], *card["bullets"])
        else:
            item = Q(card["label"], list(card["options"]), card["answer"],
                     auto_dist(len(card["options"]), card["answer"]))
        if mode == "new":
            arr.insert(e["item"] + 1, item)
            e["item"] += 1
        else:
            old = arr[e["item"]]
            if card.get("current") and card["answer"] == old["answer"]:
                e.update(msg="Nothing changed", level=e["back"])
                return
            arr[e["item"]] = item
        _log_edit(ITEM_NAME[kind], "create" if mode == "new" else "update", e["lec"])
        msg = f"{ITEM_NAME[kind].capitalize()} {'added' if mode == 'new' else 'updated'}"
    _persist(e)
    e.update(msg=msg, level=e["back"])


def editor_delete():
    e = state["editor"]
    if e["del_what"] == "lecture":
        gone = e["del_id"]
        del CONTENT[gone]
        if e["lec"] == gone:
            e["lec"] = ""
        _log_edit("lecture", "delete", gone)
        msg = "Lecture deleted"
    else:
        del CONTENT[e["lec"]][e["del_what"]][e["del_id"]]
        _log_edit(ITEM_NAME[e["del_what"]], "delete", e["lec"])
        msg = f"{ITEM_NAME[e['del_what']].capitalize()} deleted"
    _persist(e)
    e.update(msg=msg, level=e["back"])


def _duplicate(e):
    arr = CONTENT[e["lec"]][e["kind"]]
    copy_ = copy.deepcopy(arr[e["item"]])
    key, limit = ("title", 60) if e["kind"] == "slides" else ("q", 200)
    copy_[key] = (copy_[key] + " (copy)")[:limit]
    arr.insert(e["item"] + 1, copy_)
    e["item"] += 1
    _log_edit(ITEM_NAME[e["kind"]], "duplicate", e["lec"])
    if _persist(e):
        e["msg"] = f"Duplicated: replace the copy with 1 finger"


def editor_gesture(g):
    """Gestures while the stage is 'editor' (two palms is handled by the normal code: it closes the system)."""
    e = state["editor"]
    if g == "fist":                                     # editor help on / off
        e["help"] = not e["help"]
        return
    if e["help"]:
        return
    e["msg"], e["error"] = "", ""
    lv = e["level"]
    if lv == "confirm":
        if g == "thumbs_up":
            e["level"] = "lectures"
        elif g == "swipe_down":
            _leave()
            return
    elif lv == "lectures":
        n = len(e["lectures"])
        if g == "swipe_left":
            e["sel"] = min(e["sel"] + 1, n - 1)
        elif g == "swipe_right":
            e["sel"] = max(e["sel"] - 1, 0)
        elif g == "finger_1":
            e.update(lec=e["lectures"][e["sel"]]["id"], level="lecture", kind="", item=0)
        elif g == "finger_2":
            _open_choose("user", "new", "lectures")
        elif g == "finger_3":
            lid = e["lectures"][e["sel"]]["id"]
            if lid == "default":
                e["error"] = "The default lecture cannot be deleted"
            else:
                e.update(level="delete", del_what="lecture", del_id=lid, back="lectures", delete_label=CONTENT[lid]["title"])
        elif g == "swipe_down":
            _leave()
            return
    elif lv == "lecture":
        if g in ("finger_1", "finger_2"):
            e.update(kind="slides" if g == "finger_1" else "quiz", level="items", item=0)
        elif g == "finger_3":
            _open_choose("title", "rename", "lecture")
        elif g == "swipe_down":
            e.update(level="lectures", kind="")
    elif lv == "items":
        arr = CONTENT[e["lec"]][e["kind"]]
        what = ITEM_NAME[e["kind"]]
        if g == "swipe_left":
            e["item"] = min(e["item"] + 1, len(arr) - 1)
        elif g == "swipe_right":
            e["item"] = max(e["item"] - 1, 0)
        elif g == "finger_1":
            _open_choose(e["kind"], "edit", "items")
        elif g == "finger_2":
            _open_choose(e["kind"], "new", "items")
        elif g == "finger_3":
            if len(arr) <= 1:
                e["error"] = f"A lecture needs at least one {what}"
            else:
                label = arr[e["item"]]["title" if e["kind"] == "slides" else "q"]
                e.update(level="delete", del_what=e["kind"], del_id=e["item"], back="items", delete_label=label)
        elif g == "finger_4":
            _duplicate(e)
        elif g == "swipe_down":
            e["level"] = "lecture"
    elif lv == "choose":
        card = e["choices"][e["pick"]]
        if g == "swipe_left":
            e["pick"] = min(e["pick"] + 1, len(e["choices"]) - 1)
        elif g == "swipe_right":
            e["pick"] = max(e["pick"] - 1, 0)
        elif g in ANSWER_POSE and "options" in card:       # fingers change the correct answer A-D
            if ANSWER_POSE[g] < len(card["options"]):
                card["answer"] = ANSWER_POSE[g]
        elif g == "thumbs_up":
            editor_pick()
        elif g == "swipe_down":
            e.update(level=e["back"], msg="Cancelled: nothing was saved")
    elif lv == "delete":
        if g == "thumbs_up":
            editor_delete()
        elif g == "swipe_down":
            e.update(level=e["back"], msg="Not deleted")
    ed_refresh()


def _handle(msg):
    with lock:
        t = msg["type"]
        if t == "status":                               # camera / light / hand / pose progress
            state.update(hand=msg["hand"], light=msg["light"], pose=msg["pose"],
                         hold=msg["hold"], status_ts=time.time(),
                         fps=msg.get("fps"), extra=msg.get("extra") or {})
            update_hint(state["extra"])
            update_phone(state["extra"])
        elif t == "gaze":                               # from gaze_module.py (swipe.py --gaze)
            update_gaze(msg)
        elif t == "bt":                                 # Bluetooth is not used any more (sign-in = Face ID)
            return
        elif t == "user":                               # face recognised -> now pick the role by hand pose
            if msg.get("via") not in ("face", "demo"):
                return                                  # sign-in is by Face ID only (no Bluetooth)
            if msg.get("via") == "face" and (state["stage"] not in ("signin", "role")
                                             or (state["stage"] == "role" and state["pending"]
                                                 and state["pending"].get("user_id") == msg.get("user_id"))):
                return                                  # Face ID works on the sign-in and role screens only
            state.update(bt="connected", stage="role", user=msg["name"], pending=msg,
                         theme="teacher", help=False)
            print(f"[FACE] {msg['name']} recognised -> choose role (1 = teacher, 2 = girl student, 3 = boy student)")
        elif t == "gesture":
            g, st = msg["name"], state["stage"]
            g = DYNAMIC_ALIAS.get(g, g)                 # dynamic shapes act like the old static poses
            if state["user"] is None:
                print("[GESTURE] ignored - nobody is signed in")
                return
            state["gesture"], state["gesture_ts"] = g, time.time()
            print(f"[GESTURE] {g}  (stage: {st})")
            if st == "editor" and g != "two_palms":     # teacher editor: its own gesture meanings (fist = editor help)
                editor_gesture(g)
                return
            if g == "fist":                             # FIST (2 s) = show / hide the help screen (any screen)
                state["help"] = not state["help"]
                print("   >>> HELP", "SHOWN" if state["help"] else "HIDDEN")
                return
            if st == "quiz" and state["phone"] and g != "two_palms":   # phone warning: the quiz is paused
                print("   (ignored - put the phone away first)")
                return
            if state["help"]:                           # while help is open, ignore every other gesture
                print("   (ignored - help screen is open, hold a fist 2 s to close it)")
                return
            if st == "role":                            # role screen: only 1 / 2 / 3 fingers count
                if g in ROLE_POSE and state["pending"]:
                    role, gender = ROLE_POSE[g]
                    apply_user(dict(state["pending"], role=role, gender=gender))
                return
            n, nq = len(state["slides"]), len(state["quiz"])
            if st == "quiz" and state["finish_ask"] and g != "two_palms":     # "Finish the quiz?" is open
                if g == "thumbs_up":
                    to_summary()
                elif g in ("open_quiz", "swipe_right"):                       # swipe up / right = keep working
                    state["finish_ask"] = False
                return
            if st == "summary" and g == "thumbs_up" and time.time() - state["summary_ts"] < THUMBS_GUARD:
                return                                  # the same thumbs-up that finished the quiz, still held
            if g == "two_palms":                        # both open palms: open / close the system
                if st == "calibration":
                    state["stage"] = "slides"
                    print("   >>> SYSTEM OPENED")
                else:
                    state.update(stage="calibration", index=0, q=0, phase="q", help=False, finish_ask=False,
                                 answers=[None] * nq, summary_ts=0.0, editor=None)
                    print("   >>> SYSTEM CLOSED")
            elif g == "thumbs_up" and st in ("slides", "calibration", "summary"):   # THUMBS UP (2 s) = change user / role
                state.update(stage="role", theme="teacher", help=False, index=0, q=0, phase="q", summary_ts=0.0)
                print("   >>> CHANGE USER: back to the role screen (1 = teacher, 2 = girl, 3 = boy)")
            elif st == "slides":
                if g == "swipe_left":
                    state["index"] = min(state["index"] + 1, n - 1)
                elif g == "swipe_right":
                    state["index"] = max(state["index"] - 1, 0)
                elif g == "open_quiz" and state["role"] != "teacher":   # swipe up opens the quiz from ANY slide (students only)
                    state.update(stage="quiz", q=0, answers=[None] * nq, finish_ask=False, dropped={})
                    QUIZ_POINTS.clear()      # fresh attempt
                    next_question()
                elif g == "open_quiz" and state["role"] == "teacher":   # swipe up = open the content editor (teachers only)
                    editor_open()
            elif st == "quiz":
                if g in ANSWER_POSE:                    # raised fingers: 1=A 2=B 3=C 4=D
                    k, i = ANSWER_POSE[g], state["q"]
                    if k == state["dropped"].get(str(i)):
                        print("   (ignored - answer", "ABCD"[k], "was removed)")
                    elif state["answers"][i] != k and k < len(state["quiz"][i]["options"]):
                        state["answers"][i] = k         # can be changed until the quiz is finished
                        right = k == state["quiz"][i]["answer"]
                        print("   >>> ANSWER", "ABCD"[k], "correct" if right else "wrong")
                elif g == "swipe_left":                 # next question (after the last one: the result)
                    if state["q"] + 1 >= nq:
                        state["finish_ask"] = True
                    else:
                        state["q"] += 1
                        next_question()
                elif g == "swipe_right":
                    if state["q"] > 0:
                        state["q"] -= 1
                elif g == "swipe_down":                 # finish the quiz: ask first
                    state["finish_ask"] = True
            elif st == "summary":
                if g == "open_quiz" and not AR.palm_visible():   # swipe up = start over (not while reading with the palm)
                    restart()


# ---------------- experiment logging ----------------
_last_metrics = 0.0


def snap():
    """The parts of the state that a gesture can change (to see whether a gesture had an effect)."""
    return (state["stage"], state["index"], state["q"], tuple(state["answers"] or []), state["help"], state["role"],
            json.dumps(state.get("editor"), sort_keys=True), bool(state["hint"]), bool(state["look"]), bool(state["phone"]),
            state["finish_ask"])


def update_ar(msg):
    """A camera frame from swipe.py while the result screen is open."""
    with lock:
        if state["stage"] != "summary":
            return
        if AR.update(msg):
            LOGGER.log("ar_explanation", f"item {AR.index + 1}", "", state["user_id"], state["stage"])
        if AR.palm_visible():
            state["summary_ts"] = time.time()           # do not restart while the student is reading


def handle(msg):
    """Run the message, then write to the log what changed."""
    global _last_metrics
    if msg.get("type") == "ar":
        update_ar(msg)
        return
    with lock:
        before, who_before, signals_before = snap(), state["user"], state["signals"]
        _handle(msg)
        after = snap()
        t, uid, stage = msg.get("type"), state["user_id"], state["stage"]
        if t == "gesture" and state["user"] is not None:
            kind = "gesture_" + msg["source"] if msg.get("source") else "gesture"       # gesture_object / gesture_skeleton
            LOGGER.log(kind, msg.get("name", ""), "effect" if after != before else "no_effect", uid, stage)
        elif t == "log":                                   # e.g. gesture_rejected from swipe.py
            LOGGER.log(msg.get("event", "note"), msg.get("detail", ""), msg.get("value", ""), uid, stage)
        elif t == "user" and (msg.get("via") != "face" or before[0] != after[0] or state["user"] != who_before):     # ignore repeated Face ID messages
            LOGGER.log("user_recognised", msg.get("name", ""), msg.get("via", "face"), msg.get("user_id", ""), stage)
        elif t == "status" and time.time() - _last_metrics >= 2.0:     # fps + background models, every 2 s
            _last_metrics = time.time()
            LOGGER.log("metrics", json.dumps(state["extra"]), msg.get("fps", ""), uid, stage)
        if before[0] != after[0]:
            LOGGER.log("stage_change", f"{before[0]}->{after[0]}", "", uid, stage)
        if before[1] != after[1]:
            LOGGER.log("slide_change", f"{before[1] + 1}->{after[1] + 1}", "", uid, stage)
        if before[2] != after[2] and after[0] == "quiz":
            LOGGER.log("question_change", f"Q{before[2] + 1}->Q{after[2] + 1}", "", uid, stage)
        if before[7] != after[7]:                           # adaptive hint appeared / disappeared
            LOGGER.log("hint_shown" if after[7] else "hint_hidden", f"Q{state['q'] + 1}",
                       state["hint"]["why"] if after[7] else "", uid, stage)
        if state["signals"] != signals_before:              # which signals agree (for the analysis)
            LOGGER.log("confusion_signals", f"Q{state['q'] + 1}", state["signals"] or "none", uid, stage)
        if before[8] != after[8]:                           # "look at the screen" appeared / disappeared
            LOGGER.log("gaze_away_shown" if after[8] else "gaze_away_hidden", f"Q{state['q'] + 1}" if stage == "quiz" else "",
                       state["away_s"], uid, stage)
        if before[9] != after[9]:                           # phone warning appeared / disappeared (quiz paused)
            LOGGER.log("phone_warning_shown" if after[9] else "phone_warning_hidden", f"Q{state['q'] + 1}", "", uid, stage)
        if before[10] != after[10]:                         # "Finish the quiz?" opened / closed
            LOGGER.log("finish_prompt_shown" if after[10] else "finish_prompt_hidden", f"Q{state['q'] + 1}", "", uid, stage)
        if before[4] != after[4]:
            LOGGER.log("help_toggle", "shown" if after[4] else "hidden", "", uid, stage)
        if len(before[3]) == len(after[3]):
            for i, (x, y) in enumerate(zip(before[3], after[3])):
                if x != y and y is not None:               # a new answer
                    right = y == state["quiz"][i]["answer"]
                    LOGGER.log("answer" if x is None else "answer_change", f"Q{i + 1}:{'ABCD'[y]}",
                               "correct" if right else "wrong", uid, stage)
                    if x is None:                          # answer time = time to the FIRST answer
                        LOGGER.log("answer_time", f"Q{i + 1}", round(time.time() - state["q_start"], 2), uid, stage)


def client_thread(conn):
    with conn, conn.makefile("r") as f:
        for line in f:
            try:
                handle(json.loads(line))
            except (ValueError, KeyError):
                print("bad message:", line.strip())


def socket_server():
    soc = socket.socket()
    if os.name != "nt":      # on Windows SO_REUSEADDR lets TWO servers share one port (the OLD one keeps answering)
        soc.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    soc.bind((HOST, PORT))
    soc.listen(5)
    print(f"Socket server listening on {HOST}:{PORT}")
    while True:
        conn, _ = soc.accept()
        threading.Thread(target=client_thread, args=(conn,), daemon=True).start()


# ---------------- the Unity AR app: opens with the server, used on the result screen ----------------
AR_APP = os.path.join(HERE, "ARApp", "ARReview.exe")


def ar_app_watcher():
    """Opens the app with the server and leaves the window alone. Reopens it for the results if it was closed."""
    app, was_summary = None, False
    while True:
        summary = state["stage"] == "summary"
        if app is None or (summary and not was_summary and app.poll() is not None):
            try:
                app = subprocess.Popen([AR_APP, "-screen-fullscreen", "0", "-screen-width", "640",
                                        "-screen-height", "480"], cwd=os.path.dirname(AR_APP))
                atexit.register(app.terminate)            # close it together with the server
                print("   >>> AR app opened")
            except OSError as err:
                print("   >>> could not open the AR app:", err)
                return
        was_summary = summary
        time.sleep(0.3)


class Server(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"      # same reason as above


def port_busy(port):
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("localhost", port)) == 0


class Web(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path.startswith("/state"):
            with lock:
                now = time.time()
                if state["stage"] == "summary" and now - state["summary_ts"] >= RESTART_AFTER:
                    LOGGER.log("auto_restart", "results screen timed out", "", state["user_id"], state["stage"])
                    restart()
                data = dict(state, now=now, restart_in=(max(0, RESTART_AFTER - (now - state["summary_ts"])) if state["stage"] == "summary" else 0), gesture_age=now - state["gesture_ts"],
                            status_age=now - state["status_ts"],
                            participant=LOGGER.participant, condition=LOGGER.condition)
            body, kind = json.dumps(data).encode(), "application/json"
        elif self.path.startswith("/ar.json"):           # Unity: camera picture + explanation for the open palm
            with lock:
                data = AR.view(state["quiz"], state["answers"], state["stage"] == "summary")
            body, kind = json.dumps(data).encode(), "application/json"
        elif self.path.startswith("/context"):           # tiny summary for swipe.py: which camera models are needed now? (see policy.py)
            with lock:
                a = state["answers"]
                q_open = bool(state["stage"] == "quiz" and a and a[state["q"]] is None)
                body, kind = json.dumps({"stage": state["stage"], "role": state["role"], "q_open": q_open,
                                         "condition": LOGGER.condition}).encode(), "application/json"
        elif self.path.startswith("/api/content"):        # the lectures (for checking content.json)
            with lock:
                body, kind = json.dumps(CONTENT, ensure_ascii=False).encode("utf-8"), "application/json"
        elif self.path.startswith("/session"):           # /session?participant=P1&condition=adaptive  -> new log file
            q = parse_qs(urlparse(self.path).query)
            LOGGER.set_session(q.get("participant", ["P0"])[0], q.get("condition", ["none"])[0])
            with lock:
                gaze_reset()
            body, kind = f"session: {LOGGER.participant} / {LOGGER.condition}\nlog file: {LOGGER.path}".encode(), "text/plain"
        elif self.path.startswith("/quizmap.png"):       # the heatmap shown on the result screen
            import cv2
            from heatmap_tools import make_heatmap, quiz_background
            with lock:
                pts = list(QUIZ_POINTS)
            body, kind = cv2.imencode(".png", make_heatmap(pts, SCREEN_PX, quiz_background(SCREEN_PX)))[1].tobytes(), "image/png"
        elif self.path.startswith("/heatmap"):           # the gaze heatmap of this session (open it after the experiment)
            import cv2
            from heatmap_tools import make_heatmap
            bgf = find("heatmap_bg.png")                  # optional: a screenshot of your slides
            bg = cv2.imread(bgf) if os.path.isfile(bgf) else None
            with lock:
                pts = list(POINTS)
            body, kind = cv2.imencode(".png", make_heatmap(pts, SCREEN_PX, bg))[1].tobytes(), "image/png"
        elif self.path.startswith("/mark"):              # /mark?name=task1_start  -> a marker row (to time tasks)
            q = parse_qs(urlparse(self.path).query)
            with lock:
                LOGGER.log("mark", q.get("name", [""])[0], "", state["user_id"], state["stage"])
            body, kind = b"marked", "text/plain"
        elif self.path.startswith("/reset"):             # REFRESH (press R on the screen, or open /reset)
            with lock:
                reset_all()
            body, kind = b"reset", "text/plain"
        elif self.path.startswith("/screens/"):          # the numbered Figma pictures
            f = os.path.join(WEB, "screens", os.path.basename(self.path))
            if not os.path.isfile(f):
                self.send_error(404)
                return
            body, kind = open(f, "rb").read(), "image/png"
        elif self.path.startswith("/screens"):           # gallery: all screens in order
            if not os.path.isfile(find("gallery.html")):
                self.send_error(404)
                return
            body = open(find("gallery.html"), "rb").read()
            kind = "text/html; charset=utf-8"
        else:
            body = open(find("slides.html"), "rb").read()
            kind = "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    if not os.path.isfile(find("slides.html")):
        sys.exit(f"Missing slides.html - put it right next to server.py ({HERE})")
    if port_busy(WEB_PORT) or port_busy(PORT):
        sys.exit("\nAN OLD server.py IS STILL RUNNING (port %d / %d is busy).\n"
                 "Close it first: press Ctrl+C in its terminal, or run:  taskkill /F /IM python.exe\n"
                 "Then start server.py again." % (WEB_PORT, PORT))
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="sign in as User1 without the camera (test)")
    ap.add_argument("--participant", default="P0", help="participant id for the log, e.g. P1")
    ap.add_argument("--condition", default="none", help="experiment condition for the log, e.g. adaptive / static")
    args = ap.parse_args()
    load_content()
    LOGGER.set_session(args.participant, args.condition)
    threading.Thread(target=socket_server, daemon=True).start()
    threading.Thread(target=ar_app_watcher, daemon=True).start()
    if args.demo:      # test without the camera: sign in as User1 automatically
        handle({"type": "user", "user_id": "user1", "name": "User1", "via": "demo"})
    web = Server(("localhost", WEB_PORT), Web)
    url = f"http://localhost:{WEB_PORT}"
    print(f"Slides screen: {url}   (Ctrl+C to stop)")
    webbrowser.open(url)
    try:
        web.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped")