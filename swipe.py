import os, time, json, math, urllib.request, argparse, threading, socket, base64
import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
from onedollar import Recognizer, Template, Point   # our $1 recognizer
from common import send, PORT
from pipeline import SlowWorker, default_modules
from vision_modules import YoloPhoneModule, PoseWristModule, draw_box, draw_skeleton
from face_modules import FaceIdModule, EmotionModule, draw_face
from gaze_module import GazeModule, draw_gaze
import policy
from swipes import Segmenter, SwipeGate, straight_horizontal

MODEL = "hand_landmarker.task"
URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
       "hand_landmarker/float16/latest/hand_landmarker.task")
FILE = "templates.json"

# ---------- settings (tune these if needed) ----------
MIN_MOVE = 0.10    # smallest movement size (fraction of the screen)
MIN_SCORE = 0.80   # minimum match score (0..1)
# extra protection for the vertical swipe (it triggers big actions: quiz)
MIN_SCORE_DYN = 0.85   # up / down need a slightly better match than a normal swipe
MIN_MOVE_V = 0.18      # a vertical swipe must cross at least this much of the screen
HAND_SETTLE = 0.6      # seconds the hand must already be in view (raising your hand is NOT a swipe up)


HOLD = {"finger_2": 2.0, "finger_1": 2.0, "finger_3": 2.0, "finger_4": 2.0, "thumbs_up": 2.0, "fist": 2.0}   # seconds a pose must be held still
# thumbs_up (hold 2 s) = change user.   fist (hold 2 s) = show / hide the help screen.

# ---------- dynamic gestures (recognized by the $ recognizer from the fingertip PATH) ----------
#   template name  ->  key to record it
SHAPES = {"swipe": "s",      # horizontal line -> swipe_left / swipe_right (direction from the code)
          "swipe_v": "v"}    # vertical line   -> swipe_up / swipe_down    (direction from the code)
PALM_COOLDOWN = 2.0
TWO_HOLD = 2.0        # BOTH open palms held together (seconds) = open / close the system
POSE_LOCKOUT = 1.5    # after a swipe, ignore static poses for this long


def _d(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def static_pose(lm):
    """Return 'finger_1/2/3/4' (role + quiz answers A-D), 'thumbs_up' (change user), 'fist' (help) or None."""
    wrist = lm[0]
    ext = [_d(lm[t], wrist) > _d(lm[p], wrist) * 1.05
           for t, p in [(8, 6), (12, 10), (16, 14), (20, 18)]]   # index, middle, ring, pinky
    if ext[0] and ext[1] and not ext[2] and not ext[3]:
        return "finger_2"                                  # two fingers up (= answer B)
    if ext == [True, False, False, False]:
        return "finger_1"                                  # index only (= answer A)
    if ext == [True, True, True, False]:
        return "finger_3"                                  # index + middle + ring (= answer C)
    if all(ext):
        thumb_out = _d(lm[4], lm[17]) > _d(lm[3], lm[17]) * 1.1
        return None if thumb_out else "finger_4"           # an open hand is ignored; 4 fingers with the thumb folded = answer D
    if not any(ext):
        size = _d(lm[0], lm[9])
        up = (lm[2].y - lm[4].y) / size
        out = _d(lm[4], lm[5]) / size
        if out > 0.55 and up > 0.3:
            return "thumbs_up"
        return "fist"


WINDOW_TITLE = "Gestures (s/v = record swipe / vertical, q = quit)"
WINDOW_W, WINDOW_H = 480, 360     # size of the camera window on your screen (make smaller / bigger here)
CAMERA_INDEX = 0       # try 1 or 2 if you have several cameras (or a virtual one)


def open_camera():
    """Try several ways to open the webcam (Windows often needs DirectShow)."""
    backends = [("DirectShow", getattr(cv2, "CAP_DSHOW", 0)), ("MSMF", getattr(cv2, "CAP_MSMF", 0)), ("default", 0)]
    for index in [CAMERA_INDEX] + [i for i in range(4) if i != CAMERA_INDEX]:
        for name, api in backends:
            cap = cv2.VideoCapture(index, api) if api else cv2.VideoCapture(index)
            if cap.isOpened() and cap.read()[0]:
                print(f"Camera opened: index {index}, backend {name}")
                return cap
            cap.release()
    return None


def finger_flags(lm):
    """[index, middle, ring, pinky] -> True when the finger is stretched out."""
    wrist = lm[0]
    return [_d(lm[t], wrist) > _d(lm[p], wrist) * 1.05 for t, p in [(8, 6), (12, 10), (16, 14), (20, 18)]]


def four_up(lm):
    """True when index..pinky are all stretched out (used for the two-hands help gesture)."""
    wrist = lm[0]
    return all(_d(lm[t], wrist) > _d(lm[p], wrist) * 1.05 for t, p in [(8, 6), (12, 10), (16, 14), (20, 18)])


def swipe_direction(seg):
    """'swipe_left' / 'swipe_right' from where the hand went farthest (works for out-and-back too).
    Returns None if the movement is not clearly horizontal."""
    xs, ys = [p[1] for p in seg], [p[2] for p in seg]
    if max(xs) - min(xs) < MIN_MOVE or (max(xs) - min(xs)) < 1.5 * (max(ys) - min(ys)):
        return None
    far = max(xs, key=lambda x: abs(x - xs[0]))
    return "swipe_left" if far < xs[0] else "swipe_right"


def vertical_direction(seg):
    """'swipe_up' / 'swipe_down' from where the hand went farthest. None if not clearly vertical."""
    xs, ys = [p[1] for p in seg], [p[2] for p in seg]
    if max(ys) - min(ys) < MIN_MOVE_V or (max(ys) - min(ys)) < 1.5 * (max(xs) - min(xs)):
        return None
    far = max(ys, key=lambda y: abs(y - ys[0]))
    return "swipe_up" if far < ys[0] else "swipe_down"      # image y grows downward


def extent(seg):
    xs, ys = [p[1] for p in seg], [p[2] for p in seg]
    return max(max(xs) - min(xs), max(ys) - min(ys))


def valid(seg):
    return len(seg) >= 3 and extent(seg) >= MIN_MOVE     # 3: a fast swipe gives few frames at 12 fps


def to_points(seg):
    return [Point(p[1], p[2], 1) for p in seg]


def load_templates():
    return json.load(open(FILE)) if os.path.exists(FILE) else []


def build_recognizer(saved):
    temps = [Template(t["name"], [Point(x, y, 1) for x, y in t["pts"]]) for t in saved]
    return Recognizer(temps) if temps else None


def classify_path(recognizer, seg):
    """Same $1 swipe recognition as the hand, used for the PATH of a tracked object or of the wrist.
    Returns (gesture name or None, score, reason if rejected)."""
    if recognizer is None:
        return None, 0.0, "no templates"
    name, score = recognizer.recognize(to_points(seg))
    if not (name and score >= MIN_SCORE):
        if not straight_horizontal(seg):
            return None, score, "low match"
        name = "swipe"                      # $1 is weak on straight lines: the geometry decides
    if name in ("swipe", "swipe_v"):
        name = swipe_direction(seg) or vertical_direction(seg)
    if name is None:
        return None, score, "direction unclear"
    if name in ("swipe_up", "swipe_down") and score < MIN_SCORE_DYN:
        return None, score, f"up/down needs {MIN_SCORE_DYN}"
    return name, score, ""


SERVER_CONTEXT = "http://localhost:8000/context"
NO_SERVER = {"stage": "signin", "role": "", "q_open": False, "condition": "none", "server_up": False}
server_ctx = {"now": dict(NO_SERVER)}       # what the server shows now (read in the background)


def watch_server_context():
    """Ask the server twice a second what is on screen: the stage (sign-in / role / slides / quiz ...),
    the role (teacher / student), whether a quiz question is still unanswered, and the experiment condition.
    policy.py turns this into 'which camera models must run now'. The dict is replaced as a whole,
    so the main loop never sees half of an update."""
    while True:
        try:
            with urllib.request.urlopen(SERVER_CONTEXT, timeout=1) as r:
                server_ctx["now"] = dict(json.loads(r.read()), server_up=True)
        except Exception:
            server_ctx["now"] = dict(NO_SERVER)      # server not running: sign-in screen, hands stay on
        time.sleep(0.5)


ar_busy = threading.Lock()


def send_ar(picture, palm):
    """Send one frame for the Unity palm review, in the background so the camera never waits."""
    if not ar_busy.acquire(blocking=False):
        return                                  # the last frame is still on its way: skip this one

    def work():
        try:
            small = cv2.resize(picture, (640, int(640 * picture.shape[0] / picture.shape[1])))
            jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])[1]
            msg = {"type": "ar", "palm": palm, "image": base64.b64encode(jpg.tobytes()).decode()}
            with socket.create_connection(("127.0.0.1", PORT), timeout=1) as s:
                s.sendall((json.dumps(msg) + "\n").encode())
        except OSError:
            pass                                # server not running
        finally:
            ar_busy.release()

    threading.Thread(target=work, daemon=True).start()


def main():
    if not os.path.exists(MODEL):
        urllib.request.urlretrieve(URL, MODEL)
    detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.VIDEO, num_hands=2))

    saved = [t for t in load_templates() if t["name"] in SHAPES]       # dynamic templates only
    recognizer = build_recognizer(saved)
    ap = argparse.ArgumentParser()
    # The camera models (phone, skeleton, Face ID, emotion, gaze) now switch themselves on and off (policy.py).
    # The --no-... options FORBID a model completely (for example on a PC where YOLO is not installed).
    ap.add_argument("--no-yolo", action="store_true", help="never run phone tracking")
    ap.add_argument("--no-pose", action="store_true", help="never run skeleton (wrist) swipes")
    ap.add_argument("--no-face", action="store_true", help="never run Face ID sign-in")
    ap.add_argument("--no-gaze", action="store_true", help="never run gaze tracking")
    ap.add_argument("--no-emotion", action="store_true", help="never run emotion reading")
    # Developer mode = the OLD behaviour (models on from the start, keys o f g e k switch them). Not for the demo.
    ap.add_argument("--manual", action="store_true", help="developer only: no automatic switching, use the keys o f g e k")
    ap.add_argument("--yolo", action="store_true", help="--manual only: phone tracking ON at the start")
    ap.add_argument("--pose", action="store_true", help="--manual only: skeleton swipes ON at the start")
    ap.add_argument("--gaze", action="store_true", help="--manual only: gaze tracking ON at the start")
    args, _ = ap.parse_known_args()
    manual = args.manual
    veto = {n for n in policy.AUTO if getattr(args, "no_" + n)}
    holder = {"r": recognizer}                           # the classifier always uses the newest templates
    classify = lambda seg: classify_path(holder["r"], seg)
    # automatic mode: every heavy model starts OFF, policy.py switches it on when a screen needs it
    worker = SlowWorker(default_modules() + [YoloPhoneModule(Segmenter, classify, manual and not args.no_yolo),
                                             PoseWristModule(Segmenter, classify, manual and args.pose),
                                             FaceIdModule(manual and not args.no_face),
                                             EmotionModule(manual and not args.no_emotion),
                                             GazeModule(manual and args.gaze)]).start()
    policy_t = 0.0
    face_streak, face_id, face_sent, face_seen_t = 0, "", 0.0, None        # Face ID: the same person must be seen 3 times in a row
    seen_event, seen_rej = {"yolo": 0, "pose": 0}, {"yolo": 0, "pose": 0}
    seg_maker = Segmenter()
    gate = SwipeGate()
    armed, armed_at = None, 0
    last_gesture, label, label_time, info = 0, "", 0, ""
    palm_since, last_palm, pose_name = None, 0, None
    hand_since = None
    two_since, last_help = None, 0
    last_status, last_ar = 0, 0
    fps, frames, fps_t = 0.0, 0, time.time()

    threading.Thread(target=watch_server_context, daemon=True).start()
    cap = open_camera()
    if cap is None:
        print("ERROR: could not open any camera.")
        print("  1) Close Zoom / Teams / Chrome tabs / Camera app that may be using it")
        print("  2) Windows Settings > Privacy & security > Camera > allow desktop apps")
        print("  3) Try another camera index: change CAMERA_INDEX at the top of swipe.py")
        return
    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)        # resizable window (you can also drag its corner)
    cv2.resizeWindow(WINDOW_TITLE, WINDOW_W, WINDOW_H)
    start = time.time()
    if manual:
        print("MANUAL (developer) mode: o = phone | f = Face ID | g = gaze | e = emotion | k = skeleton swipes")
    else:
        print("AUTOMATIC mode: Face ID, gaze, phone check, emotion and skeleton swipes switch on only where the screen needs them (policy.py).")
    print("Developer keys:  s = record a SWIPE (left/right) | v = record a VERTICAL swipe (up/down) | q = quit")
    print("Press s / v, THEN do the movement once. It saves by itself.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        clean = frame.copy()                     # without drawings, for the Unity palm review
        now = time.time()
        ctx = server_ctx["now"]
        if not manual and now - policy_t > 0.25:           # which models does the open screen need? switch the others off
            policy_t = now
            for name, is_on in policy.apply(worker, ctx, veto):
                print(f"[AUTO] {name} {'ON ' if is_on else 'off'}  (screen: {ctx['stage']}, role: {ctx['role'] or '-'})")
                send({"type": "log", "event": "model_switch", "detail": f"{name} {'ON' if is_on else 'off'}",
                      "value": ",".join(m.name for m in worker.modules if m.enabled and m.name in policy.AUTO)}, quiet=True)
        worker.submit(frame)                   # give the newest frame to the background models
        snap = worker.snapshot()               # latest results of all background models
        snap["_on"] = {m.name: bool(getattr(m, "enabled", False)) for m in worker.modules}   # which camera features are ON (shown on the page)
        h, w = frame.shape[:2]
        # the hand tracker is the input device, so it is always on - except on the sign-in screen, where no gesture counts
        if manual or armed or policy.hands_needed(ctx):
            res = detector.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
                int((now - start) * 1000))
            hands = res.hand_landmarks or []
        else:
            hands = []

        # ---- result screen: camera picture + open palm position for the Unity AR ----
        if ctx["stage"] == "summary" and now - last_ar > 0.08:
            last_ar = now
            palm = None
            if len(hands) == 1 and four_up(hands[0]):
                palm = [round(sum(hands[0][i].x for i in (0, 5, 9, 13, 17)) / 5, 3),
                        round(sum(hands[0][i].y for i in (0, 5, 9, 13, 17)) / 5, 3)]
            send_ar(clean, palm)

        frames += 1
        if now - fps_t >= 1:
            fps, frames, fps_t = frames / (now - fps_t), 0, now
        seg = None
        if hands:
            hand_since = hand_since or now         # when did the hand appear?
        else:
            hand_since = None
        for hand in hands:                                   # draw every hand (index fingertip in red)
            for i, p in enumerate(hand):
                cv2.circle(frame, (int(p.x * w), int(p.y * h)), 4,
                           (0, 0, 255) if i == 8 else (0, 255, 0), -1)
        if len(hands) == 2:
            # ---- TWO hands: both open palms held together = open / close the system ----
            palm_since, pose_name = None, None
            seg_maker.moving, seg_maker.seg, seg_maker.prev = False, [], None
            if four_up(hands[0]) and four_up(hands[1]):
                two_since = two_since or now
                cv2.putText(frame, f"Two palms... {now - two_since:.1f}s", (10, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                if now - two_since >= TWO_HOLD and now - last_help > PALM_COOLDOWN:
                    last_help, two_since = now, None
                    label, label_time, last_gesture = "two_palms", now, now
                    print("Gesture: two_palms (open / close the system)")
                    gate.note("pose", "hand", now)
                    send({"type": "gesture", "name": "two_palms"})
            else:
                two_since = None
        elif len(hands) == 1:
            two_since = None
            lm = hands[0]
            seg = seg_maker.update(now, lm[8].x, lm[8].y)
            # ---- static poses held still: thumbs up / fingers ----
            pose = static_pose(lm)
            if pose and not seg_maker.moving and not armed and now - last_gesture > POSE_LOCKOUT:
                if pose != pose_name:
                    pose_name, palm_since = pose, now
                if now - palm_since >= HOLD[pose] and now - last_palm > PALM_COOLDOWN:
                    last_palm, palm_since, pose_name = now, None, None
                    label, label_time, last_gesture = pose, now, now
                    print("Gesture:", pose)
                    gate.note("pose", "hand", now)
                    send({"type": "gesture", "name": pose})
            else:
                palm_since, pose_name = None, None
        else:
            two_since = None
        if not hands and seg_maker.moving and now - seg_maker.prev[0] > 0.3:   # hand lost
            seg = seg_maker._finish(len(seg_maker.seg))


        if seg is not None:
            if armed:                                   # ---- recording a template
                if valid(seg) and len(seg) >= 5:
                    saved.append({"name": armed, "pts": [[p[1], p[2]] for p in seg]})
                    json.dump(saved, open(FILE, "w"))
                    recognizer = build_recognizer(saved)
                    holder["r"] = recognizer
                    info = f"Saved {armed} (#{sum(t['name'] == armed for t in saved)})"
                    print(info)
                    armed = None
                else:
                    info = "Movement too small - try again"
            elif recognizer and valid(seg):   # ---- recognizing
                name, score = recognizer.recognize(to_points(seg))
                info = f"best: {name} {score:.2f}"
                if not (name and score >= MIN_SCORE) and straight_horizontal(seg):
                    name, score_ok = "swipe", True                # clearly sideways: accept despite a low $1 score
                else:
                    score_ok = bool(name and score >= MIN_SCORE)
                if not score_ok:          # e.g. a circle: nothing happens (logged for the experiments)
                    send({"type": "log", "event": "gesture_rejected", "detail": "low match", "value": round(score, 2)}, quiet=True)
                if score_ok:
                    if name in ("swipe", "swipe_v"):
                        # $1 only says "this is a line"; the DIRECTION comes from the real movement,
                        # so a vertical swipe still works even if it was matched to the horizontal template.
                        name = swipe_direction(seg) or vertical_direction(seg)
                    why = ""
                    if name in ("swipe_up", "swipe_down") and (
                            score < MIN_SCORE_DYN or hand_since is None or now - hand_since < HAND_SETTLE):
                        why = f"ignored ({name}, score {score:.2f}: need {MIN_SCORE_DYN} / hand just appeared)"
                        name = None
                    if name is None:        # not clearly horizontal / vertical
                        info = why or "ignored (direction unclear)"
                        send({"type": "log", "event": "gesture_rejected", "detail": info, "value": round(score, 2)}, quiet=True)
                    elif (why := gate.check(name, "hand", seg[0][0], now)):
                        info = f"ignored ({name}: {why})"
                        send({"type": "log", "event": "swipe_ignored", "detail": f"{name}: {why}"}, quiet=True)
                    else:
                        label, label_time, last_gesture = f"{name} ({score:.2f})", now, now
                        print("Gesture:", label)
                        send({"type": "gesture", "name": name})

        # ---- swipes made with the tracked PHONE or the SKELETON wrist (same cooldown as the hand) ----
        for key, source in (("yolo", "object"), ("pose", "skeleton")):
            r = snap.get(key) or {}
            ev, rej = r.get("event"), r.get("rejected")
            if rej and rej["id"] != seen_rej[key]:
                seen_rej[key] = rej["id"]
                send({"type": "log", "event": "gesture_rejected", "detail": f"{source}: {rej['why']}",
                      "value": rej["score"]}, quiet=True)
            if ev and ev["id"] != seen_event[key]:
                seen_event[key] = ev["id"]
                if now - ev["t"] < 1.0 and not gate.check(ev["name"], source, ev["start"], now):
                    label, label_time, last_gesture = f"{ev['name']} [{source}] ({ev['score']:.2f})", now, now
                    print("Gesture:", label)
                    send({"type": "gesture", "name": ev["name"], "source": source})

        if armed and now - armed_at > 8:
            armed, info = None, "Recording cancelled (no movement)"

        # ---- tell the server: camera / light / hand / pose hold progress ----
        if now - last_status > 0.3:
            last_status = now
            send({"type": "status", "hand": bool(hands), "fps": round(fps, 1), "extra": snap,
                  "light": "Good" if frame.mean() > 60 else "Low",
                  "pose": "two_palms" if two_since else (pose_name or ""),
                  "hold": round(now - two_since, 2) if two_since else
                          (round(now - palm_since, 2) if palm_since and pose_name else 0)}, quiet=True)

        # ---- Face ID sign-in: same known face 3 times in a row -> sign in (the server ignores it once signed in) ----
        fr = snap.get("face") or {}
        if not worker.get("face").enabled:                 # Face ID is off (after sign-in): forget the old streak,
            face_streak, face_id, face_seen_t = 0, "", None    # so a person who left cannot sign in again from old readings
        if fr.get("t") and fr["t"] != face_seen_t:         # a NEW result from the face module
            face_seen_t = fr["t"]
            if fr.get("user_id"):
                face_streak = face_streak + 1 if fr["user_id"] == face_id else 1
                face_id = fr["user_id"]
            else:
                face_streak, face_id = 0, ""
        if face_streak >= 3 and fr.get("user_id") and now - face_sent > 5:
            face_sent = now
            print(f"Face ID: {fr['name']} ({fr['user_id']}) distance {fr['dist']}")
            send({"type": "user", "user_id": fr["user_id"], "name": fr["name"], "via": "face", "dist": fr["dist"]})
        if ctx["stage"] in ("signin", "role"):              # face box only until the user has signed in
            draw_face(frame, snap.get("face"), snap.get("emotion"))
        draw_gaze(frame, snap.get("gaze"))
        draw_box(frame, snap.get("yolo"))                 # box around the tracked phone
        draw_skeleton(frame, snap.get("pose"))            # skeleton + tracked wrist
        # ---- screen text ----
        if armed:
            cv2.putText(frame, f"RECORDING {armed}: do the movement now", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        elif now - label_time < 1.5:
            cv2.putText(frame, "Gesture: " + label, (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)
        if palm_since and pose_name:
            cv2.putText(frame, f"{pose_name.replace('_', ' ')}... {now - palm_since:.1f}s", (10, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        state = "MOVING" if seg_maker.moving else "still"
        cv2.putText(frame, f"{state} fps {fps:.0f} speed {seg_maker.v:.2f}  templates {len(saved)}  {info}",
                    (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        on = lambda n: "ON" if worker.get(n).enabled else "off"
        if manual:
            cv2.putText(frame, f"o: object {on('yolo')}    k: skeleton {on('pose')}", (10, h - 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            cv2.putText(frame, f"f: face ID {on('face')}   e: emotion {on('emotion')}   g: gaze {on('gaze')}", (10, h - 58),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        else:
            run = [n for n in policy.AUTO if worker.get(n).enabled]
            cv2.putText(frame, f"auto [{ctx['stage']}]: " + (", ".join(run) if run else "no extra models"), (10, h - 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        cv2.imshow(WINDOW_TITLE, frame)

        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if manual:                                         # developer mode only: the old keys (the real system uses no keys)
            for key, name in (("o", "yolo"), ("f", "face"), ("g", "gaze"), ("e", "emotion"), ("k", "pose")):
                if k == ord(key):
                    worker.set_enabled(name, not worker.get(name).enabled)
        for shape, key in SHAPES.items():
            if k == ord(key):
                armed, armed_at = shape, now
                info = ""

    worker.stop()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()