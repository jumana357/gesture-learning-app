"""Day 2: object tracking (YOLO), skeleton tracking (body pose).

Both trackers do the same trick as the hand:
    follow something  ->  keep the PATH of its centre  ->  recognise a swipe in that path
    with the SAME $1 recognizer and the SAME swipe templates that the hand uses.

  YoloPhoneModule  follows a mobile phone.        Moving the phone left / right = swipe.
  PoseWristModule  follows the raised wrist of the body skeleton.   Moving the arm = swipe.

Both start SWITCHED OFF and are switched on AUTOMATICALLY by swipe.py (rules in policy.py):
the phone detector during a student's quiz and teacher slides, the skeleton only on teacher slides.
"""
import os, time, urllib.request
import numpy as np
import cv2
from pipeline import SlowModule

YOLO_MODEL = "yolov8n.pt"     # smallest YOLO model (downloaded automatically the first time)
PHONE_CLASS = 67              # 'cell phone' is class 67 in the COCO list that this model knows
POSE_MODEL = "pose_landmarker_lite.task"
POSE_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task")

MIN_POINTS = 3      # these trackers run slower than the hand tracker, so a swipe has fewer points
MIN_MOVE = 0.10     # smallest movement (fraction of the screen)


def _extent(seg):
    xs, ys = [p[1] for p in seg], [p[2] for p in seg]
    return max(max(xs) - min(xs), max(ys) - min(ys))


class PathSwipes:
    """Turns a stream of (x, y) positions into swipe events (same logic as for the hand)."""

    def __init__(self, segmenter_cls, classify):
        self.segmenter_cls, self.classify = segmenter_cls, classify
        self.seg_maker = segmenter_cls()
        self.last_seen = 0.0
        self.event_id, self.event = 0, None            # last accepted swipe
        self.rej_id, self.rejected = 0, None           # last rejected movement (waving, too weak...)

    def reset(self):
        self.seg_maker = self.segmenter_cls()

    def update(self, now, x, y):
        self.last_seen = now
        self._check(now, self.seg_maker.update(now, x, y))

    def lost(self, now):
        """The followed thing disappeared: finish a movement that was in progress."""
        sm = self.seg_maker
        if sm.moving and now - self.last_seen > 0.3:
            self._check(now, sm._finish(len(sm.seg)))
        elif not sm.moving and now - self.last_seen > 1.0:
            sm.prev = None                              # forget the old position

    def _check(self, now, seg):
        if seg is None or len(seg) < MIN_POINTS or _extent(seg) < MIN_MOVE:
            return
        name, score, why = self.classify(seg)
        if name:
            self.event_id += 1
            self.event = {"id": self.event_id, "name": name, "score": round(float(score), 2), "t": now, "start": seg[0][0]}
        else:
            self.rej_id += 1
            self.rejected = {"id": self.rej_id, "why": why, "score": round(float(score), 2), "t": now}


# ---------------------------------------------------------------------------
# 1) YOLO: detect and TRACK a phone
# ---------------------------------------------------------------------------
class YoloPhoneModule(SlowModule):
    name = "yolo"
    every = 0.05

    INSTALL_HINT = "\n       Did you run:  pip install ultralytics lapx ?"

    def __init__(self, segmenter_cls, classify, enabled=False):
        self.enabled = enabled
        self.model = None
        self.path = PathSwipes(segmenter_cls, classify)
        self.last_id = None

    def is_loaded(self):
        return self.model is not None

    def _load(self):
        print("[YOLO] loading the model (the first time it downloads about 6 MB)...")
        from ultralytics import YOLO
        model = YOLO(YOLO_MODEL)
        model.predict(np.zeros((416, 416, 3), np.uint8), imgsz=416, verbose=False)     # first run builds the engine: do it now
        self.model = model
        print("[YOLO] ready")

    def on_enable(self):
        self.path.reset()                       # forget the old track: a movement from before is not a swipe
        self.last_id = None

    def process(self, frame):
        if not self.ensure_loaded():
            return {}
        now = time.time()
        h, w = frame.shape[:2]
        r = self.model.track(frame, persist=True, classes=[PHONE_CLASS], conf=0.3,
                             imgsz=416, verbose=False)[0]
        out = {"t": now, "found": False}
        if r.boxes is not None and len(r.boxes) > 0:
            confs = r.boxes.conf.tolist()
            i = max(range(len(confs)), key=confs.__getitem__)          # the most certain phone
            x1, y1, x2, y2 = r.boxes.xyxy[i].tolist()
            tid = int(r.boxes.id.tolist()[i]) if r.boxes.id is not None else -1
            if tid != self.last_id:                                      # a different object: start fresh
                self.path.reset()
                self.last_id = tid
            cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
            self.path.update(now, cx, cy)
            out.update(found=True, id=tid, conf=round(confs[i], 2), label="phone",
                       box=[round(x1 / w, 3), round(y1 / h, 3), round(x2 / w, 3), round(y2 / h, 3)])
        else:
            self.path.lost(now)
        out["event"], out["rejected"] = self.path.event, self.path.rejected
        return out


# ---------------------------------------------------------------------------
# 2) Body pose: follow the wrist of the SKELETON
# ---------------------------------------------------------------------------
class PoseWristModule(SlowModule):
    name = "pose"
    every = 0.05
    JOINTS = [11, 12, 13, 14, 15, 16]      # left/right shoulder, elbow, wrist

    def __init__(self, segmenter_cls, classify, enabled=False):
        self.enabled = enabled
        self.landmarker = None
        self.path = PathSwipes(segmenter_cls, classify)

    def is_loaded(self):
        return self.landmarker is not None

    def on_enable(self):
        self.path.reset()

    def _load(self):
        import mediapipe as mp
        from mediapipe.tasks.python import vision, BaseOptions
        if not os.path.exists(POSE_MODEL):
            print("[POSE] downloading the pose model (a few MB)...")
            urllib.request.urlretrieve(POSE_URL, POSE_MODEL)
        self.mp = mp
        self.landmarker = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=POSE_MODEL),
            running_mode=vision.RunningMode.IMAGE, num_poses=1))
        print("[POSE] ready")

    def process(self, frame):
        if not self.ensure_loaded():
            return {}
        now = time.time()
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        res = self.landmarker.detect(img)
        out = {"t": now, "found": False}
        if res.pose_landmarks:
            lm = res.pose_landmarks[0]
            wrists = [lm[i] for i in (15, 16) if getattr(lm[i], "visibility", 1.0) > 0.5]
            if wrists:
                wr = min(wrists, key=lambda p: p.y)                      # the raised wrist (works for left-handers too)
                self.path.update(now, wr.x, wr.y)
                out.update(found=True, wrist=[round(wr.x, 3), round(wr.y, 3)],
                           joints=[[round(lm[i].x, 3), round(lm[i].y, 3)] for i in self.JOINTS])
        if not out["found"]:
            self.path.lost(now)
        out["event"], out["rejected"] = self.path.event, self.path.rejected
        return out


# ---------------------------------------------------------------------------
# Drawing (runs in the swipe loop, cheap)
# ---------------------------------------------------------------------------
def _fresh(res, age=0.7):
    return bool(res) and res.get("found") and time.time() - res.get("t", 0) < age


def draw_box(frame, res):
    """Box and label around the tracked phone."""
    if not _fresh(res):
        return
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(res["box"][0] * w), int(res["box"][1] * h), int(res["box"][2] * w), int(res["box"][3] * h)]
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), 2)
    cv2.putText(frame, f"{res.get('label', 'object')} #{res.get('id', -1)}  {res.get('conf', 0):.2f}",
                (x1, min(h - 5, y2 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1)


def draw_skeleton(frame, res):
    """Draw shoulders, elbows and wrists, and the tracked wrist as a big circle."""
    if not _fresh(res):
        return
    h, w = frame.shape[:2]
    j = [(int(x * w), int(y * h)) for x, y in res["joints"]]       # ls, rs, le, re, lw, rw
    for a, b in [(0, 1), (0, 2), (2, 4), (1, 3), (3, 5)]:
        cv2.line(frame, j[a], j[b], (255, 0, 255), 2)
    for p in j:
        cv2.circle(frame, p, 4, (255, 0, 255), -1)
    cv2.circle(frame, (int(res["wrist"][0] * w), int(res["wrist"][1] * h)), 12, (0, 255, 255), 2)
