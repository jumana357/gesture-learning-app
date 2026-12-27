"""Day 4: gaze tracking (task 7) with MediaPipe Face Landmarker (Lab 7: facial landmarks -> gaze -> heatmap).

Lab 7 uses dlib for the landmarks. MediaPipe gives the same eye / face points AND the iris centres,
and it is already installed (dlib needs C++ and CMake on Windows).

How the gaze is found (all numbers come from the 478 face landmarks):
  rx, ry    where the iris is inside the eye (0..1, left->right and top->bottom)
  yaw,pitch where the nose is inside the face (head turned left/right, up/down)
A 9-point calibration (calibrate_gaze.py) fits   screen position = linear function of (rx, ry, yaw, pitch).
Without calibration only "is the student facing the screen?" works (no heatmap).

The module sends its own messages to the server about 8 times a second:
   {"type": "gaze", "found": bool, "on": bool, "x": 0..1 or None, "y": 0..1 or None}
The server draws the heatmap and shows "Please look at the screen" after 3 seconds away.

Gaze is switched on AUTOMATICALLY by swipe.py (rules in policy.py): only for a student on the slides and the quiz.
"""
import os, time, json, urllib.request
import numpy as np
import cv2
from pipeline import SlowModule
from common import send

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "face_landmarker.task")
URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
       "face_landmarker/float16/latest/face_landmarker.task")
CALIB_FILE = os.path.join(HERE, "gaze_calib.json")
MARGIN = 0.15          # a gaze point up to 15 % outside the screen still counts as "on the screen"
YAW_RANGE = (0.25, 0.75)   # nose position in the face: outside = head clearly turned away

# landmark numbers of the MediaPipe face mesh
R_EYE = dict(outer=33, inner=133, up=159, down=145, iris=468)     # the person's right eye (left in the picture)
L_EYE = dict(outer=263, inner=362, up=386, down=374, iris=473)
NOSE, CHEEK_L, CHEEK_R, FOREHEAD, CHIN = 1, 234, 454, 10, 152


def _safe_div(a, b):
    return a / b if abs(b) > 1e-6 else 0.5


def features(lm):
    """lm = the 478 landmarks of one face. Returns [rx, ry, yaw, pitch] or None."""
    if len(lm) < 478:
        return None
    rx, ry = [], []
    for e in (R_EYE, L_EYE):
        ix, iy = lm[e["iris"]].x, lm[e["iris"]].y
        # horizontal: from the picture-left corner to the picture-right corner of this eye
        left, right = sorted((lm[e["outer"]].x, lm[e["inner"]].x))
        rx.append(_safe_div(ix - left, right - left))
        ry.append(_safe_div(iy - lm[e["up"]].y, lm[e["down"]].y - lm[e["up"]].y))
    yaw = _safe_div(lm[NOSE].x - lm[CHEEK_L].x, lm[CHEEK_R].x - lm[CHEEK_L].x)
    pitch = _safe_div(lm[NOSE].y - lm[FOREHEAD].y, lm[CHIN].y - lm[FOREHEAD].y)
    return [float(np.mean(rx)), float(np.mean(ry)), float(yaw), float(pitch)]


def load_landmarker():
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    if not os.path.exists(MODEL):
        print("[GAZE] downloading the face landmark model (about 4 MB)...")
        urllib.request.urlretrieve(URL, MODEL)
    return mp, vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.IMAGE, num_faces=1))


def fit(feats, targets, ridge=1e-3):
    """Least squares:  [rx, ry, yaw, pitch, 1] -> (x, y).  Returns a 5 x 2 weight matrix."""
    A = np.hstack([np.array(feats, float), np.ones((len(feats), 1))])
    return np.linalg.solve(A.T @ A + ridge * np.eye(5), A.T @ np.array(targets, float))


def predict(W, f):
    return np.array(f + [1.0]) @ np.array(W)


class GazeModule(SlowModule):
    name = "gaze"
    every = 0.12

    def __init__(self, enabled=False):
        self.enabled = enabled
        self.mp = self.landmarker = None
        self.W = None
        self.smooth = None

    def is_loaded(self):
        return self.landmarker is not None

    def on_enable(self):
        self.smooth = None                      # do not smooth with a gaze point from before

    def _load(self):
        if os.path.exists(CALIB_FILE):
            self.W = json.load(open(CALIB_FILE))["W"]
        mp, landmarker = load_landmarker()
        self.mp, self.landmarker = mp, landmarker       # set last: is_loaded() is True only when everything is ready
        if self.W is not None:
            print("[GAZE] ready (calibrated)")
        else:
            print("[GAZE] ready - NOT calibrated: only 'looking at the screen' works. Run calibrate_gaze.py for the heatmap")

    def process(self, frame):
        if not self.ensure_loaded():
            return {}
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        res = self.landmarker.detect(img)
        out = {"t": time.time(), "found": False, "on": False, "x": None, "y": None, "calibrated": self.W is not None}
        f = features(res.face_landmarks[0]) if res.face_landmarks else None
        if f:
            out["found"] = True
            facing = YAW_RANGE[0] < f[2] < YAW_RANGE[1]
            out["on"] = facing
            if self.W is not None:
                p = predict(self.W, f)
                self.smooth = p if self.smooth is None else 0.6 * self.smooth + 0.4 * p       # calm the shaking
                x, y = float(self.smooth[0]), float(self.smooth[1])
                out.update(x=round(x, 3), y=round(y, 3))
                out["on"] = facing and -MARGIN <= x <= 1 + MARGIN and -MARGIN <= y <= 1 + MARGIN
        else:
            self.smooth = None
        send({"type": "gaze", "found": out["found"], "on": out["on"], "x": out["x"], "y": out["y"]}, quiet=True)
        return out


def draw_gaze(frame, res):
    if not res or time.time() - res.get("t", 0) > 1.0:
        return
    h, w = frame.shape[:2]
    if not res["found"]:
        txt, col = "GAZE: no face", (0, 0, 255)
    elif res["on"]:
        txt, col = "GAZE: on screen" + ("" if res["calibrated"] else " (not calibrated)"), (0, 255, 0)
    else:
        txt, col = "GAZE: AWAY", (0, 0, 255)
    cv2.putText(frame, txt, (w - 330, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    if res.get("x") is not None:                       # small map of the screen with the gaze point
        mx, my, mw, mh = w - 130, 40, 120, 75
        cv2.rectangle(frame, (mx, my), (mx + mw, my + mh), (255, 255, 255), 1)
        px = int(min(max(res["x"], 0), 1) * mw) + mx
        py = int(min(max(res["y"], 0), 1) * mh) + my
        cv2.circle(frame, (px, py), 5, col, -1)
