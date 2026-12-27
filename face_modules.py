"""Day 3: Face ID sign-in (task 5) and emotion reading (task 6), with DeepFace (Lab 6 / Lab 7).

Both are SlowModules (see pipeline.py), so they run in their own thread and never slow the swipes.

  FaceIdModule   compares the face in the camera with the photos in the  faces/  folder.
                 faces/user3.jpg  faces/user2.jpg  faces/user4.jpg  faces/user1.jpg  faces/user5.jpg
                 (the file name = the user_id used in server.py CONTENT).
  EmotionModule  reads the emotion of the face (angry, fear, sad, surprise, happy, neutral...).

Both start OFF and are switched on AUTOMATICALLY by swipe.py (rules in policy.py):
  Face ID  only on the sign-in and role screens (that is the only place a face is accepted),
  emotion  only while a student's quiz question is still unanswered.
Start with  python swipe.py --no-face / --no-emotion  to forbid one completely.

Install once:   pip install deepface tf-keras
"""
import os, glob, time
import numpy as np
import cv2
from pipeline import SlowModule
import options

HERE = os.path.dirname(os.path.abspath(__file__))
FACES_DIR = os.path.join(HERE, "faces")
MODEL = "SFace"            # small face-recognition model (about 37 MB)
DETECTOR = "opencv"        # fast face finder (Haar cascade, the same one as in Lab 6)
THRESHOLD = 0.55           # cosine distance: smaller = more similar. Above this = "unknown"
NAMES = options.USERS      # file name in faces/  ->  name shown on the screen


def _norm_box(area, w, h):
    return [round(area["x"] / w, 3), round(area["y"] / h, 3),
            round((area["x"] + area["w"]) / w, 3), round((area["y"] + area["h"]) / h, 3)]


def _biggest(faces):
    return max(faces, key=lambda f: f["facial_area"]["w"] * f["facial_area"]["h"])


class FaceIdModule(SlowModule):
    name = "face"
    every = 0.7

    INSTALL_HINT = "\n       Did you run:  pip install deepface tf-keras ?"

    def __init__(self, enabled=False):
        self.enabled = enabled
        self.DeepFace = None
        self.known = {}                         # user_id -> face embedding

    def is_loaded(self):
        return bool(self.known)                 # the people are enrolled at the end of _load

    def _load(self):
        print("[FACE] loading DeepFace (the first time it downloads the model)...")
        from deepface import DeepFace
        self.DeepFace = DeepFace
        known = {}
        for path in glob.glob(os.path.join(FACES_DIR, "*.*")):
            uid, ext = os.path.splitext(os.path.basename(path))
            if ext.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            try:
                rep = DeepFace.represent(img_path=path, model_name=MODEL, detector_backend=DETECTOR,
                                         enforce_detection=True)
                known[uid.lower()] = np.array(_biggest(rep)["embedding"])
                print(f"[FACE] enrolled {uid}")
            except Exception as e:
                print(f"[FACE] no face found in {path}: {e}")
        if not known:
            raise RuntimeError("no photos in the 'faces' folder (run enroll_faces.py)")
        self.known = known                      # set last: is_loaded() is True only when everything is ready
        print(f"[FACE] ready - {len(self.known)} known people")

    def process(self, frame):
        if not self.ensure_loaded():
            return {}
        h, w = frame.shape[:2]
        out = {"t": time.time(), "found": False, "known": len(self.known)}
        try:
            faces = self.DeepFace.represent(img_path=frame, model_name=MODEL, detector_backend=DETECTOR,
                                            enforce_detection=True)
        except ValueError:                      # DeepFace says ValueError when it sees no face
            return out
        f = _biggest(faces)
        emb = np.array(f["embedding"])
        best, dist = None, 9.0
        for uid, ref in self.known.items():
            d = 1 - float(emb @ ref / (np.linalg.norm(emb) * np.linalg.norm(ref)))   # cosine distance
            if d < dist:
                best, dist = uid, d
        out.update(found=True, box=_norm_box(f["facial_area"], w, h), dist=round(dist, 3))
        if dist <= THRESHOLD:
            out.update(user_id=best, name=NAMES.get(best, best.title()))
        else:
            out.update(user_id="", name="Unknown")
        return out


EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]


class EmotionModule(SlowModule):
    name = "emotion"
    every = 0.7

    INSTALL_HINT = "\n       Did you run:  pip install deepface tf-keras ?"

    def __init__(self, enabled=False):
        self.enabled = enabled
        self.DeepFace = None
        self.ready = False

    def is_loaded(self):
        return self.ready

    def _load(self):
        print("[EMOTION] loading DeepFace emotion model...")
        from deepface import DeepFace
        self.DeepFace = DeepFace
        # DeepFace builds the emotion network on its first analyze() call: do that now on an empty picture,
        # so the first real reading (during the quiz) is not delayed.
        try:
            DeepFace.analyze(np.zeros((224, 224, 3), np.uint8), actions=["emotion"], detector_backend=DETECTOR,
                             enforce_detection=False, silent=True)
        except Exception:
            pass
        self.ready = True
        print("[EMOTION] ready")

    def process(self, frame):
        if not self.ensure_loaded():
            return {}
        h, w = frame.shape[:2]
        res = self.DeepFace.analyze(frame, actions=["emotion"], detector_backend=DETECTOR,
                                    enforce_detection=False, silent=True)
        res = res[0] if isinstance(res, list) else res
        a = res["region"]
        if a["w"] >= 0.95 * w and a["h"] >= 0.95 * h:       # no face: DeepFace returns the whole picture
            return {"t": time.time(), "found": False}
        return {"t": time.time(), "found": True, "dominant": res["dominant_emotion"],
                "scores": {k: round(float(v), 1) for k, v in res["emotion"].items()},   # percent, sums to 100
                "box": _norm_box(a, w, h)}


def draw_face(frame, face, emo):
    """Box around the face with the name (face ID) and the emotion."""
    res = face if face and face.get("found") else (emo if emo and emo.get("found") else None)
    if not res:
        return
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = int(res["box"][0] * w), int(res["box"][1] * h), int(res["box"][2] * w), int(res["box"][3] * h)
    ok = bool(face and face.get("found") and face.get("user_id"))
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0) if ok else (0, 165, 255), 2)
    if face and face.get("found"):
        cv2.putText(frame, f"{face['name']}  d={face['dist']:.2f}", (x1, max(15, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if ok else (0, 165, 255), 2)
    if emo and emo.get("found"):
        cv2.putText(frame, emo["dominant"], (x1, min(h - 5, y2 + 22)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 0), 2)
