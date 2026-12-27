"""Gaze calibration (run it ONCE, before the experiment, and again if the camera or the seat moves).

    python calibrate_gaze.py

A full-screen window shows 9 dots, one after the other. Look at each dot (move only your eyes, keep the head
still and sit like you will sit in the experiment). The result is saved in gaze_calib.json.
Press q to stop.   Use the SAME monitor that shows the slides, and keep the browser full screen too.
"""
import json, time
import numpy as np
import cv2
from gaze_module import load_landmarker, features, fit, predict, CALIB_FILE

POINTS = [(x, y) for y in (0.1, 0.5, 0.9) for x in (0.1, 0.5, 0.9)]
SETTLE, COLLECT = 1.0, 1.5          # seconds: let the eyes arrive / record


def main():
    mp, lmk = load_landmarker()
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(0)
    win = "Gaze calibration (q = stop)"
    cv2.namedWindow(win, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    W, H = 1280, 720
    feats, targets = [], []
    for n, (tx, ty) in enumerate(POINTS, 1):
        got, t0 = [], time.time()
        while time.time() - t0 < SETTLE + COLLECT:
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)                       # the same mirror as swipe.py
            canvas = np.zeros((H, W, 3), np.uint8)
            elapsed = time.time() - t0
            cv2.circle(canvas, (int(tx * W), int(ty * H)), 22, (0, 255, 255) if elapsed < SETTLE else (0, 255, 0), -1)
            cv2.putText(canvas, f"Look at the dot  {n}/9", (W // 2 - 170, H // 2 + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2)
            cv2.imshow(win, canvas)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                cap.release(); cv2.destroyAllWindows(); return
            if elapsed >= SETTLE:
                res = lmk.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                f = features(res.face_landmarks[0]) if res.face_landmarks else None
                if f:
                    got.append(f)
        if len(got) < 5:
            print(f"point {n}: face not seen - calibration failed, try again with better light")
            cap.release(); cv2.destroyAllWindows(); return
        feats.append(list(np.median(got, axis=0)))
        targets.append([tx, ty])
    cap.release(); cv2.destroyAllWindows()
    Wm = fit(feats, targets)
    err = np.mean([np.abs(predict(Wm, f) - t) for f, t in zip(feats, targets)], axis=0)
    json.dump({"W": Wm.tolist(), "error_x": float(err[0]), "error_y": float(err[1])}, open(CALIB_FILE, "w"))
    print(f"saved {CALIB_FILE}   average error: x {err[0]*100:.1f} %  y {err[1]*100:.1f} % of the screen")
    print("(under about 10 % is good; if it is bigger, sit still, improve the light and run it again)")


if __name__ == "__main__":
    main()
