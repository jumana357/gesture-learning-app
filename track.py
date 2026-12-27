import os, time, urllib.request
import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions

MODEL = "hand_landmarker.task"
URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
       "hand_landmarker/float16/latest/hand_landmarker.task")
if not os.path.exists(MODEL):
    print("Downloading hand model (one time)...")
    urllib.request.urlretrieve(URL, MODEL)

options = vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
start = time.time()
while True:
    ok, frame = cap.read()
    if not ok:
        print("Camera not working")
        break
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect_for_video(img, int((time.time() - start) * 1000))

    if result.hand_landmarks:
        for i, p in enumerate(result.hand_landmarks[0]):
            x, y = int(p.x * w), int(p.y * h)
            color = (0, 0, 255) if i == 8 else (0, 255, 0)
            cv2.circle(frame, (x, y), 5, color, -1)

    cv2.imshow("Hand tracking (press q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()