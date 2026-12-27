"""Save one photo of each user into the  faces  folder (used by the Face ID sign-in).

    python enroll_faces.py user1        ->  faces/user1.jpg
Look at the camera, press SPACE to save, q to quit.
(You can also just copy a clear front photo and name it  faces/<user_id>.jpg )
"""
import os, sys, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
uid = (sys.argv[1] if len(sys.argv) > 1 else input("user_id (user3 / user2 / user4 / user1 / user5): ")).strip().lower()
os.makedirs(os.path.join(HERE, "faces"), exist_ok=True)
cap = cv2.VideoCapture(0)
while True:
    ok, frame = cap.read()
    if not ok:
        break
    cv2.imshow(f"Enroll {uid}: SPACE = save, q = quit", cv2.flip(frame, 1))
    k = cv2.waitKey(1) & 0xFF
    if k == ord(" "):
        path = os.path.join(HERE, "faces", uid + ".jpg")
        cv2.imwrite(path, cv2.flip(frame, 1))      # mirrored, the same as swipe.py sees it
        print("saved", path)
        break
    if k == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
