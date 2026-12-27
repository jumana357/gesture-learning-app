# Gesture-Based Learning and Quiz App

A slides and quiz app controlled with hand gestures, built for the CS484 Human-Computer Interaction course.

## Features
- Hand-gesture control with a custom $1 unistroke recognizer
- Face ID sign-in, with teacher and student roles
- Gesture-only content editor: create, read, update and delete lectures, slides and questions
- Adaptive hints that combine emotion, time on the question and gaze
- Phone detection (YOLO) that pauses the quiz
- Palm review: a Unity overlay that explains wrong answers above your hand
- Gaze heatmaps and CSV experiment logging

**Tech:** Python, OpenCV, MediaPipe, DeepFace, YOLOv8, HTML/JavaScript, Unity (C#)

## Setup
1. `pip install -r requirements.txt`
2. Download these model files into the project folder:
   - [hand_landmarker.task](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task)
   - [pose_landmarker_lite.task](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task)
   - [face_landmarker.task](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task)
   - [yolov8n.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt)
3. Add your photo: `python enroll_faces.py user1`
4. Run `python server.py`, and `python swipe.py` in a second terminal.

For the palm review, copy `unity/PalmReview.cs` into a Unity project's `Assets` folder and press Play.

## Evaluation
Five participants used the app with adaptation on and off (repeated-measures ANOVA). After correcting for seven tests, there was no significant difference. The sample was too small to draw a firm conclusion.

Participant data and photos are not included for privacy.

## Team
- TODO: add team members and their GitHub links
