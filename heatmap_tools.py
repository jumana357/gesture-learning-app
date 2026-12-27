"""Heatmap from gaze points (Lab 7 idea: points x,y on a screen picture -> colours).

  make_heatmap(points, size, bg)   points = list of (x, y) in PIXELS of the picture (default 1440 x 900)
Used by the server (page  /heatmap.png ) and by  make_heatmap.py  (a CSV file).
"""
import numpy as np
import cv2

SIZE = (1440, 900)       # width, height (the size of the picture in Lab 7 / bg-image.png)


def quiz_background(size=SIZE):
    """A simple drawing of where things are on the quiz screen (approximate)."""
    w, h = size
    img = np.full((h, w, 3), 40, np.uint8)
    for name, x1, y1, x2, y2 in (("Question", .08, .16, .92, .34), ("A", .08, .40, .49, .55), ("B", .51, .40, .92, .55),
                                  ("C", .08, .58, .49, .73), ("D", .51, .58, .92, .73)):
        p1, p2 = (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h))
        cv2.rectangle(img, p1, p2, (150, 150, 150), 3)
        cv2.putText(img, name, (p1[0] + 20, p1[1] + 55), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 3)
    return img


def make_heatmap(points, size=SIZE, bg=None, sigma=40, alpha=0.6):
    w, h = size
    base = cv2.resize(bg, (w, h)) if bg is not None else np.full((h, w, 3), 30, np.uint8)
    acc = np.zeros((h, w), np.float32)
    for x, y in points:
        x, y = int(x), int(y)
        if 0 <= x < w and 0 <= y < h:
            acc[y, x] += 1                                   # count the looks at each pixel
    if acc.max() == 0:
        cv2.putText(base, "no gaze points yet", (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        return base
    acc = cv2.GaussianBlur(acc, (0, 0), sigma)               # spread every look into a soft blob
    acc = (255 * acc / acc.max()).astype(np.uint8)
    color = cv2.applyColorMap(acc, cv2.COLORMAP_JET)
    mask = (acc > 8)[..., None]                              # leave the cold parts transparent
    blend = cv2.addWeighted(base, 1 - alpha, color, alpha, 0)
    return np.where(mask, blend, base)
