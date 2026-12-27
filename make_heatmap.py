"""Make a heatmap picture from a CSV of gaze points.

    python make_heatmap.py gaze/P1_adaptive_20261218_120000.csv
    python make_heatmap.py data-6.csv bg-image.png          (the Lab 7 files)
CSV: one point per line, "x, y" in pixels (a header line and extra columns are fine).
"""
import sys, csv, cv2
from heatmap_tools import make_heatmap

path = sys.argv[1]
bg = cv2.imread(sys.argv[2]) if len(sys.argv) > 2 else None
pts = []
with open(path, newline="", encoding="utf-8-sig") as f:
    for row in csv.reader(f):
        try:
            pts.append((float(row[0]), float(row[1])))
        except (ValueError, IndexError):
            pass                                             # header or empty line
out = path.rsplit(".", 1)[0] + "_heatmap.png"
cv2.imwrite(out, make_heatmap(pts, bg=bg))
print(len(pts), "points ->", out)
