"""$1 Unistroke Recognizer (Wobbrock, Wilson, Li, 2007).

Steps: 1) resample  2) rotate  3) scale + translate  4) compare with the templates.
One change from the paper: very thin shapes (lines) are scaled uniformly,
because stretching a line to a square turns small hand shake into a big shape.
"""
import math

N = 64                                   # points after resampling
SIZE = 250.0                             # size of the reference square
ANGLE, PRECISION = math.radians(45), math.radians(2)
PHI = 0.5 * (-1 + math.sqrt(5))          # golden ratio
LINE_RATIO = 0.30                        # thinner than this = a line


def Point(x, y, stroke=1):
    return (float(x), float(y))


def _length(pts):
    return sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))


def resample(pts, n=N):                  # step 1: n points with equal spacing
    step, walked = _length(pts) / (n - 1), 0.0
    pts, out, i = list(pts), [pts[0]], 1
    while i < len(pts):
        a, b = pts[i - 1], pts[i]
        d = math.dist(a, b)
        if d > 0 and walked + d >= step:
            t = (step - walked) / d
            q = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
            out.append(q)
            pts.insert(i, q)
            walked = 0.0
        else:
            walked += d
        i += 1
    while len(out) < n:
        out.append(pts[-1])
    return out[:n]


def centroid(pts):
    return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))


def rotate(pts, angle):
    cx, cy = centroid(pts)
    c, s = math.cos(angle), math.sin(angle)
    return [((x - cx) * c - (y - cy) * s + cx, (x - cx) * s + (y - cy) * c + cy) for x, y in pts]


def normalize(pts):
    pts = resample(pts)
    cx, cy = centroid(pts)                                   # step 2: rotate to zero
    pts = rotate(pts, -math.atan2(cy - pts[0][1], cx - pts[0][0]))
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]        # step 3: scale
    w, h = max(xs) - min(xs), max(ys) - min(ys)
    big = max(w, h) or 1.0
    if min(w, h) / big < LINE_RATIO:
        w = h = big
    pts = [(x * SIZE / w, y * SIZE / h) for x, y in pts]
    cx, cy = centroid(pts)                                   # move to the origin
    return [(x - cx, y - cy) for x, y in pts]


def distance_at(pts, temp, angle):
    return sum(math.dist(a, b) for a, b in zip(rotate(pts, angle), temp)) / len(temp)


def best_distance(pts, temp):            # golden section search for the best angle
    a, b = -ANGLE, ANGLE
    x1, x2 = PHI * a + (1 - PHI) * b, (1 - PHI) * a + PHI * b
    f1, f2 = distance_at(pts, temp, x1), distance_at(pts, temp, x2)
    while abs(b - a) > PRECISION:
        if f1 < f2:
            b, x2, f2 = x2, x1, f1
            x1 = PHI * a + (1 - PHI) * b
            f1 = distance_at(pts, temp, x1)
        else:
            a, x1, f1 = x1, x2, f2
            x2 = (1 - PHI) * a + PHI * b
            f2 = distance_at(pts, temp, x2)
    return min(f1, f2)


class Template:
    def __init__(self, name, points):
        self.name, self.points = name, normalize(points)


class Recognizer:
    def __init__(self, templates):
        self.templates = templates

    def recognize(self, points):
        """Returns (template name, score 0..1)."""
        if len(points) < 2 or _length(points) == 0:
            return None, 0.0
        pts = normalize(points)
        d, name = min((best_distance(pts, t.points), t.name) for t in self.templates)
        return name, max(0.0, 1 - d / (0.5 * math.sqrt(2) * SIZE))
