"""Cutting the hand path into swipes, and deciding which swipes count. (No camera / model imports, so it is testable.)"""
import math

# ---------- settings (tune these with the real camera) ----------
START_V = 0.45     # speed that STARTS a movement  (screen widths per second)
STOP_V = 0.30      # below this speed the movement is ending
STOP_T = 0.08      # ...for this many seconds = movement finished
MAX_DUR = 1.6      # a movement longer than this is cut
TURN_AFTER = 0.15  # a horizontal movement this long ...
TURN_BACK = 0.04   # ... that comes back this much is cut at the turning point (no need to stop first)
STRAIGHT_MIN = 0.15   # a clearly straight sideways movement of this width counts even if $1 scores it low

RETURN_WINDOW = 1.5   # after a left / right swipe, the OPPOSITE movement in this time is the hand going back
REPEAT_GAP = 0.35     # shortest time between two swipes in the same direction
OTHER_GAP = 1.0       # before / after up, down, poses, and between hand and wrist (one movement seen twice)
HORIZONTAL = ("swipe_left", "swipe_right")


def straight_horizontal(seg):
    """True when the path is wide, flat and goes one way (to its farthest point)."""
    xs, ys = [p[1] for p in seg], [p[2] for p in seg]
    width = max(xs) - min(xs)
    if width < STRAIGHT_MIN or width < 2 * (max(ys) - min(ys)):
        return False
    far = max(range(len(xs)), key=lambda i: abs(xs[i] - xs[0]))
    travelled = sum(abs(xs[i] - xs[i - 1]) for i in range(1, far + 1))
    return travelled <= 1.2 * abs(xs[far] - xs[0])


class Segmenter:
    """Cuts the stream of positions into separate movements: starts when the hand speeds up,
    ends when it slows down OR turns back."""
    def __init__(self):
        self.prev, self.v = None, 0.0
        self.moving, self.seg, self.slow_since, self.cut = False, [], None, 0

    def update(self, t, x, y):
        if self.prev:
            dt = max(t - self.prev[0], 1e-3)
            d = math.hypot(x - self.prev[1], y - self.prev[2])
            self.v = 0.5 * self.v + 0.5 * d / dt
        start_pt = self.prev
        self.prev = (t, x, y)
        if not self.moving:
            if self.v > START_V:
                self.moving = True
                self.seg = ([start_pt] if start_pt else []) + [(t, x, y)]
                self.slow_since = None
            return None
        self.seg.append((t, x, y))
        turned = self._turn()
        if turned:
            return turned
        if self.v < STOP_V:
            if self.slow_since is None:
                self.slow_since, self.cut = t, len(self.seg)
            elif t - self.slow_since >= STOP_T:
                return self._finish(self.cut)
        else:
            self.slow_since = None
        if t - self.seg[0][0] > MAX_DUR:
            return self._finish(len(self.seg))
        return None

    def _turn(self):
        xs, ys = [p[1] for p in self.seg], [p[2] for p in self.seg]
        far = max(range(len(xs)), key=lambda i: abs(xs[i] - xs[0]))
        width = abs(xs[far] - xs[0])
        if width < TURN_AFTER or abs(xs[far] - xs[-1]) < TURN_BACK or width < 1.5 * (max(ys) - min(ys)):
            return None
        done, self.seg = self.seg[:far + 1], self.seg[far:]      # the way back is a new movement
        self.slow_since = None
        return done

    def _finish(self, cut):
        seg = self.seg[:cut]
        self.moving, self.seg, self.slow_since, self.v = False, [], None, 0.0
        return seg


class SwipeGate:
    """One gate for every source (hand, wrist, phone): ignores the return stroke and double readings."""
    def __init__(self):
        self.name, self.source, self.t = "", "", -1e9

    def check(self, name, source, start, now):
        """start = when the movement began. Returns "" (accepted) or why it is ignored."""
        both_sideways = name in HORIZONTAL and self.name in HORIZONTAL
        if both_sideways and name != self.name and start - self.t < RETURN_WINDOW:
            return "return stroke"
        gap = REPEAT_GAP if both_sideways and source == self.source else OTHER_GAP
        if now - self.t < gap:
            return "too soon"
        self.note(name, source, now)
        return ""

    def note(self, name, source, now):
        self.name, self.source, self.t = name, source, now
