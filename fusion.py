"""Multimodal fusion for the confusion hint: THREE weak signals -> ONE decision.

One signal alone (a frown from squinting, a short glance away, a slow reader) never shows the hint.
It is shown when at least NEED (2) of these agree on the same unanswered quiz question:

    emotion   the face looks a bit confused (average of the last 6 s of DeepFace readings)
    slow      the student is taking clearly longer than usual on this question
    gaze      the gaze keeps leaving the screen (share of the last 6 s, or left it twice or more)

This is rule-based "late" (decision-level) fusion: each model keeps running on its own, and only
their results are combined here. All numbers below are first guesses, NOT validated by a study.
"""
from statistics import median

NEED = 2                  # how many signals must agree
MIN_ON_QUESTION = 4.0     # never hint in the first seconds of a question
EMO_LEVEL = 0.30          # "a bit" confused (the old emotion-only rule needed 0.45)
EMO_WINDOW, EMO_MIN_READS = 6.0, 3
SLOW_FACTOR = 1.5         # slow = 1.5 x the student's usual answer time ...
SLOW_MIN, SLOW_MAX = 8.0, 20.0     # ... but never below 8 s and never above 20 s
USUAL_DEFAULT = 6.0       # "usual" before the first answer of this quiz
GAZE_WINDOW, GAZE_MIN_SAMPLES = 6.0, 12
GAZE_AWAY_SHARE = 0.30    # off the screen in 30 % of the samples ...
GAZE_LEAVES = 2           # ... or left the screen this many separate times
GAZE_LEAVE_MIN = 0.4      # an absence shorter than this is noise or a blink, not "leaving"


class Fusion:
    def __init__(self):
        self.reset()

    def reset(self):
        """New quiz attempt (or nobody is in the quiz)."""
        self.q, self.entered, self.last_tick = None, 0.0, None
        self.time_on = {}          # question -> seconds spent on it (adds up over re-visits)
        self.done = {}             # answered question -> seconds it took
        self._clear_windows()

    def _clear_windows(self):
        self.emo, self.emo_t = [], None          # (time, confusion)
        self.gaze = []                           # (time, on_screen)

    def tick(self, q, now, paused=False):
        """Call often while the quiz is open. paused = the phone warning is shown."""
        if q != self.q:
            self.q, self.entered = q, now
            self._clear_windows()
        elif not paused and self.last_tick is not None:
            self.time_on[q] = self.time_on.get(q, 0.0) + now - self.last_tick
        self.last_tick = now
        if paused:                               # looking at the phone warning says nothing about confusion
            self._clear_windows()

    def answered(self, q):
        if q not in self.done and q in self.time_on:
            self.done[q] = self.time_on[q]

    def add_emotion(self, confusion, t, now):
        """confusion = 0..1, t = time stamp of the reading (the same reading is only counted once)."""
        if confusion is None or t is None or t == self.emo_t or t < self.entered:
            return
        self.emo_t = t
        self.emo.append((now, confusion))

    def add_gaze(self, on, now):
        self.gaze = [s for s in self.gaze if now - s[0] <= GAZE_WINDOW]
        self.gaze.append((now, bool(on)))

    def usual(self):
        return median(self.done.values()) if self.done else USUAL_DEFAULT

    def evaluate(self, now):
        emo = [c for t, c in self.emo if now - t <= EMO_WINDOW]
        emo_avg = sum(emo) / len(emo) if emo else 0.0

        spent = self.time_on.get(self.q, 0.0)
        limit = min(max(SLOW_MIN, SLOW_FACTOR * self.usual()), SLOW_MAX)

        gaze = [s for s in self.gaze if now - s[0] <= GAZE_WINDOW]
        away, leaves, start, counted, was_on = 0.0, 0, None, False, False
        for t, on in gaze:
            if on:
                start, counted, was_on = None, False, True
                continue
            if start is None and was_on:          # a real exit: it was on the screen before
                start = t
            if start is not None and not counted and t - start >= GAZE_LEAVE_MIN:
                leaves, counted = leaves + 1, True
        if gaze:
            away = sum(not on for _, on in gaze) / len(gaze)

        signals = {
            "emotion": len(emo) >= EMO_MIN_READS and emo_avg >= EMO_LEVEL,
            "slow": spent >= limit,
            "gaze": len(gaze) >= GAZE_MIN_SAMPLES and (away >= GAZE_AWAY_SHARE or leaves >= GAZE_LEAVES),
        }
        active = [k for k, v in signals.items() if v]
        return {
            "show": spent >= MIN_ON_QUESTION and len(active) >= NEED,
            "active": "+".join(active),
            "emotion": round(emo_avg, 2),
            "why": (f"{'+'.join(active)} (emotion {emo_avg:.2f}, {spent:.1f} s vs limit {limit:.1f} s, "
                    f"off screen {away:.0%}, left {leaves}x)"),
        }
