"""Event logger for the experiments.

Every important thing that happens (gesture, slide change, answer, mistake...) becomes
one row in a CSV file inside the "logs" folder. One file per participant + condition.
You can open the CSV in Excel, and the ANOVA script (day 5) reads the same files.

Columns:
  time         real clock time
  seconds      seconds since this session file was opened (use it to measure task times)
  participant  P1, P2, ...      (set with --participant or the /session link)
  condition    e.g. adaptive / static  (set with --condition or the /session link)
  user_id      who is signed in
  stage        which screen was open (slides, quiz, ...)
  event        what happened (gesture, answer, slide_change, gesture_rejected, mark, metrics...)
  detail       extra text (which gesture, which question...)
  value        a result or a number (correct / wrong / effect / no_effect / seconds ...)
"""
import csv, os, time, threading
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(HERE, "logs")
FIELDS = ["time", "seconds", "participant", "condition", "user_id", "stage", "event", "detail", "value"]


def _clean(text):
    """Make a safe file-name piece."""
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(text))


class EventLogger:
    def __init__(self, participant="P0", condition="none"):
        self.participant, self.condition = participant, condition
        self.lock = threading.Lock()
        self.file = self.writer = None
        self.path = ""
        self.t0 = time.time()

    def _open(self):
        os.makedirs(LOG_DIR, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(LOG_DIR, f"{_clean(self.participant)}_{_clean(self.condition)}_{stamp}.csv")
        self.file = open(self.path, "w", newline="", encoding="utf-8-sig")   # utf-8-sig: Excel opens it correctly
        self.writer = csv.writer(self.file)
        self.writer.writerow(FIELDS)
        self.t0 = time.time()
        print("[LOG] writing to", self.path)

    def _close(self):
        if self.file:
            self.file.close()
        self.file = self.writer = None

    def set_session(self, participant, condition):
        """Start a NEW file for a new participant / condition."""
        with self.lock:
            self._close()
            self.participant = participant or "P0"
            self.condition = condition or "none"
        self.log("session_start")

    def log(self, event, detail="", value="", user_id="", stage=""):
        with self.lock:
            if self.file is None:            # the file is created on the first event
                self._open()
            now = time.time()
            self.writer.writerow([datetime.fromtimestamp(now).isoformat(timespec="milliseconds"),
                                  round(now - self.t0, 3), self.participant, self.condition,
                                  user_id, stage, event, detail, value])
            self.file.flush()                # flush every row, so nothing is lost if the program stops
