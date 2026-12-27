"""Palm AR review: on the quiz result screen an open palm shows the explanations (drawn by Unity).

swipe.py sends camera frames + the palm position, server.py keeps the newest one here,
and the Unity script (unity/PalmReview.cs) reads it from  http://127.0.0.1:8000/ar.json
The explanations work for any lecture: a question's own "why" text is used if it has one,
then the list below, and otherwise just the correct answer.
"""
import time

WHY = {
    "Which layer routes packets?": "The Network layer uses IP addresses to choose a path between networks.",
    "Which protocol is reliable and ordered?": "TCP acknowledges data, resends what is lost and keeps the order.",
    "What identifies an application on a computer?": "The IP address finds the computer, the port number finds the program.",
    "Switches forward frames using...": "A switch works inside one network and reads the MAC address of each frame.",
    "HTTP works at which layer?": "HTTP is used directly by software such as browsers: the Application layer.",
    "What decides which process runs next?": "The scheduler shares the CPU between the processes.",
    "Threads of one process share...": "Threads live inside one process, so they use the same memory.",
    "Paging splits memory into...": "Pages all have the same size, which makes memory easy to manage.",
    "Supervised learning uses...": "It learns from examples that already have the right answer (a label).",
    "How many landmarks does MediaPipe find on a hand?": "MediaPipe marks 21 points on the wrist, joints and fingertips.",
    "Computer vision works mainly with...": "Computer vision is about understanding pictures and video.",
    "Which protocol guarantees delivery?": "TCP resends anything that does not arrive.",
    "How many bits are in an IPv4 address?": "IPv4 uses 4 numbers of 8 bits each.",
    "What does DNS translate names into?": "DNS turns a name like a website address into an IP address.",
    "Which OSI layer does routing?": "Routing belongs to the Network layer.",
    "Which scheduling uses time slices?": "Round robin gives each process a short turn, one after another.",
    "A deadlock means processes...": "Each one waits for something another one holds, so none can continue.",
    "Which is a file system?": "NTFS organises files and folders on a disk.",
    "What does a neural network learn?": "Training changes the weights of the connections.",
    "Which search uses a heuristic?": "A* uses an estimate of the remaining distance.",
    "A chatbot mainly uses...": "A chatbot has to understand and write text.",
    "Normalization reduces...": "It stores each fact once.",
    "The A in ACID means...": "Atomicity: all of a transaction happens, or none of it.",
    "An index makes which faster?": "An index lets the database find rows without reading them all.",
    "Asymmetric encryption uses...": "A public key and a private key.",
    "Passwords should be stored as...": "A salted hash cannot simply be turned back into the password.",
    "Phishing is a...": "It pretends to be someone you trust to steal information.",
}

KEEP = 1.5      # seconds the palm counts as "still there" (hides flicker)
NEW = 0.8       # palm hidden this long, then shown again = next explanation


class PalmReview:
    def __init__(self):
        self.reset()

    def reset(self):
        self.index, self.seen, self.got = -1, 0.0, 0.0
        self.image, self.x, self.y = "", 0.5, 0.5

    def update(self, msg, now=None):
        """One camera frame from swipe.py. True when a NEW explanation has just been opened."""
        now = now or time.time()
        self.got, self.image = now, msg.get("image", "")
        palm = msg.get("palm")
        if not palm:
            return False
        new = now - self.seen > NEW
        self.index += new
        self.seen, self.x, self.y = now, palm[0], palm[1]
        return new

    def palm_visible(self, now=None):
        return (now or time.time()) - self.seen < KEEP

    def view(self, quiz, answers, active, now=None):
        """What Unity has to show."""
        now = now or time.time()
        fresh = active and now - self.got < 2.0
        out = {"active": bool(fresh), "open": bool(fresh and self.palm_visible(now)), "x": self.x, "y": self.y,
               "title": "", "body": "", "image": self.image if fresh else ""}
        if not out["open"]:
            return out
        wrong = [i for i, q in enumerate(quiz) if i >= len(answers) or answers[i] != q["answer"]]
        if not wrong:
            out.update(title="All answers correct!", body="Well done. There is nothing to review.")
            return out
        k = max(self.index, 0) % len(wrong)
        i, q = wrong[k], quiz[wrong[k]]
        mine = answers[i] if i < len(answers) else None
        right = q["options"][q["answer"]]
        why = q.get("why") or WHY.get(q["q"]) or f"The correct answer is {right}."
        out["title"] = f"Question {i + 1}   ({k + 1} of {len(wrong)} to review)"
        out["body"] = (f"{q['q']}\n\nYour answer: {'no answer' if mine is None else q['options'][mine]}\n"
                       f"Correct: {right}\n\n{why}")
        return out
