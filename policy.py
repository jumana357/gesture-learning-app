"""WHICH camera models must run RIGHT NOW?   (the automatic on / off rules)

Before: every heavy model was switched on or off with a key (o, f, g, e, k) in the camera window,
and most of them ran all the time. That needed a keyboard and wasted CPU.

Now: swipe.py asks this file once every half second, and switches the models by itself.
A model runs only on the screens where something really uses its result. Everything else is OFF.

    screen (stage)   who        models that run
    --------------   --------   ------------------------------------------------------------
    signin           anyone     Face ID                      (hand tracking is also off)
    role             anyone     Face ID  + hands             (another person can take over here)
    calibration      anyone     hands only
    slides           teacher    hands + skeleton + phone swipes (no gaze / emotion)
    slides           student    hands + gaze                 (the look-at-the-screen prompt + heatmap)
    quiz             student    hands + gaze + phone check   (+ emotion while a question is unanswered)
    summary          student    hands only
    editor           teacher    hands only

The hand tracker (MediaPipe Hands) is the input device itself, so it is always on, except on the
sign-in screen where no gesture is accepted anyway (the server ignores gestures until somebody is signed in).

Experiment: in the NON-ADAPTIVE condition emotion and gaze stay off (the paper's control condition).

To change a rule, edit the RULES table below. Nothing else has to change.
"""

# The models that are switched automatically (the names are the SlowModule names in swipe.py).
AUTO = ("face", "emotion", "gaze", "yolo", "pose")

# stage -> role -> models. "*" = any role (the role is not known yet, or it does not matter).
RULES = {
    "signin":      {"*": {"face"}},
    "role":        {"*": {"face"}},            # Face ID is accepted on the role screen too (a different person can take over)
    "calibration": {"*": set()},
    "slides":      {"teacher": {"pose", "yolo"},       # teacher: swipes with the arm (the teacher walks around the room)
                    "student": {"gaze"}},      # student: "Please look at the screen" + heatmap
    "quiz":        {"student": {"gaze", "yolo", "emotion"}},    # phone pause, look-away, confusion hint
    "summary":     {"student": set()},
    "editor":      {"teacher": set()},
}

# A model that only works in a part of a screen: (model, the condition that must be true as well).
# emotion is read only while the current question is still unanswered (that is when the hint can help).
ONLY_WHEN = {"emotion": "q_open"}

# Models that are LOADED early (memory only, no CPU per frame) so they start instantly when needed.
# A student on the slides will reach the quiz soon: load the phone detector and the emotion model now,
# so the first quiz question is not unprotected while a big model is still loading.
WARM = {"slides": {"student": {"yolo", "emotion"}}}

# Condition names of the experiment that must NOT adapt (emotion and gaze off). "none" / "test" run everything.
NON_ADAPTIVE = {"non_adaptive", "non-adaptive", "nonadaptive", "static", "control"}
ADAPTIVE_ONLY = {"emotion", "gaze"}


def _lookup(table, stage, role):
    by_role = table.get(stage, {})
    return set(by_role.get(role) or by_role.get("*") or ())


def wanted(ctx):
    """ctx = {"stage", "role", "q_open", "condition"}  ->  the set of models that must run now."""
    stage, role = ctx.get("stage", "signin"), ctx.get("role", "")
    on = _lookup(RULES, stage, role)
    if str(ctx.get("condition", "")).lower() in NON_ADAPTIVE:
        on -= ADAPTIVE_ONLY
    return {m for m in on if ctx.get(ONLY_WHEN.get(m, ""), True)}


def warm(ctx):
    """Models to load in the background now (they are not switched on)."""
    return _lookup(WARM, ctx.get("stage", "signin"), ctx.get("role", ""))


def hands_needed(ctx):
    """False only on the sign-in screen while the server is running (no gesture counts there).
    If the server is not running (template recording, tests) the hands stay on."""
    return not (ctx.get("server_up") and ctx.get("stage") == "signin")


def apply(worker, ctx, veto=()):
    """Switch the models of `worker` so that exactly the wanted ones run. Returns [(name, True/False), ...]
    for the models whose state really changed (swipe.py prints and logs them).
    veto = models that are never switched on (the --no-yolo / --no-face ... start options)."""
    want = wanted(ctx) - set(veto)
    changes = []
    for name in AUTO:
        on = name in want
        if worker.set_enabled(name, on):
            changes.append((name, on))
    for name in warm(ctx) - set(veto):
        worker.warm(name)
    return changes
