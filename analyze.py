"""Replaces the observer: reads the CSV logs and prints the measures for the paper.

Put this file next to server.py, run:  python analyze.py
It reads every CSV in the logs folder (move old test logs away first).

Uses the 4 markers (presentation_start/_end, quiz_start/_end) when they are in the log.
Without markers it works the times out from the stage and slide changes (marked AUTO).
"""
import csv, glob, os, json, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "logs")
NEXT_SLIDES, QUESTIONS = 12, 5          # lecture length and number of quiz questions


def load(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def mark_time(rows, name):
    for r in rows:
        if r["event"] == "mark" and r["detail"] == name:
            return float(r["seconds"])
    return None


def window(rows, a, b):
    return [r for r in rows if a <= float(r["seconds"]) <= b]


def auto_times(rows):
    """No markers? Take the task times from the events the server logs by itself.
    If the file holds several rounds (e.g. a run that was stopped and repeated), the LAST complete round is used:
    Quiz: the last 'slides->quiz' stage change that is followed by 'quiz->summary'.
    Presentation: the last move 1->2 before that quiz, until the next arrival at the LAST slide."""
    qs = qe = ps = pe = None
    open_q = None
    for r in rows:
        if r["event"] != "stage_change":
            continue
        t = float(r["seconds"])
        if r["detail"] == "slides->quiz":
            open_q = t
        elif r["detail"] == "quiz->summary" and open_q is not None:
            qs, qe, open_q = open_q, t, None
    moves = []
    for r in rows:
        if r["event"] == "slide_change" and r["stage"] == "slides" and "->" in r["detail"]:
            a, b = r["detail"].split("->")
            moves.append((float(r["seconds"]), int(a), int(b)))
    if moves:
        last = max(b for _, _, b in moves)
        limit = qs if qs is not None else float("inf")
        arrivals = [m[0] for m in moves if m[2] == last and m[0] <= limit]
        if arrivals:
            starts = [m[0] for m in moves if m[1] == 1 and m[2] == 2 and m[0] <= arrivals[-1]]
            if starts:
                ps = starts[-1]
                pe = next(t for t in arrivals if t >= ps)
    return ps, pe, qs, qe


def count_errors(rows):
    rejected = sum(r["event"] == "gesture_rejected" for r in rows)
    no_effect = sum(r["event"] == "gesture" and r["value"] == "no_effect" for r in rows)
    return rejected, no_effect


def analyze(path):
    rows = load(path)
    if not rows:
        return None
    out = {"file": os.path.basename(path), "participant": rows[0]["participant"],
           "condition": rows[0]["condition"]}
    ps, pe = mark_time(rows, "presentation_start"), mark_time(rows, "presentation_end")
    qs, qe = mark_time(rows, "quiz_start"), mark_time(rows, "quiz_end")
    out["timing_source"] = "markers"
    if None in (ps, pe, qs, qe):
        aps, ape, aqs, aqe = auto_times(rows)
        ps, pe, qs, qe = (aps, ape, aqs, aqe)
        out["timing_source"] = "AUTO (no markers): check against the CSV"
    missing = [n for n, v in (("presentation_start", ps), ("presentation_end", pe),
                              ("quiz_start", qs), ("quiz_end", qe)) if v is None]
    if missing:
        found = sorted({r["detail"] for r in rows if r["event"] == "mark"})
        out["problem"] = ("MISSING markers: " + ", ".join(missing) +
                          " | markers found in this file: " + (", ".join(found) or "none"))
        return out

    # ---- presentation task ----
    pr = window(rows, ps, pe)
    rej, noe = count_errors(pr)
    changes = [r["detail"].split("->") for r in pr if r["event"] == "slide_change" and r["stage"] == "slides"]
    back = sum(int(b) < int(a) for a, b in changes)          # went to the PREVIOUS slide = wrong way
    out.update(pres_time=round(pe - ps, 1), pres_rejected=rej, pres_no_effect=noe,
               pres_wrong_way=back, pres_slide_changes=len(changes),
               pres_errors=rej + noe + back)

    # ---- quiz task ----
    qr = window(rows, qs, qe)
    rej, noe = count_errors(qr)
    answers = [r for r in qr if r["event"] == "answer"]
    changed = [r for r in qr if r["event"] == "answer_change"]
    final = {r["detail"].split(":")[0]: r["value"] for r in qr if r["event"] in ("answer", "answer_change")}
    wrong = sum(v == "wrong" for v in final.values())         # the FINAL answer of each question counts
    times = [float(r["value"]) for r in qr if r["event"] == "answer_time"]
    qchanges = [r["detail"].replace("Q", "").split("->") for r in qr if r["event"] == "question_change" and "->" in r["detail"]]
    qback = sum(int(b) < int(a) for a, b in qchanges)         # swiped to the PREVIOUS question = wrong way
    out.update(quiz_time=round(qe - qs, 1), quiz_answered=len(answers), quiz_answer_changes=len(changed), quiz_wrong=wrong,
               quiz_mean_answer_time=round(sum(times) / len(times), 2) if times else "",
               quiz_rejected=rej, quiz_no_effect=noe, quiz_wrong_way=qback,
               quiz_errors=rej + noe + wrong + qback)

    # ---- adaptations and speed ----
    emo = gaz = 0                                              # did the adaptive modules really deliver data?
    for r in rows:
        if r["event"] == "metrics":
            try:
                d = json.loads(r["detail"])
            except Exception:
                continue
            emo += bool(d.get("emotion"))
            gaz += bool(d.get("gaze", {}).get("found") and d.get("gaze", {}).get("calibrated"))
    out["emotion_samples"], out["gaze_samples"] = emo, gaz
    out["hints_shown"] = sum(r["event"] == "hint_shown" for r in rows)
    out["look_away_shown"] = sum(r["event"] == "gaze_away_shown" for r in rows)
    fps = [float(r["value"]) for r in rows if r["event"] == "metrics" and r["value"] not in ("", None)]
    fps = [x for x in fps if x > 0]
    if fps:
        fps.sort()
        out["median_fps"] = round(fps[len(fps) // 2], 1)
    return out


def main():
    files = sorted(glob.glob(os.path.join(LOGS, "*.csv")))
    if not files:
        sys.exit("No CSV files in " + LOGS)
    results = [r for r in (analyze(f) for f in files) if r]
    keys = []
    for r in results:
        for k in r:
            if k not in keys:
                keys.append(k)
    for r in results:
        print("\n" + r["file"])
        for k in keys:
            if k in r and k != "file":
                print(f"  {k:22s} {r[k]}")
    with open(os.path.join(HERE, "results_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(results)
    print("\nSaved results_summary.csv")


if __name__ == "__main__":
    main()
