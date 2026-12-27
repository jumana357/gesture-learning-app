"""ANOVA (adaptive vs non_adaptive, repeated measures) -> terminal + results_anova.xlsx

Put this file next to analyze.py and run:   python anova.py
Needs:  pip install openpyxl scipy

For each participant and condition the LAST complete log (by file name) is used.
"""
import glob, os, sys
from statistics import mean, variance

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter
from scipy.stats import f as f_dist
import analyze

CONDITIONS = ("adaptive", "non_adaptive")
MEASURES = [("Slides time (s)", "pres_time"), ("Slides errors", "pres_errors"),
            ("Quiz time (s)", "quiz_time"), ("Quiz errors", "quiz_errors"),
            ("Mean time to answer (s)", "quiz_mean_answer_time"),
            ("Quiz wrong answers", "quiz_wrong"), ("Quiz gesture mistakes", "quiz_gesture")]


def collect():
    runs = {}
    for path in sorted(glob.glob(os.path.join(analyze.LOGS, "*.csv")), key=os.path.basename):
        r = analyze.analyze(path)
        if not r or r.get("problem") or r["condition"] not in CONDITIONS:
            continue
        r["quiz_gesture"] = r["quiz_errors"] - r["quiz_wrong"]
        runs[r["participant"], r["condition"]] = r          # a later file replaces an earlier one
    people = sorted({p for p, _ in runs if all((p, c) in runs for c in CONDITIONS)})
    return runs, people


def rm_anova(a, b):
    """Two conditions, same people: F(1, n-1) = n * mean(difference)^2 / variance(difference)."""
    d = [x - y for x, y in zip(a, b)]
    if variance(d) == 0:
        return None, None
    F = len(d) * mean(d) ** 2 / variance(d)
    return F, f_dist.sf(F, 1, len(d) - 1)


def main():
    runs, people = collect()
    n = len(people)
    if n < 2:
        sys.exit("Need at least 2 participants with both conditions")

    wb = Workbook()
    res = wb.active
    res.title = "ANOVA"
    data = wb.create_sheet("Data")
    res.append(["Measure", "Mean adaptive", "Mean non_adaptive", "df error", "F", "p", "Significant (p<.05)"])
    head = ["Participant"]
    for name, _ in MEASURES:
        head += [f"{name} - on", f"{name} - off", f"{name} - diff"]
    data.append(head)
    for row, p in enumerate(people, 2):
        line = [p]
        for i, (_, key) in enumerate(MEASURES):
            on, off = (get_column_letter(2 + 3 * i + j) for j in (0, 1))
            line += [runs[p, CONDITIONS[0]][key], runs[p, CONDITIONS[1]][key], f"={on}{row}-{off}{row}"]
        data.append(line)

    last = n + 1
    print(f"Participants: {', '.join(people)}\n")
    print(f"{'Measure':26}{'on':>9}{'off':>9}{'F':>8}{'p':>8}")
    for i, (name, key) in enumerate(MEASURES):
        a = [runs[p, CONDITIONS[0]][key] for p in people]
        b = [runs[p, CONDITIONS[1]][key] for p in people]
        F, pv = rm_anova(a, b)
        shown = f"{F:8.2f}{pv:8.3f}" if F is not None else "     n/a     n/a"
        print(f"{name:26}{mean(a):9.2f}{mean(b):9.2f}{shown}")
        on, off, d = (f"Data!{c}2:{c}{last}" for c in (get_column_letter(2 + 3 * i + j) for j in range(3)))
        r = i + 2
        res.append([name, f"=AVERAGE({on})", f"=AVERAGE({off})", n - 1,
                    f'=IFERROR({n}*AVERAGE({d})^2/VAR({d}),"n/a")',
                    f'=IFERROR(FDIST(E{r},1,D{r}),"n/a")',
                    f'=IF(ISNUMBER(F{r}),IF(F{r}<0.05,"yes","no"),"n/a")'])
        for col, fmt in (("B", "0.00"), ("C", "0.00"), ("E", "0.00"), ("F", "0.000")):
            res[f"{col}{r}"].number_format = fmt

    for ws in (res, data):
        for c in ws[1]:
            c.font = Font(bold=True)
        for i in range(1, ws.max_column + 1):
            ws.column_dimensions[get_column_letter(i)].width = 26
        ws.freeze_panes = "B2"
    out = os.path.join(HERE, "results_anova.xlsx")
    wb.save(out)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
