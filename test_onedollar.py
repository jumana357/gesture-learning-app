import json, math, random
from onedollar import Recognizer, Template, Point

temps = json.load(open("templates.json"))
r = Recognizer([Template(t["name"], [Point(x, y) for x, y in t["pts"]]) for t in temps])
random.seed(1)

def line(dx, dy):
    return [Point(0.5 + dx * i / 14 + random.uniform(-.008, .008), 0.5 + dy * i / 14 + random.uniform(-.008, .008)) for i in range(15)]

for name, seg in [("left", line(-.3, .02)), ("right", line(.3, -.03)), ("up", line(.02, -.3)), ("down", line(-.02, .3)),
                  ("circle", [Point(.5 + .15 * math.cos(a / 30 * 6.283), .5 + .15 * math.sin(a / 30 * 6.283)) for a in range(31)])]:
    n, s = r.recognize(seg)
    print(f"{name:7} -> {n:8} {s:.2f}")
    assert (s < 0.8) if name == "circle" else (s >= 0.85), name
print("ALL OK")
