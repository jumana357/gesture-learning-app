"""Self-test of the swipe cutting and the return-stroke gate with simulated hand paths. Run:  python test_swipes.py"""
from swipes import Segmenter, SwipeGate, straight_horizontal

FPS = 12


def play(moves):
    """moves = [(seconds, target_x)]; returns the accepted swipes."""
    seg_maker, gate, out = Segmenter(), SwipeGate(), []
    t, x = 0.0, 0.7
    for seconds, target in [(0.5, 0.7)] + moves + [(0.6, None)]:
        target = x if target is None else target
        n, x0 = max(1, round(seconds * FPS)), x
        for i in range(1, n + 1):
            t += 1 / FPS
            x = x0 + (target - x0) * i / n
            seg = seg_maker.update(t, x, 0.5)
            if seg and len(seg) >= 3 and straight_horizontal(seg):
                name = "swipe_left" if seg[-1][1] < seg[0][1] else "swipe_right"
                if not gate.check(name, "hand", seg[0][0], t):
                    out.append(name)
    return out


if __name__ == "__main__":
    L = "swipe_left"
    assert play([(0.3, 0.3)]) == [L]
    assert play([(0.3, 0.3), (0.3, None), (0.35, 0.7)]) == [L]                    # go back: ignored
    assert play([(0.3, 0.3), (0.9, None), (0.35, 0.7)]) == [L]                    # go back after a second
    assert play([(0.3, 0.3), (0.2, None), (0.4, 0.7), (0.2, None), (0.3, 0.3)]) == [L, L]
    assert play([(0.3, 0.3), (0.4, 0.7), (0.3, 0.3)]) == [L, L]                   # without stopping
    assert play([(0.3, 0.3), (1.8, None), (0.3, 0.7)]) == [L, "swipe_right"]      # a real right swipe later
    g = SwipeGate()
    assert g.check(L, "hand", 0.0, 0.3) == ""
    assert g.check(L, "skeleton", 0.0, 0.7) == "too soon"                         # same movement seen by the wrist
    assert g.check("swipe_right", "skeleton", 0.9, 1.4) == "return stroke"
    print("swipes ok")
