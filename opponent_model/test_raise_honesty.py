"""Run from the project root:  python -m opponent_model.test_raise_honesty"""
import numpy as np

from opponent_model.raise_honesty import RaiseHonesty, hand_level


def simulate(p_raise_strong, p_raise_weak, n=600, seed=0):
    rng = np.random.default_rng(seed)
    h = RaiseHonesty()
    for _ in range(n):
        level = int(rng.integers(0, 3))
        p = {2: p_raise_strong, 1: 0.5, 0: p_raise_weak}[level]
        h.observe_decision(level, rng.random() < p)
    return h.trust()


def test_levels():
    assert hand_level("SK", None) == 2 and hand_level("SJ", None) == 0
    assert hand_level("SJ", "HJ") == 2 and hand_level("SK", "HQ") == 1 and hand_level("SQ", "HK") == 0
    print("hand levels OK")


def test_trust_by_style():
    cases = {"conservative (raises only strong)": (1.0, 0.0, 0.8, 1.0),
             "bluffer (strong always, weak 70%)": (1.0, 0.7, 0.1, 0.5),
             "random / maniac (no link)": (0.5, 0.5, 0.0, 0.25)}
    for name, (ps, pw, lo, hi) in cases.items():
        t = simulate(ps, pw)
        assert lo <= t <= hi, (name, t)
        print(f"{name:<36} trust = {t:.2f}  OK")


if __name__ == "__main__":
    test_levels()
    test_trust_by_style()
