"""Run from the project root:  python -m opponent_model.test_change_detection"""
import numpy as np

from opponent_model.change_detection import ChangeDetectingModel

CTX = (0, False)


def feed(model, p_raise, n, rng):
    for _ in range(n):
        model.observe_action("raise" if rng.random() < p_raise else "check", *CTX)


def raise_prob(model):
    return model.get_context_probabilities(CTX)["raise"]


def test_steady_opponent_keeps_memory():
    rng = np.random.default_rng(0)
    model = ChangeDetectingModel()
    feed(model, 0.8, 2000, rng)
    assert len(model.resets) <= 2, model.resets          # no (or almost no) false alarms
    assert abs(raise_prob(model) - 0.8) < 0.05
    print(f"steady opponent: {len(model.resets)} resets, P(raise) = {raise_prob(model):.3f}  OK")


def test_switch_is_detected_quickly():
    rng = np.random.default_rng(1)
    model = ChangeDetectingModel()
    feed(model, 0.8, 1000, rng)
    before = len(model.resets)
    feed(model, 0.1, 40, rng)                             # opponent switches strategy
    assert len(model.resets) > before, "switch not detected within 40 actions"
    assert raise_prob(model) < 0.35, raise_prob(model)
    print(f"switch: detected after {model.resets[before][0] - 1000} actions, "
          f"P(raise) now {raise_prob(model):.3f}  OK")


def test_plain_model_is_slow():
    """For comparison: without detection the estimate is still far off after 40 actions."""
    rng = np.random.default_rng(1)
    model = ChangeDetectingModel(threshold=1.0)           # threshold 1 = never reset
    feed(model, 0.8, 1000, rng)
    feed(model, 0.1, 40, rng)
    assert raise_prob(model) > 0.6
    print(f"no detection: P(raise) still {raise_prob(model):.3f} after the switch  OK")


if __name__ == "__main__":
    test_steady_opponent_keeps_memory()
    test_switch_is_detected_quickly()
    test_plain_model_is_slow()
