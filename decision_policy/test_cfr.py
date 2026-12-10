"""
test_cfr.py - checks for the CFR+ trainer and the CFRAgent opponent.

Run from the project root:  python -m decision_policy.test_cfr
"""
import itertools
import json

from decision_policy.decision_policy import DECK
from decision_policy.opponents import CFR_FILE, CFRAgent, betting_history
from decision_policy.test_decision_policy import all_decision_points
from decision_policy.train_cfr import CFR, exploitability


def test_training_reduces_exploitability():
    cfr = CFR()
    before = exploitability(cfr.average_strategy())
    for t in range(1, 51):
        cfr.iteration(t)
    after = exploitability(cfr.average_strategy())
    assert after < 0.1 < before, (before, after)
    print(f"50 CFR+ iterations: exploitability {before:.3f} -> {after:.4f} chips per hand  OK")


def test_saved_strategy_is_near_optimal():
    with open(CFR_FILE, encoding="utf-8") as f:
        saved = json.load(f)
    e = exploitability(saved["strategy"])
    assert e < 0.01, e
    print(f"saved strategy ({saved['iterations']} iterations): exploitability {e:.4f}  OK")


def test_agent_plays_legal_everywhere():
    agent, n, unseen = CFRAgent(seed=0), 0, 0
    for sb in (0, 1):
        for rnd, me, chips, legal, record in all_decision_points(sb):
            history = betting_history(record, me)
            assert history.count("/") == rnd, (record, history)
            for hand, _, pub in itertools.permutations(DECK, 3):
                public = pub if rnd == 1 else None
                key = f"{hand[1]}|{public[1] if public else '-'}|{history}"
                unseen += key not in CFRAgent._strategy
                state = {"raw_obs": dict(hand=hand, public_card=public, all_chips=chips, my_chips=chips[me],
                                         current_player=me, legal_actions=legal),
                         "action_record": record}
                assert agent.step(state) in legal
                n += 1
    assert unseen == 0, unseen
    print(f"CFR agent: {n} decisions legal, every situation in the strategy  OK")


if __name__ == "__main__":
    test_training_reduces_exploitability()
    test_saved_strategy_is_near_optimal()
    test_agent_plays_legal_everywhere()
