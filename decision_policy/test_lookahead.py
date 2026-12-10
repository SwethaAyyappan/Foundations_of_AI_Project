"""
test_lookahead.py - checks for the look-ahead policy.

Run from the project root:  python -m decision_policy.test_lookahead
"""
import itertools

from decision_policy.lookahead import card_policy, base_range, decide_lookahead, replay
from decision_policy.test_decision_policy import all_decision_points
from decision_policy.decision_policy import (
    DECK, RAISE_AMOUNT, get_probs, opp_strength, profile, showdown, decide
)

AGGRESSIVE = profile(0.05, 0.25, 0.70, 0.30, 0.70)
CONSERVATIVE = profile(0.55, 0.40, 0.05, 0.90, 0.10)


def test_legal_everywhere():
    n = fallbacks = 0
    for sb in (0, 1):
        for rnd, me, chips, legal, record in all_decision_points(sb):
            for hand, _, pub in itertools.permutations(DECK, 3):
                obs = dict(hand=hand, public_card=pub if rnd == 1 else None, all_chips=chips,
                           my_chips=chips[me], current_player=me, legal_actions=legal)
                for est in (None, AGGRESSIVE, CONSERVATIVE):
                    for trust in (1.0, 0.3):
                        action, info = decide_lookahead(obs, est, record, range_trust=trust)
                        assert action in legal, (obs, action)
                        if "check" in legal:
                            assert action != "fold"
                        fallbacks += info.get("search") != "lookahead"
                        n += 1
    assert fallbacks == 0, fallbacks
    print(f"look-ahead legality: {n} decisions OK, no fallbacks")


def test_replay_matches_chips():
    for sb in (0, 1):
        for rnd, me, chips, legal, record in all_decision_points(sb):
            state, belief = replay(record, me, "SK", "HJ" if rnd == 1 else None, None, 1.0)
            assert state is not None and list(state[1]) == list(chips), (record, state, chips)
            assert state[0] == rnd and state[5] == me
    print("replay rebuilds chips, round and player OK")


def test_best_hand_never_folds():
    """Regression test: the strongest hand must not be modelled as folding to a bet."""
    pol = card_policy(base_range("SQ", "HK"), {"fold": 0.55, "passive": 0.40, "raise": 0.05},
                      ["call", "raise", "fold"], "HK", 1.0)
    assert pol["SK"].get("fold", 0) == 0, pol["SK"]          # pair of kings
    print("strongest hand never folds OK")


def test_folds_when_beaten():
    """Q on a K board; a conservative opponent bet into us, so it holds the pair: fold."""
    obs = dict(hand="SQ", public_card="HK", all_chips=[2, 6], my_chips=2, current_player=0,
               legal_actions=["call", "raise", "fold"])
    action, info = decide_lookahead(obs, CONSERVATIVE, [(1, "call"), (0, "check"), (1, "raise")])
    assert action == "fold", info
    print("folds a beaten hand to a conservative bet OK")


if __name__ == "__main__":
    test_replay_matches_chips()
    test_best_hand_never_folds()
    test_folds_when_beaten()
    test_legal_everywhere()
