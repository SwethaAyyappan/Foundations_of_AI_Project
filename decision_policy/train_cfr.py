"""
train_cfr.py - Trains a near-optimal Leduc Hold'em player with CFR+.

Counterfactual Regret Minimization (CFR) is the standard algorithm for solving
poker games: it plays the game against itself many times and, at every decision,
shifts probability towards actions it "regrets" not having played. The AVERAGE
strategy over all iterations converges to a Nash equilibrium: a strategy that
cannot be exploited. CFR+ is a faster variant (negative regrets are reset to 0
and later iterations count more in the average).

Leduc is small enough to search every deal and every betting sequence in each
iteration, so no sampling is needed. The rules mirror RLCard
(rlcard/games/leducholdem), reusing legal()/apply() from lookahead.py.

To check how close to optimal the result is, we compute its EXPLOITABILITY:
how many chips per hand a perfect opponent who knows the strategy could win
against it on average. 0 = unexploitable.

Run from the project root:
      python -m decision_policy.train_cfr          (500 iterations, a few minutes)
      python -m decision_policy.train_cfr 2000     (closer to optimal)
Writes cfr_strategy.json, used by CFRAgent in opponents.py.
"""
import itertools
import json
import os
import sys
import time

from decision_policy.decision_policy import DECK, showdown
from decision_policy.lookahead import apply, next_round, legal

SYMBOL = {"call": "c", "check": "k", "raise": "r", "fold": "f"}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cfr_strategy.json")
DEALS = list(itertools.permutations(DECK, 3))          # (card of player 0, card of player 1, public card)


def start_state():
    """Player 0 is the small blind (1 chip) and acts first; player 1 posts 2 chips."""
    return (0, (1, 2), (1, 2), 0, 0, 0)


def actions_at(state):
    rnd, chips, raised, n_raises, counter, p = state
    acts = legal(raised, p, n_raises)
    if "check" in acts:
        acts.remove("fold")                             # folding when checking is free never helps
    return acts


def info_key(card, public, history):
    """What the acting player knows: its card's rank, the public card's rank (if out), the betting."""
    return f"{card[1]}|{public[1] if public else '-'}|{history}"


class CFR:
    def __init__(self):
        self.regret, self.strategy_sum = {}, {}
        self.delta = {}                 # regret changes collected during one pass, applied after it

    def strategy(self, key, acts):
        r = self.regret.get(key)
        if r is None:
            return {a: 1 / len(acts) for a in acts}
        pos = {a: max(0.0, r.get(a, 0.0)) for a in acts}
        total = sum(pos.values())
        return {a: pos[a] / total for a in acts} if total > 0 else {a: 1 / len(acts) for a in acts}

    def average(self, key, acts):
        s = self.strategy_sum.get(key)
        if not s or sum(s.values()) <= 0:
            return {a: 1 / len(acts) for a in acts}
        total = sum(s.get(a, 0.0) for a in acts)
        return {a: s.get(a, 0.0) / total for a in acts}

    def walk(self, state, cards, public, history, reach, traverser, weight):
        """Returns the traverser's expected chips; updates regrets at the traverser's nodes."""
        rnd, chips, raised, n_raises, counter, p = state
        acts = actions_at(state)
        key = info_key(cards[p], public if rnd == 1 else None, history)
        sigma = self.strategy(key, acts)
        values = {}
        for a in acts:
            h = history + SYMBOL[a]
            if a == "fold":
                values[a] = -chips[p] if p == traverser else chips[p]
                continue
            new, over = apply(state, a)
            new_reach = list(reach)
            new_reach[p] *= sigma[a]
            if not over:
                values[a] = self.walk(new, cards, public, h, new_reach, traverser, weight)
            elif rnd == 0:
                values[a] = self.walk(next_round(new), cards, public, h + "/", new_reach, traverser, weight)
            else:
                res = showdown(cards[traverser], cards[1 - traverser], public)
                values[a] = (new[1][1 - traverser] if res == 1 else -new[1][traverser] if res == 0 else 0.0)
        node_value = sum(sigma[a] * values[a] for a in acts)
        if p == traverser:
            opp_reach = reach[1 - p]
            d = self.delta.setdefault(key, {})
            for a in acts:
                d[a] = d.get(a, 0.0) + opp_reach * (values[a] - node_value)
            s = self.strategy_sum.setdefault(key, {})
            for a in acts:
                s[a] = s.get(a, 0.0) + weight * reach[p] * sigma[a]
        return node_value

    def iteration(self, t):
        for traverser in (0, 1):
            self.delta = {}
            for c0, c1, pub in DEALS:
                self.walk(start_state(), (c0, c1), pub, "", [1.0, 1.0], traverser, t)
            for key, d in self.delta.items():                 # CFR+: add, then reset negatives to 0
                r = self.regret.setdefault(key, {})
                for a, v in d.items():
                    r[a] = max(0.0, r.get(a, 0.0) + v)

    def average_strategy(self):
        out = {}
        for key, s in self.strategy_sum.items():
            total = sum(s.values())
            if total > 0:
                out[key] = {a: round(v / total, 6) for a, v in s.items()}
        return out


# ---------------- exploitability ----------------
def best_response_value(strategy, br_player):
    """Chips per hand a perfect opponent in seat br_player wins against `strategy`."""
    def policy(card, public, history, acts):
        s = strategy.get(info_key(card, public, history))
        if not s:
            return {a: 1 / len(acts) for a in acts}
        total = sum(s.get(a, 0.0) for a in acts)
        return {a: s.get(a, 0.0) / total for a in acts} if total > 0 else {a: 1 / len(acts) for a in acts}

    def value(state, my_card, public, history, opp):
        """opp: {card: weight}. Returns the sum over opp cards of weight * best-response chips."""
        rnd, chips, raised, n_raises, counter, p = state
        acts = actions_at(state)
        results = {}
        for a in acts:
            h = history + SYMBOL[a]
            if p == br_player:
                branches = [(a, opp)]
            else:
                branches = []
            if p != br_player:
                new_opp = {}
                for c, w in opp.items():
                    pa = policy(c, public if rnd == 1 else None, history, acts)[a]
                    if pa > 0:
                        new_opp[c] = w * pa
                branches = [(a, new_opp)]
            for act, o in branches:
                if not o:
                    results[act] = 0.0
                    continue
                if act == "fold":
                    sign = -chips[p] if p == br_player else chips[p]
                    results[act] = sign * sum(o.values())
                    continue
                new, over = apply(state, act)
                if not over:
                    results[act] = value(new, my_card, public, h, o)
                elif rnd == 0:
                    total = 0.0
                    for pub in DECK:
                        if pub == my_card:
                            continue
                        o2 = {c: w / 4 for c, w in o.items() if c != pub}   # 4 cards left for the public card
                        if o2:
                            total += value(next_round(new), my_card, pub, h + "/", o2)
                    results[act] = total
                else:
                    total = 0.0
                    for c, w in o.items():
                        res = showdown(my_card, c, public)
                        total += w * (new[1][1 - br_player] if res == 1 else -new[1][br_player] if res == 0 else 0.0)
                    results[act] = total
        if p == br_player:
            return max(results.values())
        return sum(results.values())

    total = 0.0
    for my_card in DECK:
        opp = {c: 1 / 5 for c in DECK if c != my_card}
        total += value(start_state(), my_card, None, "", opp) / 6
    return total


def exploitability(strategy):
    """Average over both seats of what a best response wins (chips per hand)."""
    return (best_response_value(strategy, 0) + best_response_value(strategy, 1)) / 2


def main(iterations=500):
    cfr, t0 = CFR(), time.time()
    for t in range(1, iterations + 1):
        cfr.iteration(t)
        if t in (1, 10, 50, 100) or t % 250 == 0 or t == iterations:
            e = exploitability(cfr.average_strategy())
            print(f"iteration {t:>5}: exploitability {e:.4f} chips per hand  ({time.time() - t0:.0f}s)")
    strategy = cfr.average_strategy()
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"iterations": iterations, "exploitability": exploitability(strategy),
                   "strategy": strategy}, f, indent=0, sort_keys=True)
    print(f"{len(strategy)} information sets written to {OUT}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 500)
