"""
lookahead.py - Look-ahead (expectimax) version of the decision policy.

Why
---
decide() in decision_policy.py estimates each action's value with two shortcuts:
  * after our raise, an opponent re-raise is treated as a call;
  * after a call, the hand is assumed to go straight to showdown, ignoring the
    betting still to come (and the public card, if it is not out yet).
This module removes both by searching the whole rest of the hand.

How
---
The rest of a Leduc hand is tiny (at most 2 raises per round, 2 rounds, one
public card), so we can search all of it:
  * our decision nodes  : take the best action (max);
  * opponent nodes      : average over its actions, using the opponent model;
  * public-card node    : average over the cards that can still come;
  * end of the hand     : chips won or lost, averaged over the opponent's
                          possible cards.
The opponent's hand is a probability distribution (its "range") over the cards
it could hold. To turn the model's action frequencies for a betting context into
card-by-card behaviour we use the same idea as decide(): a player raises with
its strongest hands, folds its weakest and plays the rest passively. Which hands
are "strongest" and "weakest" is judged against ALL hands the opponent could
hold, not the range we have narrowed down: otherwise the search would believe
that even the best hand folds when the range has been narrowed to it.
range_trust mixes this with "action unrelated to the cards", exactly as in decide().
After every opponent action the range is updated with Bayes' rule, both for the
actions already taken this hand and for those imagined in the search.

The decision depends only on (cards, actions so far, rounded opponent
estimates, range_trust), so results are cached: a steady opponent model gives
a high cache hit rate and keeps the search fast.
"""
from functools import lru_cache

from decision_policy import DECK, RAISE_AMOUNT, get_probs, opp_strength, showdown, decide

ACTIONS = ("call", "raise", "fold", "check")
ROUND_DIGITS = 2                    # estimates are rounded to this many decimals for caching


# ---------------- betting rules (mirror rlcard/games/leducholdem) ----------------
def legal(raised, player, n_raises):
    acts = ["call", "raise", "fold", "check"]
    if n_raises >= 2:
        acts.remove("raise")
    if raised[player] < max(raised):
        acts.remove("check")
    if raised[player] == max(raised):
        acts.remove("call")
    return acts


def apply(state, action):
    """state = (rnd, chips, raised, n_raises, counter, player). Returns (new_state, round_over)."""
    rnd, chips, raised, n_raises, counter, p = state
    chips, raised = list(chips), list(raised)
    if action == "call":
        d = max(raised) - raised[p]
        raised[p] += d
        chips[p] += d
        counter += 1
    elif action == "check":
        counter += 1
    elif action == "raise":
        d = max(raised) - raised[p] + RAISE_AMOUNT[rnd]
        raised[p] += d
        chips[p] += d
        n_raises += 1
        counter = 1
    new = (rnd, tuple(chips), tuple(raised), n_raises, counter, 1 - p)
    return new, counter >= 2


def next_round(state):
    rnd, chips, raised, n_raises, counter, p = state
    return (1, chips, (0, 0), 0, 0, p)        # the player after the last actor starts round 1


# ---------------- opponent behaviour card by card ----------------
def card_policy(base, probs, opp_legal, public, trust):
    """
    base  : {card: weight} - every card the opponent could hold (NOT the narrowed range);
    probs : {"fold", "passive", "raise"} for this context.
    Returns {card: {action: prob}} over the opponent's legal actions.
    """
    p_fold = probs["fold"] if "fold" in opp_legal else 0.0
    p_raise = probs["raise"] if "raise" in opp_legal else 0.0
    total = p_fold + p_raise + probs["passive"]
    p_fold, p_raise = p_fold / total, p_raise / total
    passive = "call" if "call" in opp_legal else "check"
    flat = {"raise": p_raise, "fold": p_fold, passive: 1 - p_fold - p_raise}

    mass = sum(base.values())
    out, top = {}, 0.0
    for card in sorted(base, key=lambda c: -opp_strength(c, public)):
        share = base[card] / mass
        lo, hi = top, top + share                     # this card's slice of [0, 1], strongest first
        top = hi
        r = max(0.0, min(hi, p_raise) - lo)            # overlap with the raising slice [0, p_raise)
        f = max(0.0, hi - max(lo, 1 - p_fold))         # overlap with the folding slice (1 - p_fold, 1]
        ordered = {"raise": r / share, "fold": f / share}
        ordered[passive] = max(0.0, 1 - ordered["raise"] - ordered["fold"])
        out[card] = {a: trust * ordered[a] + (1 - trust) * flat[a] for a in flat if a in opp_legal}
    return out


def base_range(hand, public):
    """Every card the opponent could hold, equally likely."""
    return {c: 1.0 for c in DECK if c != hand and c != public}


def bayes(belief, policy, action):
    new = {c: w * policy[c].get(action, 0.0) for c, w in belief.items()}
    return {c: w for c, w in new.items() if w > 1e-12}


# ---------------- search ----------------
class Search:
    def __init__(self, hand, public, me, est, trust):
        self.hand, self.public, self.me, self.est, self.trust = hand, public, me, est, trust

    def value(self, state, belief, public):
        """Expected final chip result for us (chips won minus chips put in)."""
        rnd, chips, raised, n_raises, counter, p = state
        acts = legal(raised, p, n_raises)
        if p == self.me:
            if "check" in acts:
                acts.remove("fold")
            return max(self.after(state, a, belief, public) for a in acts)
        facing = raised[p] < max(raised)
        probs = get_probs(self.est, (rnd, facing))
        pol = card_policy(base_range(self.hand, public), probs, acts, public if rnd == 1 else None,
                          self.trust)
        mass = sum(belief.values())
        total = 0.0
        for a in acts:
            new_belief = bayes(belief, pol, a)
            p_a = sum(new_belief.values()) / mass
            if p_a > 1e-9:
                total += p_a * self.after(state, a, new_belief, public)
        return total

    def after(self, state, action, belief, public):
        rnd, chips, raised, n_raises, counter, p = state
        me, opp = self.me, 1 - self.me
        if action == "fold":
            return -chips[me] if p == me else chips[opp]
        new, over = apply(state, action)
        if not over:
            return self.value(new, belief, public)
        if rnd == 0:
            return self.deal(next_round(new), belief)
        return self.end(new, belief, public)

    def deal(self, state, belief):
        """Average over the public card. A card can come only if neither player holds it."""
        total = weight = 0.0
        for pub in DECK:
            if pub == self.hand:
                continue
            new_belief = {c: w for c, w in belief.items() if c != pub}
            w = sum(new_belief.values())
            if w > 0:
                total += w * self.value(state, new_belief, pub)
                weight += w
        return total / weight

    def end(self, state, belief, public):
        chips = state[1]
        me, opp = self.me, 1 - self.me
        mass = sum(belief.values())
        ev = 0.0
        for card, w in belief.items():
            res = showdown(self.hand, card, public)
            ev += w / mass * (chips[opp] if res == 1.0 else -chips[me] if res == 0.0 else 0.0)
        return ev


def replay(record, me, hand, public, est, trust):
    """Rebuild the betting state and the opponent's range from the actions so far."""
    sb = record[0][0] if record else me
    chips = [0, 0]
    chips[sb], chips[1 - sb] = 1, 2
    state = (0, tuple(chips), tuple(chips), 0, 0, sb)
    seen = {hand} | ({public} if public else set())
    belief = {c: 1.0 for c in DECK if c not in seen}
    for pid, action in record:
        rnd, chips_, raised, n_raises, counter, p = state
        if pid != p or action not in legal(raised, p, n_raises):
            return None, None                         # record does not match the rules
        if pid != me:
            facing = raised[p] < max(raised)
            pol = card_policy(base_range(hand, public), get_probs(est, (rnd, facing)),
                              legal(raised, p, n_raises), public if rnd == 1 else None, trust)
            belief = bayes(belief, pol, action) or belief
        if action == "fold":
            return None, None
        state, over = apply(state, action)
        if over and rnd == 0:
            state = next_round(state)
    return state, belief


def freeze(est):
    """Rounded, hashable copy of the opponent estimates (for the cache)."""
    if not est:
        return None
    ctx = est.get("by_context", {})
    return tuple(sorted((k, tuple(sorted((a, round(float(v), ROUND_DIGITS)) for a, v in p.items())))
                        for k, p in ctx.items()))


def thaw(frozen):
    return None if frozen is None else {"by_context": {k: dict(v) for k, v in frozen}}


@lru_cache(maxsize=200_000)
def _cached(hand, public, me, record, frozen_est, trust):
    est = thaw(frozen_est)
    state, belief = replay(list(record), me, hand, public, est, trust)
    if state is None:
        return None
    search = Search(hand, public, me, est, trust)
    rnd, chips, raised, n_raises, counter, p = state
    acts = legal(raised, p, n_raises)
    if "check" in acts:
        acts.remove("fold")
    return tuple((a, search.after(state, a, belief, public)) for a in acts)


def decide_lookahead(raw_obs, opp_estimates=None, action_record=None, range_trust=1.0):
    """Same inputs and outputs as decision_policy.decide(); falls back to decide() if needed."""
    hand, public = raw_obs["hand"], raw_obs.get("public_card")
    me = raw_obs.get("current_player")
    record = tuple((int(p), str(a)) for p, a in (action_record or []))
    legal_now = [str(a) for a in raw_obs["legal_actions"]]
    evs = None
    if me is not None:
        evs = _cached(hand, public, int(me), record, freeze(opp_estimates), round(float(range_trust), 2))
    if not evs or any(a not in legal_now for a, _ in evs):
        return decide(raw_obs, opp_estimates, action_record, range_trust=range_trust)
    best = max(evs, key=lambda x: x[1])[0]
    return best, {"ev": {a: round(v, 2) for a, v in evs}, "search": "lookahead"}
