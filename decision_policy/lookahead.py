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

# Use a package-relative import. This module is normally imported as
# decision_policy.lookahead from the project root.
from .decision_policy import (
    DECK,
    RAISE_AMOUNT,
    get_probs,
    opp_strength,
    showdown,
    decide,
)

ACTIONS = ("call", "raise", "fold", "check")
ROUND_DIGITS = 2  # estimates are rounded to this many decimals for caching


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
    """Apply an action.

    state = (round, chips, raised, n_raises, counter, player).
    Returns (new_state, round_over).
    """
    rnd, chips, raised, n_raises, counter, player = state
    chips, raised = list(chips), list(raised)

    if action == "call":
        amount = max(raised) - raised[player]
        raised[player] += amount
        chips[player] += amount
        counter += 1
    elif action == "check":
        counter += 1
    elif action == "raise":
        amount = max(raised) - raised[player] + RAISE_AMOUNT[rnd]
        raised[player] += amount
        chips[player] += amount
        n_raises += 1
        counter = 1
    elif action != "fold":
        raise ValueError(f"Unknown action: {action}")

    new_state = (
        rnd,
        tuple(chips),
        tuple(raised),
        n_raises,
        counter,
        1 - player,
    )
    return new_state, counter >= 2


def next_round(state):
    """Start round 1; the player after the last actor acts first."""
    rnd, chips, raised, n_raises, counter, player = state
    return (1, chips, (0, 0), 0, 0, player)


# ---------------- opponent behaviour card by card ----------------
def card_policy(base, probs, opp_legal, public, trust):
    """
    Build an opponent action policy conditioned on its possible private card.

    base:
        {card: weight} for every card the opponent could hold (not the
        already-narrowed belief range).
    probs:
        {"fold": p, "passive": p, "raise": p} for this context.
    Returns:
        {card: {legal_action: probability}}.
    """
    if not base:
        return {}

    passive = "call" if "call" in opp_legal else "check"

    p_fold = probs.get("fold", 0.0) if "fold" in opp_legal else 0.0
    p_raise = probs.get("raise", 0.0) if "raise" in opp_legal else 0.0
    p_passive = probs.get("passive", 0.0)

    total = p_fold + p_raise + p_passive
    if total <= 0:
        p_fold, p_raise, p_passive = 0.0, 0.0, 1.0
    else:
        p_fold /= total
        p_raise /= total
        p_passive /= total

    flat = {
        "raise": p_raise,
        "fold": p_fold,
        passive: p_passive,
    }

    mass = sum(base.values())
    if mass <= 0:
        return {}

    out = {}
    top = 0.0

    # Strongest cards occupy the first part of the [0, 1] interval.
    for card in sorted(base, key=lambda c: -opp_strength(c, public)):
        share = base[card] / mass
        if share <= 0:
            continue

        lo, hi = top, top + share
        top = hi

        # Strong hands raise; weakest hands fold.
        raise_overlap = max(0.0, min(hi, p_raise) - lo)
        fold_overlap = max(0.0, hi - max(lo, 1 - p_fold))

        ordered = {
            "raise": raise_overlap / share,
            "fold": fold_overlap / share,
        }
        ordered[passive] = max(
            0.0, 1.0 - ordered["raise"] - ordered["fold"]
        )

        out[card] = {
            action: (
                trust * ordered[action]
                + (1.0 - trust) * flat[action]
            )
            for action in flat
            if action in opp_legal
        }

    return out


def base_range(hand, public):
    """Return all cards the opponent could hold, equally likely."""
    return {card: 1.0 for card in DECK if card != hand and card != public}


def bayes(belief, policy, action):
    """Update an opponent-card belief after observing its action."""
    new_belief = {
        card: weight * policy.get(card, {}).get(action, 0.0)
        for card, weight in belief.items()
    }
    return {
        card: weight
        for card, weight in new_belief.items()
        if weight > 1e-12
    }


# ---------------- search ----------------
class Search:
    def __init__(self, hand, public, me, est, trust):
        self.hand = hand
        self.public = public
        self.me = me
        self.est = est
        self.trust = trust

    def value(self, state, belief, public):
        """Expected final chip result for us (chips won minus chips put in)."""
        rnd, chips, raised, n_raises, counter, player = state
        acts = legal(raised, player, n_raises)

        if player == self.me:
            if "check" in acts and "fold" in acts:
                acts.remove("fold")
            return max(
                self.after(state, action, belief, public)
                for action in acts
            )

        facing = raised[player] < max(raised)
        probs = get_probs(self.est, (rnd, facing))
        policy = card_policy(
            base_range(self.hand, public),
            probs,
            acts,
            public if rnd == 1 else None,
            self.trust,
        )

        mass = sum(belief.values())
        if mass <= 0:
            return 0.0

        total_value = 0.0
        for action in acts:
            new_belief = bayes(belief, policy, action)
            action_mass = sum(new_belief.values())
            action_probability = action_mass / mass

            if action_probability > 1e-9:
                total_value += action_probability * self.after(
                    state, action, new_belief, public
                )

        return total_value

    def after(self, state, action, belief, public):
        rnd, chips, raised, n_raises, counter, player = state
        me, opponent = self.me, 1 - self.me

        if action == "fold":
            return -chips[me] if player == me else chips[opponent]

        new_state, round_over = apply(state, action)

        if not round_over:
            return self.value(new_state, belief, public)

        if rnd == 0:
            return self.deal(next_round(new_state), belief)

        return self.end(new_state, belief, public)

    def deal(self, state, belief):
        """Average over public cards not held by either player."""
        total_value = 0.0
        total_weight = 0.0

        for public_card in DECK:
            if public_card == self.hand:
                continue

            new_belief = {
                card: weight
                for card, weight in belief.items()
                if card != public_card
            }
            weight = sum(new_belief.values())

            if weight > 0:
                total_value += weight * self.value(
                    state, new_belief, public_card
                )
                total_weight += weight

        if total_weight <= 0:
            return 0.0

        return total_value / total_weight

    def end(self, state, belief, public):
        chips = state[1]
        me, opponent = self.me, 1 - self.me
        mass = sum(belief.values())

        if mass <= 0:
            return 0.0

        expected_value = 0.0
        for card, weight in belief.items():
            result = showdown(self.hand, card, public)
            payoff = (
                chips[opponent]
                if result == 1.0
                else -chips[me]
                if result == 0.0
                else 0.0
            )
            expected_value += (weight / mass) * payoff

        return expected_value


def replay(record, me, hand, public, est, trust):
    """Rebuild betting state and opponent range from actions already observed."""
    small_blind = record[0][0] if record else me

    chips = [0, 0]
    chips[small_blind] = 1
    chips[1 - small_blind] = 2

    state = (0, tuple(chips), tuple(chips), 0, 0, small_blind)

    seen_cards = {hand} | ({public} if public else set())
    belief = {
        card: 1.0
        for card in DECK
        if card not in seen_cards
    }

    for player_id, action in record:
        rnd, chips_now, raised, n_raises, counter, player = state

        if (
            player_id != player
            or action not in legal(raised, player, n_raises)
        ):
            return None, None

        if player_id != me:
            facing = raised[player] < max(raised)
            opponent_policy = card_policy(
                base_range(hand, public),
                get_probs(est, (rnd, facing)),
                legal(raised, player, n_raises),
                public if rnd == 1 else None,
                trust,
            )
            updated_belief = bayes(belief, opponent_policy, action)
            if updated_belief:
                belief = updated_belief

        if action == "fold":
            return None, None

        state, round_over = apply(state, action)
        if round_over and rnd == 0:
            state = next_round(state)

    return state, belief


def freeze(est):
    """Return a rounded, hashable copy of opponent estimates for caching."""
    if not est:
        return None

    contexts = est.get("by_context", {})
    overall = est.get("overall")

    frozen_contexts = tuple(
        sorted(
            (
                context,
                tuple(
                    sorted(
                        (action, round(float(probability), ROUND_DIGITS))
                        for action, probability in probabilities.items()
                    )
                ),
            )
            for context, probabilities in contexts.items()
        )
    )

    frozen_overall = (
        tuple(
            sorted(
                (action, round(float(probability), ROUND_DIGITS))
                for action, probability in overall.items()
            )
        )
        if overall
        else None
    )

    return frozen_contexts, frozen_overall


def thaw(frozen):
    """Restore cached opponent estimates to the dictionary format."""
    if frozen is None:
        return None

    frozen_contexts, frozen_overall = frozen

    return {
        "by_context": {
            context: dict(probabilities)
            for context, probabilities in frozen_contexts
        },
        "overall": (
            dict(frozen_overall)
            if frozen_overall is not None
            else None
        ),
    }


@lru_cache(maxsize=200_000)
def _cached(hand, public, me, record, frozen_est, trust):
    estimates = thaw(frozen_est)

    state, belief = replay(
        list(record), me, hand, public, estimates, trust
    )
    if state is None:
        return None

    search = Search(hand, public, me, estimates, trust)

    rnd, chips, raised, n_raises, counter, player = state
    actions = legal(raised, player, n_raises)

    if "check" in actions and "fold" in actions:
        actions.remove("fold")

    return tuple(
        (action, search.after(state, action, belief, public))
        for action in actions
    )


def decide_lookahead(
    raw_obs,
    opp_estimates=None,
    action_record=None,
    range_trust=1.0,
):
    """Same inputs and outputs as decision_policy.decide(); falls back if needed."""
    hand = raw_obs["hand"]
    public = raw_obs.get("public_card")
    me = raw_obs.get("current_player")
    record = tuple(
        (int(player), str(action))
        for player, action in (action_record or [])
    )
    legal_now = [str(action) for action in raw_obs["legal_actions"]]

    expected_values = None
    if me is not None:
        expected_values = _cached(
            hand,
            public,
            int(me),
            record,
            freeze(opp_estimates),
            round(float(range_trust), 2),
        )

    if (
        not expected_values
        or any(action not in legal_now for action, _ in expected_values)
    ):
        return decide(
            raw_obs,
            opp_estimates,
            action_record,
            range_trust=range_trust,
        )

    best_action = max(expected_values, key=lambda item: item[1])[0]

    return best_action, {
        "ev": {
            action: round(value, 2)
            for action, value in expected_values
        },
        "search": "lookahead",
    }
