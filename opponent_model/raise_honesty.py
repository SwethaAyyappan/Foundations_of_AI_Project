"""
raise_honesty.py - Learns how much the opponent's raises can be believed.

The decision policy assumes a raise means a strong hand. That is true for a
conservative player but false for a bluffer or a random player, and the
policy's `range_trust` setting (1 = fully believe raises, 0 = ignore them)
made a big difference in our tests: believing raises helped against the
conservative opponent and hurt badly against aggressive, maniac and random ones.

This module learns the right value for each opponent from showdowns, the only
time we fairly see the opponent's card. For every decision the opponent made
in a hand that reached showdown, we know its hand strength at that moment and
whether it raised. From that we estimate
    p_strong = P(raise | strong hand)     p_weak = P(raise | weak hand)
and set
    trust = (p_strong - p_weak) / p_strong      (clipped to 0..1)
so an opponent that raises only strong hands gets trust 1, one that raises
everything equally (random, maniac) gets trust 0, and a bluffer lands in
between. Older showdowns fade with `decay` so the value follows strategy changes.
"""
RANKS = {"J": 0, "Q": 1, "K": 2}


def hand_level(hand, public):
    """0 = weak, 1 = medium, 2 = strong (same scale as opponents.hand_strength)."""
    r = RANKS[hand[1]]
    if public is None:
        return r                                   # J weak, Q medium, K strong
    if RANKS[public[1]] == r:
        return 2                                   # pair with the public card
    return 1 if r == 2 else 0


class RaiseHonesty:

    def __init__(self, decay=0.99, prior_strong=(2.0, 1.0), prior_weak=(1.0, 2.0)):
        """Priors are (raises, non-raises) pseudo-counts; the defaults give trust 0.5."""
        if not 0 < decay <= 1:
            raise ValueError("decay must be in (0, 1].")
        self.decay = decay
        self.counts = {"strong": list(prior_strong), "weak": list(prior_weak)}

    def observe_decision(self, level, raised):
        """One opponent decision seen at showdown: hand level 0/1/2 and whether it raised."""
        for c in self.counts.values():
            c[0] *= self.decay
            c[1] *= self.decay
        key = {2: "strong", 0: "weak"}.get(level)
        if key is not None:                        # medium hands carry little information
            self.counts[key][0 if raised else 1] += 1.0

    def raise_prob(self, key):
        r, n = self.counts[key]
        return r / (r + n)

    def trust(self):
        p_strong, p_weak = self.raise_prob("strong"), self.raise_prob("weak")
        if p_strong <= 0:
            return 1.0
        return min(1.0, max(0.0, (p_strong - p_weak) / p_strong))
