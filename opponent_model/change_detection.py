"""
change_detection.py - Opponent model that notices when the opponent changes strategy.

Problem it solves
-----------------
With recency decay there is one dial: remember long (good against a steady
opponent, slow to follow a switch) or forget fast (follows a switch, but the
estimates are noisy against a steady opponent). Our decay sweep showed no
single value is best for both.

Idea
----
Keep long-term counts (little or no decay) AND a short window of the
opponent's most recent actions in each betting context. After every new
action, compare the two:
    distance = total variation distance between the recent action frequencies
               and the long-term estimate (0 = identical, 1 = completely different)
If the window is full enough (min_obs) and the distance is above `threshold`,
the opponent has probably changed strategy, so that context's long-term counts
are replaced by the recent window. Against a steady opponent the distance stays
small, so the model keeps its long memory.

Same interface as OpponentModel (observe_action, get_estimates, ...).
"""
from collections import deque

from opponent_model.opponent_model import OpponentModel


class ChangeDetectingModel(OpponentModel):

    def __init__(self, alpha=1.0, decay=1.0, window=30, threshold=0.3, min_obs=15):
        super().__init__(alpha=alpha, decay=decay)
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0, 1].")
        if not 1 <= min_obs <= window:
            raise ValueError("min_obs must be between 1 and window.")
        self.window, self.threshold, self.min_obs = window, threshold, min_obs
        self.recent = {ctx: deque(maxlen=window) for ctx in self.action_counts}
        self.resets = []                 # (observation number, context) of every detected change
        self.n_observed = 0

    def observe_action(self, action, round_number, facing_bet):
        super().observe_action(action, round_number, facing_bet)
        context = (round_number, facing_bet)
        self.recent[context].append(action)
        self.n_observed += 1
        if self.change_score(context) > self.threshold:
            self._reset_to_recent(context)

    def change_score(self, context):
        """Total variation distance between recent and long-term frequencies (0 if too few)."""
        recent = self.recent[context]
        if len(recent) < self.min_obs:
            return 0.0
        counts = self.action_counts[context]
        total = sum(counts.values())
        if total <= 0:
            return 0.0
        return 0.5 * sum(abs(recent.count(a) / len(recent) - counts[a] / total) for a in counts)

    def _reset_to_recent(self, context):
        recent = self.recent[context]
        for a in self.action_counts[context]:
            self.action_counts[context][a] = float(recent.count(a))
        self.resets.append((self.n_observed, context))

    def reset(self):
        super().reset()
        for r in self.recent.values():
            r.clear()
        self.resets, self.n_observed = [], 0
