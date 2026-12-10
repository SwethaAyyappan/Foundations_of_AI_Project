"""
game.py - Game engine for the Leduc Hold'em UI: you against the adaptive AI.

Kept separate from the Streamlit page (app.py) so the display can be swapped
without touching the game logic. The AI is the same agent as in the evaluation
(decision_policy/evaluate.py): look-ahead search, Bayesian opponent model with
change detection, and raise trust learned from showdowns. Its opponent model
starts empty and learns from YOUR play, hand after hand.

Player 0 is always the human, player 1 the AI. RLCard picks who acts first
(the small blind) at random each hand.
"""
from dataclasses import dataclass, field

import numpy as np
import rlcard

from decision_policy.decision_policy import decide, get_probs, label_actions
from decision_policy.evaluate import FullModel, PolicyAgent
from opponent_model.raise_honesty import hand_level
from ui.bayes import card_belief_steps, context_posterior, honesty_posterior

HUMAN, AI = 0, 1
SUITS = {"S": "♠", "H": "♥"}
CONTEXT_NAMES = {
    (0, True): "Round 1 · facing a bet",
    (0, False): "Round 1 · no bet",
    (1, True): "Round 2 · facing a bet",
    (1, False): "Round 2 · no bet",
}


def card_label(card):
    """'HK' -> 'K♥'."""
    return f"{card[1]}{SUITS.get(card[0], card[0])}" if card else "?"


@dataclass
class Decision:
    """One AI decision and why it made it."""
    round: int
    action: str
    ev: dict                     # expected chips for every legal action
    win_chance: float            # share of the pot it expects at showdown
    trust: float                 # how much it believed your raises
    belief_steps: list = field(default_factory=list)   # [(label, {"J","Q","K": p})] about your card


@dataclass
class HandResult:
    number: int
    human_card: str
    ai_card: str
    public_card: str
    actions: list                # [(player, action), ...]
    human_chips: float           # chips the human won (negative = lost)
    showdown: bool
    decisions: list = field(default_factory=list)
    updates: list = field(default_factory=list)     # action-model updates from your actions
    resets: list = field(default_factory=list)      # situations where a change of style was detected
    evidence: list = field(default_factory=list)    # your decisions the raise model learned from
    honesty_before: dict = field(default_factory=dict)
    honesty_after: dict = field(default_factory=dict)


class Match:
    """A running match. Create one, call new_hand(), then act() on your turns."""

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.env = rlcard.make("leduc-holdem", config={"seed": int(self.rng.integers(1 << 30))})
        self.model = FullModel()
        self.agent = PolicyAgent(self.model, auto_trust=True, lookahead=True)
        self.history = []            # finished HandResults
        self.decisions = []          # AI decisions in the current hand
        self.hand_over = True
        self.timeline = [self._snapshot()]   # the model's posteriors before any hand, then after each

    # ---------------- playing ----------------
    def new_hand(self):
        self.env.reset()
        self.decisions, self.hand_over = [], False
        self._advance()

    def act(self, action):
        """Your action; must be one of legal_actions()."""
        if self.hand_over or self.env.get_player_id() != HUMAN:
            raise RuntimeError("It is not your turn.")
        if action not in self.legal_actions():
            raise ValueError(f"Illegal action: {action}")
        self.env.step(action, raw_action=True)
        self._advance()

    def _advance(self):
        """Let the AI play until it is your turn or the hand is over."""
        while not self.env.is_over() and self.env.get_player_id() == AI:
            state = self.env.get_state(AI)
            action, info = self.agent.eval_step(state)
            self.decisions.append(self._explain(state, action, info))
            self.env.step(action, raw_action=True)
        if self.env.is_over():
            self._finish_hand()

    def _explain(self, state, action, info):
        raw = state["raw_obs"]
        # decide() gives the AI's win chance against your estimated range
        estimates, record = self.model.get_estimates(), state.get("action_record") or []
        _, simple = decide(raw, estimates, record, range_trust=self.agent.range_trust)
        steps = card_belief_steps(record, AI, raw["hand"], raw.get("public_card"), estimates,
                                  self.agent.range_trust)
        return Decision(round=0 if raw.get("public_card") is None else 1, action=str(action),
                        ev=dict(info.get("ev", {})), win_chance=float(simple["equity"]),
                        trust=float(self.agent.range_trust), belief_steps=steps)

    def _finish_hand(self):
        self.hand_over = True
        record = list(self.env.action_recorder)
        info = self.env.get_perfect_information()
        human_card, public = info["hand_cards"][HUMAN], info["public_card"]
        showdown = all(str(a) != "fold" for _, a in record)
        chips = float(self.env.get_payoffs()[HUMAN]) * self.env.game.big_blind

        # The AI learns from what you did (same steps as model.update(record, HUMAN)),
        # recording each Bayesian update so the page can show it.
        updates, resets = [], []
        for pid, action, rnd, facing in label_actions(record):
            ctx = (rnd, facing)
            if pid != HUMAN or action not in self.model.action_counts[ctx]:
                continue
            before = self.model.get_context_probabilities(ctx)[action]
            n_resets = len(self.model.resets)
            self.model.observe_action(action, rnd, facing)
            if len(self.model.resets) > n_resets:
                resets.append(ctx)
            updates.append({"context": ctx, "action": action, "before": before,
                            "after": self.model.get_context_probabilities(ctx)[action]})

        # ...and from your card, only if it was shown (same loop as FullModel.observe_showdown)
        evidence, honesty_before = [], honesty_posterior(self.model.honesty)
        if showdown:
            raises_this_round, current_round = 0, 0
            for pid, action, rnd, facing in label_actions(record):
                if rnd != current_round:
                    raises_this_round, current_round = 0, rnd
                if pid == HUMAN and raises_this_round < 2:
                    level = hand_level(human_card, public if rnd == 1 else None)
                    evidence.append({"round": rnd, "level": level, "raised": action == "raise"})
                if action == "raise":
                    raises_this_round += 1
            self.model.observe_showdown(record, HUMAN, human_card, public)

        self.history.append(HandResult(
            number=len(self.history) + 1, human_card=human_card,
            ai_card=info["hand_cards"][AI], public_card=public,
            actions=[(int(p), str(a)) for p, a in record], human_chips=chips,
            showdown=showdown, decisions=list(self.decisions), updates=updates, resets=resets,
            evidence=evidence, honesty_before=honesty_before,
            honesty_after=honesty_posterior(self.model.honesty)))
        self.timeline.append(self._snapshot())

    def _snapshot(self):
        return {"contexts": {ctx: context_posterior(self.model, ctx) for ctx in CONTEXT_NAMES},
                "honesty": honesty_posterior(self.model.honesty)}

    # ---------------- what the page shows ----------------
    def your_turn(self):
        return not self.hand_over and self.env.get_player_id() == HUMAN

    def legal_actions(self):
        return [str(a) for a in self.env.get_state(HUMAN)["raw_obs"]["legal_actions"]]

    def table(self):
        """Cards and chips of the current (or just finished) hand, from your point of view."""
        game = self.env.game
        public = game.public_card.get_index() if game.public_card else None
        return {
            "your_card": game.players[HUMAN].hand.get_index(),
            "ai_card": game.players[AI].hand.get_index(),
            "public_card": public,
            "your_bet": game.players[HUMAN].in_chips,
            "ai_bet": game.players[AI].in_chips,
            "pot": sum(p.in_chips for p in game.players),
            "actions": [(int(p), str(a)) for p, a in self.env.action_recorder],
        }

    def score(self):
        """Your total chips won and the running total after each hand."""
        totals = np.cumsum([h.human_chips for h in self.history]) if self.history else np.array([])
        return float(totals[-1]) if len(totals) else 0.0, totals.tolist()

    def read_on_you(self):
        """The AI's current model of you: action frequencies per situation, and raise trust."""
        estimates = self.model.get_estimates()
        counts = self.model.get_action_counts()
        rows = []
        for ctx, name in CONTEXT_NAMES.items():
            p = get_probs(estimates, ctx)
            rows.append({"situation": name, "seen": sum(counts[ctx].values()),
                         "fold": p["fold"], "check/call": p["passive"], "raise": p["raise"]})
        honesty = self.model.honesty
        return {"contexts": rows, "trust": float(self.model.raise_trust()),
                "raise_strong": float(honesty.raise_prob("strong")),
                "raise_weak": float(honesty.raise_prob("weak")),
                "resets": len(self.model.resets)}

    def your_style(self):
        """How you have actually played so far (share of your actions)."""
        counts = {"fold": 0, "check": 0, "call": 0, "raise": 0}
        for hand in self.history:
            for pid, action in hand.actions:
                if pid == HUMAN:
                    counts[action] += 1
        return counts


def describe_trust(read):
    """Plain-language reason for the trust value, from read_on_you()."""
    trust, strong, weak = read["trust"], read["raise_strong"], read["raise_weak"]
    if trust >= 0.75:
        return "believes your raises: you seem to raise only with strong hands"
    if strong < 0.35 and weak < 0.35:
        return "can't read much into a raise: you rarely raise, even with strong hands"
    if trust >= 0.4:
        return "is unsure whether your raises mean a strong hand"
    return "has stopped believing your raises: you raise weak hands almost as often as strong ones"


__all__ = ["Match", "HandResult", "Decision", "card_label", "describe_trust", "label_actions",
           "CONTEXT_NAMES", "HUMAN", "AI"]
