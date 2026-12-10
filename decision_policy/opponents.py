"""
opponents.py - Scripted opponents for testing the agent in Leduc Hold'em (RLCard).

Three fixed strategies. They never learn or change, so they are a known
benchmark for the adaptive agent:
  AggressiveAgent   : raises most hands (lots of bluffs), rarely folds
  ConservativeAgent : raises only strong hands, folds weak hands to a bet
  RandomAgent       : picks uniformly among the legal actions
  CallingStation    : almost never folds or raises, just calls and checks
  ManiacAgent       : raises whenever it can, whatever its cards
  RandomProfileAgent: picks one of the scripted profiles at random per match
  CFRAgent          : near-optimal (Nash equilibrium) player trained with CFR+
                      by train_cfr.py; the strongest opponent, used to check
                      that adapting does not make our agent exploitable
Plus SwitchingAgent, which changes between scripted strategies every `period`
hands, to test how quickly the adaptive agent notices a change of strategy.
All of them use raw action strings (use_raw = True) and only pick legal actions.
"""
import json
import os

import numpy as np

RANKS = {"J": 0, "Q": 1, "K": 2}


def hand_strength(raw_obs):
    """0 = weak, 1 = medium, 2 = strong, judged from the player's own cards."""
    hand, public = raw_obs["hand"], raw_obs.get("public_card")
    r = RANKS[hand[1]]
    if public is None:              # before the public card: J weak, Q medium, K strong
        return r
    if RANKS[public[1]] == r:       # pair with the public card
        return 2
    return 1 if r == 2 else 0       # K high is medium, anything lower is weak


def choose(legal, *preferences):
    """First preferred action that is legal (falls back to any legal action)."""
    for action in preferences:
        if action in legal:
            return action
    return legal[0]


class ScriptedAgent:
    """Base class: plugs into RLCard like any other agent."""
    use_raw = True
    name = "scripted"

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def act(self, raw_obs, legal):
        raise NotImplementedError

    def step(self, state):
        raw_obs = state["raw_obs"]
        legal = [str(a) for a in raw_obs["legal_actions"]]
        return self.act(raw_obs, legal)

    def eval_step(self, state):
        return self.step(state), {}


class AggressiveAgent(ScriptedAgent):
    """Raises strong hands always and everything else `bluff_rate` of the time."""
    name = "aggressive"

    def __init__(self, seed=None, bluff_rate=0.7):
        super().__init__(seed)
        self.bluff_rate = bluff_rate

    def act(self, raw_obs, legal):
        strength = hand_strength(raw_obs)
        if strength == 2 or self.rng.random() < self.bluff_rate:
            return choose(legal, "raise", "call", "check")
        if "call" in legal and strength == 0 and self.rng.random() < 0.1:
            return "fold"                       # folds only rarely
        return choose(legal, "call", "check")


class ConservativeAgent(ScriptedAgent):
    """Raises only strong hands, calls medium hands, folds weak hands to a bet."""
    name = "conservative"

    def act(self, raw_obs, legal):
        strength = hand_strength(raw_obs)
        if strength == 2:
            return choose(legal, "raise", "call", "check")
        if "call" in legal:                     # facing a bet
            return "call" if strength == 1 else "fold"
        return choose(legal, "check", "call")


class RandomAgent(ScriptedAgent):
    """Uniformly random legal action (written here to avoid RLCard's torch import)."""
    name = "random"

    def act(self, raw_obs, legal):
        return str(self.rng.choice(legal))


class CallingStation(ScriptedAgent):
    """Calls or checks nearly every time; raises only strong hands, rarely."""
    name = "calling_station"

    def __init__(self, seed=None, raise_rate=0.1):
        super().__init__(seed)
        self.raise_rate = raise_rate

    def act(self, raw_obs, legal):
        if hand_strength(raw_obs) == 2 and self.rng.random() < self.raise_rate:
            return choose(legal, "raise", "call", "check")
        return choose(legal, "call", "check")


class ManiacAgent(ScriptedAgent):
    """Raises whenever raising is legal, otherwise calls. Never folds."""
    name = "maniac"

    def act(self, raw_obs, legal):
        return choose(legal, "raise", "call", "check")


PROFILES = {
    "aggressive": AggressiveAgent,
    "conservative": ConservativeAgent,
    "random": RandomAgent,
    "calling_station": CallingStation,
    "maniac": ManiacAgent,
}


class RandomProfileAgent(ScriptedAgent):
    """
    Picks one scripted profile at random when it is created and plays it for
    the whole match, so the agent has to work out which profile it is facing.
    The chosen profile is in .profile (useful for checking results).
    """
    name = "random_profile"

    def __init__(self, seed=None, profiles=None):
        super().__init__(seed)
        names = sorted(profiles or PROFILES)
        self.profile = str(self.rng.choice(names))
        self.inner = PROFILES[self.profile](seed=seed)

    def act(self, raw_obs, legal):
        return self.inner.act(raw_obs, legal)


CFR_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cfr_strategy.json")
_SYMBOL = {"call": "c", "check": "k", "raise": "r", "fold": "f"}


def betting_history(action_record, me):
    """The betting so far as a string like 'crc/kr' ('/' = public card dealt), as in train_cfr.py."""
    # Relative import is required when this module is loaded as
    # decision_policy.opponents from the project root.
    from .lookahead import apply, next_round, legal

    small_blind = action_record[0][0] if action_record else me
    chips = [0, 0]
    chips[small_blind], chips[1 - small_blind] = 1, 2
    state, history = (0, tuple(chips), tuple(chips), 0, 0, small_blind), ""

    for player_id, action in action_record:
        action = str(action)
        rnd = state[0]
        history += _SYMBOL[action]
        state, round_over = apply(state, action)
        if round_over and rnd == 0:
            state, history = next_round(state), history + "/"

    return history


class CFRAgent(ScriptedAgent):
    """Plays the CFR+ strategy from cfr_strategy.json (run train_cfr.py to create it)."""
    name = "cfr"
    _strategy = None

    def __init__(self, seed=None, path=CFR_FILE):
        super().__init__(seed)
        if CFRAgent._strategy is None:
            with open(path, encoding="utf-8") as f:
                CFRAgent._strategy = json.load(f)["strategy"]

    def step(self, state):
        raw_obs = state["raw_obs"]
        legal = [str(a) for a in raw_obs["legal_actions"]]
        hand, public = raw_obs["hand"], raw_obs.get("public_card")
        history = betting_history(
            state.get("action_record") or [],
            raw_obs["current_player"],
        )
        key = f"{hand[1]}|{public[1] if public else '-'}|{history}"
        probs = {
            action: probability
            for action, probability in self._strategy.get(key, {}).items()
            if action in legal
        }
        total = sum(probs.values())

        if total <= 0:  # unseen situation: any legal action
            return str(self.rng.choice(legal))

        actions = list(probs)
        return str(
            self.rng.choice(
                actions,
                p=[probs[action] / total for action in actions],
            )
        )

    def act(self, raw_obs, legal):
        raise NotImplementedError("CFRAgent needs the action record; it overrides step()")


class SwitchingAgent(ScriptedAgent):
    """
    Plays phases[0] for `period` hands, then phases[1], and so on (cycling).
    The game loop must call start_hand() once before every hand, because an
    agent cannot always tell from its own turns when a new hand begins (it may
    never act in a hand where the other player folds first).
    """
    name = "switching"

    def __init__(self, phases, period):
        super().__init__()
        self.phases, self.period, self.hands_started = list(phases), period, 0

    def start_hand(self):
        self.hands_started += 1

    @property
    def current(self):
        return self.phases[((self.hands_started - 1) // self.period) % len(self.phases)]

    def act(self, raw_obs, legal):
        return self.current.act(raw_obs, legal)
