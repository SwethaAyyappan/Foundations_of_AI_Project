"""
evaluate.py - Plots and tables comparing the adaptive agent with the fixed-strategy
baseline in Leduc Hold'em (RLCard).

Matchups
  aggressive, conservative, random      : fixed scripted opponents
  calling_station, maniac               : extreme fixed opponents
  random_profile                        : one of the five profiles, picked at random per seed
  cfr                                   : near-optimal CFR+ player (cfr_strategy.json)
  aggressive->conservative              : switches strategy once, halfway through
  conservative->aggressive              : switches strategy once, halfway through
  periodic switching                    : alternates the two every `period` hands

Both agents play exactly the same deals (same environment seed, seats swapped
every hand), so the difference between them is a paired comparison. Every
matchup is repeated over several seeds; confidence intervals are 95% t-intervals
over the per-seed averages.

Outputs (written to ../results/)
  tables.md                    every table below in Markdown, ready for the report
  summary.csv                  payoff per hand by opponent, both agents, 95% CI, difference
  actions.csv                  how often each agent folds / checks / calls / raises
  switching.csv                payoff right after each strategy switch vs once settled
  fig1_payoff_by_opponent.png  average payoff per opponent (bar chart with CIs)
  fig2_learning_curves.png     rolling payoff over the match vs the fixed opponents
  fig3_strategy_switching.png  rolling payoff around strategy switches
  fig4_model_tracking.png      opponent-model estimates vs the opponent's real behaviour

Run from the project root:
      python -m decision_policy.evaluate                        (2000 hands x 5 seeds per matchup)
      python -m decision_policy.evaluate --hands 500 --seeds 3  (quicker)

Opponent models (--model)
  bayes       : the team's Bayesian model (opponent_model/opponent_model.py) with
                Laplace smoothing and recency weighting; --decay sets how fast old
                observations fade (1.0 = never forget). This is the default.
  change      : the Bayesian model plus change detection
                (opponent_model/change_detection.py): long memory, but resets a
                betting context when the opponent's recent actions clearly differ.
  placeholder : the simple counting model from run_games.py, which never forgets.

Raise trust (--trust)
  auto  : the agent learns from showdowns how much the opponent's raises mean
          (opponent_model/raise_honesty.py) and sets the policy's range_trust
          from that before every decision. This is the default.
  fixed : range_trust stays at --range-trust (default 1 = always believe raises).

Policy (--policy), used by both agents so the comparison stays fair
  lookahead : searches the whole rest of the hand (decision_policy/lookahead.py).
              This is the default.
  simple    : the original one-step EV policy (decide() in decision_policy.py).

  python -m decision_policy.evaluate --decay-sweep   also compares several decay values
                                                     (fig5_decay_sweep.png, decay_sweep.csv)
"""
import argparse
import csv
import os
import warnings
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rlcard

from decision_policy.decision_policy import AdaptivePolicyAgent, get_probs, label_actions
from decision_policy.lookahead import decide_lookahead
from decision_policy.opponents import (AggressiveAgent, CallingStation, CFRAgent, ConservativeAgent,
                                       ManiacAgent, RandomAgent, RandomProfileAgent, SwitchingAgent)
from decision_policy.run_games import FixedStrategyAgent, LegalityCheck, PlaceholderModel
from opponent_model.opponent_model import OpponentModel
from opponent_model.change_detection import ChangeDetectingModel
from opponent_model.raise_honesty import RaiseHonesty, hand_level


class GameLoopAdapter:
    """
    Connects an opponent model to the game loop: it receives a whole hand's
    action record after the hand, labels every action with its
    (round, facing_bet) context using the same label_actions() as the policy,
    and passes the opponent's actions to observe_action().
    """
    def update(self, action_record, opp_id):
        for pid, action, rnd, facing in label_actions(action_record):
            if pid == opp_id and action in self.action_counts[(rnd, facing)]:
                self.observe_action(action, rnd, facing)


class BayesianModel(GameLoopAdapter, OpponentModel):
    """The team's Bayesian model (Laplace smoothing + recency decay)."""


class ChangeModel(GameLoopAdapter, ChangeDetectingModel):
    """The Bayesian model with change detection."""


class FullModel(ChangeModel):
    """Change detection plus raise honesty learned from showdowns."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.honesty = RaiseHonesty()

    def observe_showdown(self, action_record, opp_id, opp_hand, public_card):
        """Called only when the hand reached showdown, so the opponent's card is fair to use."""
        raises_this_round, current_round = 0, 0
        for pid, action, rnd, facing in label_actions(action_record):
            if rnd != current_round:
                raises_this_round, current_round = 0, rnd
            if pid == opp_id and raises_this_round < 2:          # raising was legal
                level = hand_level(opp_hand, public_card if rnd == 1 else None)
                self.honesty.observe_decision(level, action == "raise")
            if action == "raise":
                raises_this_round += 1

    def raise_trust(self):
        return self.honesty.trust()


class PolicyAgent(AdaptivePolicyAgent):
    """
    The adaptive agent with the options of this evaluation:
      auto_trust : set range_trust from the model's learned raise honesty before every decision
      lookahead  : use the look-ahead search instead of the one-step policy
    """
    def __init__(self, opponent_model, auto_trust=False, lookahead=False, range_trust=1.0):
        super().__init__(opponent_model, range_trust=range_trust)
        self.auto_trust, self.lookahead = auto_trust, lookahead

    def _decide(self, state, temperature):
        if self.auto_trust:
            self.range_trust = self.opponent_model.raise_trust()
        if self.lookahead:
            return decide_lookahead(state["raw_obs"], self._estimates(), state.get("action_record"),
                                    range_trust=self.range_trust)
        return super()._decide(state, temperature)


class FixedLookaheadAgent(FixedStrategyAgent):
    """The fixed baseline with the look-ahead search (estimates still never change)."""
    def _decide(self, state, temperature):
        return decide_lookahead(state["raw_obs"], self._estimates(), state.get("action_record"),
                                range_trust=self.range_trust)


MAKE_AGENT = AdaptivePolicyAgent               # set from --trust / --policy in main()
MAKE_FIXED = FixedStrategyAgent


DEFAULT_DECAY = 0.95
DECAYS = (1.0, 0.995, 0.99, 0.98, 0.95, 0.9)       # values tried by --decay-sweep
MODEL = lambda: BayesianModel(decay=DEFAULT_DECAY)  # set from --model / --decay in main()
AGENTS = ("fixed", "adaptive")
COLORS = {"fixed": "#8c8c8c", "adaptive": "#1f6fb4"}
ACTIONS = ("fold", "check", "call", "raise")
# contexts tracked in fig 4: (round, facing_bet) and the action whose frequency we follow
TRACKED = {"raise_unbet": ((0, False), "raise"), "fold_vs_bet": ((0, True), "fold")}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


# ---------------- matchups ----------------
def matchups(n_hands, period):
    half = n_hands // 2
    return {
        "aggressive": (lambda s: AggressiveAgent(seed=s), []),
        "conservative": (lambda s: ConservativeAgent(seed=s), []),
        "random": (lambda s: RandomAgent(seed=s), []),
        "calling_station": (lambda s: CallingStation(seed=s), []),
        "maniac": (lambda s: ManiacAgent(seed=s), []),
        "random_profile": (lambda s: RandomProfileAgent(seed=s), []),
        "cfr": (lambda s: CFRAgent(seed=s), []),
        "aggressive->conservative": (
            lambda s: SwitchingAgent([AggressiveAgent(seed=s), ConservativeAgent(seed=s)], half), [half]),
        "conservative->aggressive": (
            lambda s: SwitchingAgent([ConservativeAgent(seed=s), AggressiveAgent(seed=s)], half), [half]),
        f"periodic (every {period})": (
            lambda s: SwitchingAgent([AggressiveAgent(seed=s), ConservativeAgent(seed=s)], period),
            list(range(period, n_hands, period))),
    }


FIXED_OPPONENTS = ("aggressive", "conservative", "random", "calling_station", "maniac", "random_profile",
                   "cfr")


# ---------------- game loop with per-hand logging ----------------
def play_logged(agent, opponent, n_hands, seed, model=None):
    """
    Same game loop as run_games.play(), but keeps a record of every hand:
      payoff[i]                agent's payoff in hand i
      actions                  Counter of the agent's actions
      est[key][i]              model estimate after hand i (NaN without a model)
      seen[key], hit[key]      per hand: how often the opponent acted in the tracked
                               context, and how often it chose the tracked action
    """
    env = rlcard.make("leduc-holdem", config={"seed": seed})
    log = {"payoff": np.zeros(n_hands), "actions": Counter(),
           "est": {k: np.full(n_hands, np.nan) for k in TRACKED},
           "seen": {k: np.zeros(n_hands) for k in TRACKED},
           "hit": {k: np.zeros(n_hands) for k in TRACKED},
           "trust": np.full(n_hands, np.nan)}
    for i in range(n_hands):
        seat = i % 2
        seats = [None, None]
        seats[seat], seats[1 - seat] = LegalityCheck(agent), LegalityCheck(opponent)
        env.set_agents(seats)
        if hasattr(opponent, "start_hand"):
            opponent.start_hand()
        trajectories, payoffs = env.run(is_training=False)
        if abs(sum(payoffs)) > 1e-9:
            raise RuntimeError(f"hand {i}: payoffs do not sum to zero: {payoffs}")
        log["payoff"][i] = payoffs[seat]
        record = getattr(env, "action_recorder", None) or trajectories[seat][-1]["action_record"]
        for pid, action, rnd, facing in label_actions(record):
            if pid == seat:
                log["actions"][str(action)] += 1
                continue
            for key, (ctx, act) in TRACKED.items():
                if (rnd, facing) == ctx:
                    log["seen"][key][i] += 1
                    log["hit"][key][i] += str(action) == act
        if model is not None:
            model.update(record, 1 - seat)
            reached_showdown = all(str(a) != "fold" for _, a in record)
            if reached_showdown and hasattr(model, "observe_showdown"):
                info = env.get_perfect_information()
                model.observe_showdown(record, 1 - seat, info["hand_cards"][1 - seat], info["public_card"])
            if hasattr(model, "raise_trust"):
                log["trust"][i] = model.raise_trust()
            estimates = model.get_estimates()
            for key, (ctx, act) in TRACKED.items():
                probs = get_probs(estimates, ctx)
                log["est"][key][i] = probs["passive" if act in ("call", "check") else act]
    return log


def run_all(n_hands, seeds, period):
    results = {}
    for name, (make_opponent, switches) in matchups(n_hands, period).items():
        results[name] = {"switches": switches}
        for agent_name in AGENTS:
            logs = []
            for s in seeds:
                if agent_name == "fixed":
                    logs.append(play_logged(MAKE_FIXED(), make_opponent(s), n_hands, s))
                else:
                    model = MODEL()
                    logs.append(play_logged(MAKE_AGENT(model), make_opponent(s), n_hands, s, model))
            results[name][agent_name] = logs
        f = np.mean([l["payoff"].mean() for l in results[name]["fixed"]])
        a = np.mean([l["payoff"].mean() for l in results[name]["adaptive"]])
        print(f"  {name:<28} fixed {f:+.3f}   adaptive {a:+.3f}")
    return results


# ---------------- statistics ----------------
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
       9: 2.262, 10: 2.228, 15: 2.131, 20: 2.086, 30: 2.042}


def mean_ci(values):
    """Mean and half-width of a 95% t-interval."""
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return float(v.mean()), float("nan")
    df = len(v) - 1
    t = T95.get(df) or next((T95[d] for d in sorted(T95) if d >= df), 1.96)
    return float(v.mean()), float(t * v.std(ddof=1) / np.sqrt(len(v)))


def rolling(x, w):
    """Trailing moving average (shorter window at the start)."""
    c = np.cumsum(np.insert(np.asarray(x, dtype=float), 0, 0.0))
    idx = np.arange(1, len(x) + 1)
    lo = np.maximum(0, idx - w)
    return (c[idx] - c[lo]) / (idx - lo)


def rolling_rate(hit, seen, w):
    """Rolling frequency of an action among the opponent's decisions in one context."""
    h, s = rolling(hit, w), rolling(seen, w)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(s > 0, h / s, np.nan)


# ---------------- tables ----------------
def summary_rows(results):
    rows = []
    for name, res in results.items():
        f = [l["payoff"].mean() for l in res["fixed"]]
        a = [l["payoff"].mean() for l in res["adaptive"]]
        (fm, fc), (am, ac) = mean_ci(f), mean_ci(a)
        dm, dc = mean_ci(np.array(a) - np.array(f))             # paired: same deals
        rows.append({
            "opponent": name,
            "fixed_mean": fm, "fixed_ci95": fc,
            "adaptive_mean": am, "adaptive_ci95": ac,
            "difference": dm, "difference_ci95": dc,
            "significant": bool(abs(dm) > dc) if not np.isnan(dc) else False,
            "fixed_hands_won_pct": 100 * np.mean([(l["payoff"] > 0).mean() for l in res["fixed"]]),
            "adaptive_hands_won_pct": 100 * np.mean([(l["payoff"] > 0).mean() for l in res["adaptive"]]),
        })
    return rows


def action_rows(results):
    rows = []
    for name, res in results.items():
        for agent_name in AGENTS:
            total = Counter()
            for l in res[agent_name]:
                total.update(l["actions"])
            n = sum(total.values())
            rows.append({"opponent": name, "agent": agent_name,
                         **{f"{a}_pct": 100 * total[a] / n for a in ACTIONS}})
    return rows


def switching_rows(results):
    """
    For every strategy switch: average payoff in the `window` hands just after
    it, and in the last `window` hands before the next switch (or the end),
    i.e. once the agent has had time to settle. `window` is a quarter of the
    shortest phase (at most 200 hands), so the windows never overlap.
    """
    rows = []
    for name, res in results.items():
        sw = res["switches"]
        if not sw:
            continue
        n = len(res["fixed"][0]["payoff"])
        ends = sw[1:] + [n]
        window = max(10, min(200, min(np.diff([0] + sw + [n])) // 4))
        for agent_name in AGENTS:
            before, after, settled = [], [], []
            for l in res[agent_name]:
                p = l["payoff"]
                before.append(np.mean([p[max(0, k - window):k].mean() for k in sw]))
                after.append(np.mean([p[k:k + window].mean() for k in sw]))
                settled.append(np.mean([p[e - window:e].mean() for e in ends]))
            (bm, bc), (am, ac), (sm, sc) = mean_ci(before), mean_ci(after), mean_ci(settled)
            rows.append({"opponent": name, "agent": agent_name, "switches": len(sw),
                         "window": window,
                         "before_switch": bm, "before_ci95": bc,
                         "just_after_switch": am, "just_after_ci95": ac,
                         "settled_after_switch": sm, "settled_ci95": sc,
                         "recovery": sm - am})
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def pm(m, c):
    return f"{m:+.3f} ± {c:.3f}" if not np.isnan(c) else f"{m:+.3f}"


def write_markdown(path, summary, actions, switching, n_hands, n_seeds, model_desc=""):
    parts = [
        "# Adaptive vs fixed agent: results",
        (f"Opponent model: {model_desc}. " if model_desc else "") +
        f"{n_hands} hands per seed, {n_seeds} seeds per matchup, seats swapped every hand. "
        "Payoffs are average RLCard payoff per hand for our agent (positive = winning); "
        "± is a 95% confidence interval over seeds. Both agents play the same deals, so "
        "the difference column is a paired comparison.",
        "## Table 1 - Performance against each opponent type",
        md_table(["Opponent", "Fixed", "Adaptive", "Adaptive − Fixed", "Hands won (F / A)"],
                 [[r["opponent"], pm(r["fixed_mean"], r["fixed_ci95"]),
                   pm(r["adaptive_mean"], r["adaptive_ci95"]),
                   pm(r["difference"], r["difference_ci95"]) + (" *" if r["significant"] else ""),
                   f"{r['fixed_hands_won_pct']:.1f}% / {r['adaptive_hands_won_pct']:.1f}%"]
                  for r in summary]),
        "\\* the 95% interval of the difference excludes zero.",
        "## Table 2 - Strategy switching",
        "Average payoff in the W hands before a switch, the W hands right after it, "
        "and the last W hands before the next switch (settled), averaged over every "
        "switch in the match. Recovery = settled − just after.",
        md_table(["Opponent", "Agent", "W", "Before switch", "Just after", "Settled", "Recovery"],
                 [[r["opponent"], r["agent"], r["window"], pm(r["before_switch"], r["before_ci95"]),
                   pm(r["just_after_switch"], r["just_after_ci95"]),
                   pm(r["settled_after_switch"], r["settled_ci95"]), f"{r['recovery']:+.3f}"]
                  for r in switching]),
        "## Table 3 - How each agent plays (share of its actions)",
        md_table(["Opponent", "Agent"] + [a.capitalize() for a in ACTIONS],
                 [[r["opponent"], r["agent"]] + [f"{r[a + '_pct']:.1f}%" for a in ACTIONS]
                  for r in actions]),
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(parts) + "\n")


# ---------------- plots ----------------
def mean_band(curves, skip=20):
    """Mean and SE over seeds; the first `skip` hands are hidden (too few hands to average)."""
    c = np.vstack(curves).astype(float)
    c[:, :skip] = np.nan
    se = c.std(axis=0, ddof=1) / np.sqrt(len(c)) if len(c) > 1 else np.zeros(c.shape[1])
    return c.mean(axis=0), se


def plot_bars(summary, path):
    names = [r["opponent"] for r in summary]
    x, w = np.arange(len(names)), 0.38
    labels = [n.replace("->", "→\n").replace(" (", "\n(") for n in names]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [2, 1]})
    for k, agent_name in enumerate(AGENTS):
        m = [r[f"{agent_name}_mean"] for r in summary]
        c = [r[f"{agent_name}_ci95"] for r in summary]
        ax.bar(x + (k - 0.5) * w, m, w, yerr=c, capsize=4, label=agent_name.capitalize(),
               color=COLORS[agent_name])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Average payoff per hand")
    ax.set_title("Payoff by opponent type (95% CI)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    # paired difference on the same deals: much tighter than the two separate intervals
    d = [r["difference"] for r in summary]
    ax2.barh(x, d, xerr=[r["difference_ci95"] for r in summary], capsize=4,
             color=[COLORS["adaptive"] if r["significant"] else "#b7cde3" for r in summary])
    ax2.axvline(0, color="black", lw=0.8)
    ax2.set_yticks(x)
    ax2.set_yticklabels(labels, fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlabel("Adaptive − Fixed (payoff per hand)")
    ax2.set_title("Paired difference (pale = CI includes 0)")
    ax2.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_learning(results, names, path, window):
    cols = min(3, len(names))
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.8 * rows), sharey=True, squeeze=False)
    for ax in axes.flat[len(names):]:
        ax.set_visible(False)
    for ax, name in zip(axes.flat, names):
        for agent_name in AGENTS:
            m, se = mean_band([rolling(l["payoff"], window) for l in results[name][agent_name]])
            hands = np.arange(1, len(m) + 1)
            ax.plot(hands, m, color=COLORS[agent_name], label=agent_name.capitalize())
            ax.fill_between(hands, m - se, m + se, color=COLORS[agent_name], alpha=0.2)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(f"vs {name}")
        ax.set_xlabel("Hand")
        ax.grid(alpha=0.3)
    for row in axes:
        row[0].set_ylabel(f"Payoff ({window}-hand mean)")
    axes[0, 0].legend()
    fig.suptitle("Learning curves against fixed opponents (shaded: ±1 SE over seeds)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def shade_phases(ax, switches, n):
    edges = [0] + switches + [n]
    for j in range(len(edges) - 1):
        if j % 2 == 1:
            ax.axvspan(edges[j], edges[j + 1], color="orange", alpha=0.08)
    for k in switches:
        ax.axvline(k, color="black", ls="--", lw=0.8)


def plot_switching(results, names, path, window):
    fig, axes = plt.subplots(len(names), 1, figsize=(11, 3.2 * len(names)), sharex=True)
    for ax, name in zip(np.atleast_1d(axes), names):
        n = len(results[name]["fixed"][0]["payoff"])
        shade_phases(ax, results[name]["switches"], n)
        for agent_name in AGENTS:
            m, se = mean_band([rolling(l["payoff"], window) for l in results[name][agent_name]])
            hands = np.arange(1, n + 1)
            ax.plot(hands, m, color=COLORS[agent_name], label=agent_name.capitalize())
            ax.fill_between(hands, m - se, m + se, color=COLORS[agent_name], alpha=0.2)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(f"vs {name}  (dashed = strategy switch)")
        ax.set_ylabel(f"Payoff ({window}-hand mean)")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].legend(loc="upper right")
    np.atleast_1d(axes)[-1].set_xlabel("Hand")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_tracking(results, names, path, window):
    labels = {"raise_unbet": "P(raise | before public card, not facing a bet)",
              "fold_vs_bet": "P(fold | before public card, facing a bet)"}
    fig, axes = plt.subplots(len(names), len(TRACKED), figsize=(12, 3.2 * len(names)),
                             sharex=True, sharey=True, squeeze=False)
    for i, name in enumerate(names):
        logs = results[name]["adaptive"]
        n = len(logs[0]["payoff"])
        hands = np.arange(1, n + 1)
        for j, key in enumerate(TRACKED):
            ax = axes[i, j]
            shade_phases(ax, results[name]["switches"], n)
            with warnings.catch_warnings():                       # all-NaN columns at the very start
                warnings.simplefilter("ignore", RuntimeWarning)
                actual = np.nanmean([rolling_rate(l["hit"][key], l["seen"][key], window) for l in logs], axis=0)
            actual[:20] = np.nan                                  # too few hands to estimate
            est = np.mean([l["est"][key] for l in logs], axis=0)
            ax.plot(hands, actual, color="black", lw=1, label=f"Opponent's real rate ({window}-hand window)")
            ax.plot(hands, est, color=COLORS["adaptive"], lw=2, label="Opponent model's estimate")
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(labels[key])
            if j == 0:
                ax.set_ylabel(name, fontsize=9)
    axes[0, 0].legend(loc="upper right", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Hand")
    fig.suptitle("How quickly the opponent model notices a strategy switch")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_trust(results, names, path):
    """Learned range_trust over the match (only with --trust auto)."""
    names = [n for n in names if not np.all(np.isnan(results[n]["adaptive"][0]["trust"]))]
    if not names:
        return
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for k, name in enumerate(names):
        t = np.mean([l["trust"] for l in results[name]["adaptive"]], axis=0)
        ax.plot(np.arange(1, len(t) + 1), t, color=plt.cm.tab10(k), label=name)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Hand")
    ax.set_ylabel("Learned range_trust (1 = raises mean strength)")
    ax.set_title("How much the agent learns to believe each opponent's raises (mean over seeds)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------- decay sweep ----------------
SWEEP_OPPONENTS = ("aggressive", "conservative", "maniac", "aggressive->conservative")


def decay_sweep(n_hands, seeds, period, out):
    """
    Average payoff per hand of the adaptive agent for every decay value in
    DECAYS (plus the placeholder model as a reference), against a few steady
    opponents and the periodic switcher. Steady opponents favour remembering
    (decay near 1); switching opponents favour forgetting (smaller decay).
    """
    all_matchups = matchups(n_hands, period)
    names = list(SWEEP_OPPONENTS) + [k for k in all_matchups if k.startswith("periodic")]
    models = [(f"{d:g}", (lambda d=d: BayesianModel(decay=d))) for d in DECAYS]
    models.append(("change detection", ChangeModel))
    models.append(("placeholder", PlaceholderModel))
    rows = []
    print("\nDecay sweep (adaptive agent, average payoff per hand):")
    print("  " + "decay".ljust(13) + "".join(n[:14].rjust(16) for n in names))
    for label, make_model in models:
        row = {"decay": label}
        for name in names:
            make_opponent = all_matchups[name][0]
            per_seed = []
            for s in seeds:
                model = make_model()
                log = play_logged(AdaptivePolicyAgent(model), make_opponent(s), n_hands, s, model)
                per_seed.append(log["payoff"].mean())
            m, c = mean_ci(per_seed)
            row[name], row[name + "_ci95"] = m, c
        rows.append(row)
        print("  " + label.ljust(13) + "".join(f"{row[n]:+16.3f}" for n in names))
    write_csv(os.path.join(out, "decay_sweep.csv"), rows)
    plot_decay_sweep(rows, names, os.path.join(out, "fig5_decay_sweep.png"))
    best = {n: max(rows[:-1], key=lambda r: r[n])["decay"] for n in names}   # placeholder excluded
    with open(os.path.join(out, "tables.md"), "a", encoding="utf-8") as f:
        f.write("\n## Table 4 - Decay sweep (adaptive agent, payoff per hand)\n\n")
        f.write("Decay = how much each older observation is kept when a new one arrives "
                "(1 = never forget). range_trust is fixed at 1 here, so only the opponent "
                "model differs. Change detection = decay 1 plus a reset when recent "
                "actions clearly differ. Placeholder = counting model without smoothing or decay. "
                "Best model per opponent in bold.\n\n")
        f.write(md_table(["Decay"] + names,
                         [[r["decay"]] + [(f"**{pm(r[n], r[n + '_ci95'])}**" if best[n] == r["decay"]
                                           else pm(r[n], r[n + "_ci95"])) for n in names]
                          for r in rows]) + "\n")


def plot_decay_sweep(rows, names, path):
    sweep = [r for r in rows if r["decay"].replace(".", "", 1).isdigit()]
    change = next((r for r in rows if r["decay"] == "change detection"), None)
    x = np.arange(len(sweep))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for k, name in enumerate(names):
        color = plt.cm.tab10(k)
        m = np.array([r[name] for r in sweep])
        c = np.array([r[name + "_ci95"] for r in sweep])
        ax.errorbar(x, m, yerr=c, marker="o", capsize=3, color=color, label=name)
        ax.axhline(rows[-1][name], color=color, ls=":", lw=1)
        if change is not None:
            ax.axhline(change[name], color=color, ls="--", lw=1.5)
    ax.set_xticks(x)
    ax.set_xticklabels([r["decay"] for r in sweep])
    ax.set_xlabel("Decay (1 = never forget; smaller = forgets faster)")
    ax.set_ylabel("Adaptive agent payoff per hand")
    ax.set_title("Recency weighting vs change detection (95% CI)\n"
                 "dashed: change detection   dotted: placeholder model", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--hands", type=int, default=2000, help="hands per seed and matchup")
    ap.add_argument("--seeds", type=int, default=5, help="number of seeds per matchup")
    ap.add_argument("--period", type=int, default=None, help="hands per phase for periodic switching")
    ap.add_argument("--window", type=int, default=None, help="rolling window for the plots")
    ap.add_argument("--model", choices=("change", "bayes", "placeholder"), default="change",
                    help="opponent model for the adaptive agent")
    ap.add_argument("--decay", type=float, default=DEFAULT_DECAY,
                    help="recency decay for the Bayesian model (1 = never forget)")
    ap.add_argument("--trust", choices=("auto", "fixed"), default="auto",
                    help="learn range_trust from showdowns, or keep it fixed")
    ap.add_argument("--range-trust", type=float, default=1.0,
                    help="range_trust used with --trust fixed")
    ap.add_argument("--policy", choices=("lookahead", "simple"), default="lookahead",
                    help="decision policy for both agents")
    ap.add_argument("--decay-sweep", action="store_true",
                    help="also compare several decay values (fig 5, table 4)")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    global MODEL, MAKE_AGENT, MAKE_FIXED
    if args.model == "change":
        MODEL = ChangeModel
        model_desc = "Bayesian with change detection (decay 1, window 30, threshold 0.3)"
    elif args.model == "bayes":
        MODEL = lambda: BayesianModel(decay=args.decay)
        model_desc = f"Bayesian (Laplace smoothing, decay {args.decay:g})"
    else:
        MODEL = PlaceholderModel
        model_desc = "placeholder counting model (no decay)"

    n, seeds = args.hands, list(range(1, args.seeds + 1))
    period = args.period or max(50, n // 8)
    window = args.window or max(20, min(200, n // 10))
    os.makedirs(args.out, exist_ok=True)

    if args.trust == "auto":
        base = MODEL
        if base is not ChangeModel:
            ap.error("--trust auto needs --model change (use --trust fixed with other models)")
        MODEL = FullModel
        model_desc += ", range_trust learned from showdowns"
    else:
        model_desc += f", fixed range_trust {args.range_trust:g}"
    look = args.policy == "lookahead"
    MAKE_AGENT = lambda model: PolicyAgent(model, auto_trust=args.trust == "auto", lookahead=look,
                                           range_trust=args.range_trust)
    MAKE_FIXED = FixedLookaheadAgent if look else FixedStrategyAgent
    model_desc += "; policy: " + ("look-ahead search" if look else "one-step EV")
    print(f"Opponent model: {model_desc}")
    print(f"{n} hands x {len(seeds)} seeds per matchup (average payoff per hand):")
    results = run_all(n, seeds, period)

    summary, actions = summary_rows(results), action_rows(results)
    switching = switching_rows(results)
    write_csv(os.path.join(args.out, "summary.csv"), summary)
    write_csv(os.path.join(args.out, "actions.csv"), actions)
    write_csv(os.path.join(args.out, "switching.csv"), switching)
    write_markdown(os.path.join(args.out, "tables.md"), summary, actions, switching,
                   n, len(seeds), model_desc)

    switch_names = [k for k, v in results.items() if v["switches"]]
    plot_bars(summary, os.path.join(args.out, "fig1_payoff_by_opponent.png"))
    plot_learning(results, FIXED_OPPONENTS, os.path.join(args.out, "fig2_learning_curves.png"), window)
    plot_switching(results, switch_names, os.path.join(args.out, "fig3_strategy_switching.png"), window)
    plot_tracking(results, switch_names, os.path.join(args.out, "fig4_model_tracking.png"), window)
    plot_trust(results, list(results), os.path.join(args.out, "fig6_learned_trust.png"))
    if args.decay_sweep:
        decay_sweep(n, seeds, period, args.out)
    print(f"\nTables and figures written to {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
