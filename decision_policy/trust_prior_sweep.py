"""
trust_prior_sweep.py - Which starting trust in the opponent's raises works best?

Before any showdown the agent cannot know whether the opponent's raises mean a
strong hand, so raise_honesty.py starts from a prior. The default prior,
    strong hands raise 2/3 of the time, weak hands 1/3  ->  trust 50%,
is a neutral guess. This script tries other starting values and measures how
much the adaptive agent wins in the first hands of a match, while the prior
still matters, against each steady opponent type.

A starting trust T is turned into a prior with the same weight as the default
(3 pseudo-observations per hand type): weak hands raise with probability
0.5 - d and strong hands with 0.5 + d, where d is chosen so that the trust
formula (p_strong - p_weak) / p_strong gives T. T = 0.5 gives the default prior.

Every starting value plays exactly the same deals (same seeds), so the
difference from the default is a paired comparison.

Run from the project root:
    python -m decision_policy.trust_prior_sweep                       (200 hands x 20 seeds)
    python -m decision_policy.trust_prior_sweep --hands 100 --seeds 5 (quicker)
Writes results/trust_prior.csv and results/trust_prior.md.
"""
import argparse
import csv
import os
import time

import numpy as np

from decision_policy.evaluate import (OUT, FullModel, PolicyAgent, matchups, mean_ci, md_table,
                                      play_logged, pm)
from opponent_model.raise_honesty import RaiseHonesty

STARTS = (0.0, 0.25, 0.5, 0.75, 0.9)
DEFAULT = 0.5
OPPONENTS = ("aggressive", "conservative", "random", "calling_station", "maniac", "cfr")
PRIOR_WEIGHT = 3.0                     # pseudo-observations per hand type, as in the default


def prior_for(trust):
    """(prior_strong, prior_weak) pseudo-counts that give this starting trust."""
    d = trust / (2 * (2 - trust))      # solves 2d / (0.5 + d) = trust
    p_strong, p_weak = 0.5 + d, 0.5 - d
    return ((PRIOR_WEIGHT * p_strong, PRIOR_WEIGHT * (1 - p_strong)),
            (PRIOR_WEIGHT * p_weak, PRIOR_WEIGHT * (1 - p_weak)))


def make_model(trust):
    model = FullModel()
    strong, weak = prior_for(trust)
    model.honesty = RaiseHonesty(prior_strong=strong, prior_weak=weak)
    return model


def run(n_hands, seeds, early):
    all_matchups = matchups(n_hands, period=n_hands)
    payoff = {}                        # (start, opponent) -> array [seed, hand]
    for name in OPPONENTS:
        make_opponent = all_matchups[name][0]
        for start in STARTS:
            logs = []
            for s in seeds:
                model = make_model(start)
                agent = PolicyAgent(model, auto_trust=True, lookahead=True)
                logs.append(play_logged(agent, make_opponent(s), n_hands, s, model)["payoff"])
            payoff[start, name] = np.array(logs)
        line = "  ".join(f"{s:g}: {payoff[s, name][:, :early].mean():+.3f}" for s in STARTS)
        print(f"  {name:<16} first {early} hands  {line}")
    return payoff


def summarise(payoff, early):
    rows = []
    for name in OPPONENTS:
        for start in STARTS:
            p = payoff[start, name]
            base = payoff[DEFAULT, name]
            row = {"opponent": name, "start_trust": start}
            for label, sl in (("early", slice(0, early)), ("all", slice(None))):
                m, c = mean_ci(p[:, sl].mean(axis=1))
                dm, dc = mean_ci(p[:, sl].mean(axis=1) - base[:, sl].mean(axis=1))
                row.update({f"{label}": m, f"{label}_ci95": c,
                            f"{label}_vs_default": dm, f"{label}_vs_default_ci95": dc})
            rows.append(row)
    return rows


def write(rows, out, n_hands, n_seeds, early):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "trust_prior.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

    def cell(r, label):
        d, c = r[f"{label}_vs_default"], r[f"{label}_vs_default_ci95"]
        if r["start_trust"] == DEFAULT:
            return "(default)"
        star = " *" if abs(d) > c else ""
        return f"{d:+.3f} ± {c:.3f}{star}"

    lines = [
        "# Starting trust in the opponent's raises",
        "",
        f"Adaptive agent (look-ahead policy, change-detection model, trust learned from showdowns). "
        f"{n_hands} hands x {n_seeds} seeds per opponent and starting value, same deals for every "
        f"starting value. Payoff per hand for our agent; ± is a 95% interval over seeds. "
        f"\"vs default\" is the paired difference from the default start of {DEFAULT:.0%}; "
        f"* = the interval excludes zero.",
        "",
    ]
    for label, title in (("early", f"first {early} hands"), ("all", f"all {n_hands} hands")):
        header = ["Opponent"] + [f"start {s:.0%}" for s in STARTS]
        body = []
        for name in OPPONENTS:
            by_start = {r["start_trust"]: r for r in rows if r["opponent"] == name}
            body.append([name] + [cell(by_start[s], label) for s in STARTS])
        avg = ["**average**"]
        for s in STARTS:
            diffs = [r[f"{label}_vs_default"] for r in rows if r["start_trust"] == s]
            avg.append("(default)" if s == DEFAULT else f"{np.mean(diffs):+.3f}")
        body.append(avg)
        lines += [f"## Payoff vs the default start, {title}", "", md_table(header, body), ""]
    with open(os.path.join(out, "trust_prior.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hands", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--early", type=int, default=50, help="hands counted as the early part of a match")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    early = min(args.early, args.hands)
    t0 = time.time()
    print(f"Starting trust sweep: {args.hands} hands x {args.seeds} seeds, starts {STARTS}")
    payoff = run(args.hands, list(range(1, args.seeds + 1)), early)
    rows = summarise(payoff, early)
    write(rows, args.out, args.hands, args.seeds, early)
    print(f"Written trust_prior.md and trust_prior.csv to {os.path.abspath(args.out)} "
          f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
