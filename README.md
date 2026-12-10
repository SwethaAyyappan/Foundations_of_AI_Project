# Foundations_of_AI_Project
Adaptive opponent modeling and decision-making in Leduc Hold'em

## Play against the AI

```
pip install -r requirements.txt
streamlit run ui/app.py
```

Opens a page in your browser where you play Leduc Hold'em against the adaptive
agent. It starts knowing nothing about you and learns your style hand by hand,
and the page shows its Bayesian modelling as it happens:

- **📊 Bayesian model, Latest update**: how each of your actions moved its
  posterior, and at showdowns how your revealed card changed its trust in your raises.
- **Your actions**: the Dirichlet posterior for each betting situation: prior,
  observed counts, posterior mean, 90% credible interval, and how they evolved.
- **Your raises**: the Beta posteriors of P(raise | strong hand) and
  P(raise | weak hand), and the trust formula with live numbers.
- **🧠 AI's decisions**: expected chips for each option and its belief about your
  card, updated with Bayes' rule after each of your actions.

The game logic is in `ui/game.py`, the Bayesian quantities in `ui/bayes.py`
and the page in `ui/app.py`. The first start takes up to a minute while the
libraries load.

## Evaluation: adaptive vs fixed agent

Run every command from the project root (the folder with this README); the
code is imported as the `decision_policy` and `opponent_model` packages.

```
pip install -r requirements.txt
python -m decision_policy.evaluate                        # 2000 hands x 5 seeds per matchup (~20 s)
python -m decision_policy.evaluate --hands 500 --seeds 3  # quicker
```

Compares the adaptive agent (decision policy + opponent model) with the
fixed-strategy baseline (same policy, estimates never updated) against
aggressive, conservative and random opponents, and against opponents that
switch strategy (once halfway, or every `--period` hands). Both agents play
the same deals, so differences are paired. Everything is written to `results/`:

| File | Contents |
|---|---|
| `tables.md` | Tables 1-3 in Markdown, ready for the report |
| `summary.csv` | Payoff per hand by opponent, 95% CI, adaptive − fixed |
| `switching.csv` | Payoff before / just after / settled after each strategy switch |
| `actions.csv` | How often each agent folds, checks, calls and raises |
| `fig1_payoff_by_opponent.png` | Payoff per opponent type, plus the paired difference |
| `fig2_learning_curves.png` | Rolling payoff over the match vs the fixed opponents |
| `fig3_strategy_switching.png` | Rolling payoff around strategy switches |
| `fig4_model_tracking.png` | Opponent-model estimates vs the opponent's real behaviour |
| `fig6_learned_trust.png` | The range_trust the agent learns for each opponent |
| `fig5_decay_sweep.png`, `decay_sweep.csv` | Payoff for each decay value (only with `--decay-sweep`) |

By default the adaptive agent uses the team's Bayesian opponent model with
change detection (`opponent_model/change_detection.py`): it keeps a long memory,
but resets a betting context as soon as the opponent's recent actions clearly
differ from it. Test it with `python -m opponent_model.test_change_detection`.

The agent also learns from showdowns how much each opponent's raises really mean
(`opponent_model/raise_honesty.py`) and sets the policy's `range_trust` from that,
so it believes a conservative player's raises but not a bluffer's. Test it with
`python -m opponent_model.test_raise_honesty`; use `--trust fixed --range-trust 1`
to turn it off.

Both agents now decide with a look-ahead search over the rest of the hand
(`decision_policy/lookahead.py`) instead of the original one-step policy, which
treated a re-raise as a call and assumed a call goes straight to showdown.
Test it with `python -m decision_policy.test_lookahead`; use `--policy simple` for the original
policy. Results for both are kept: `results/` (look-ahead) and
`results/simple_policy/` (one-step policy).

The strongest opponent, `cfr`, plays a near-optimal (Nash equilibrium) strategy
trained with CFR+ (`decision_policy/train_cfr.py`, exploitability about 0.0002
chips per hand). It checks that adapting to opponents does not make our agent
easier to exploit. The trained strategy is saved in `cfr_strategy.json`; retrain
with `python -m decision_policy.train_cfr 1000` and test with
`python -m decision_policy.test_cfr`.

```
python -m decision_policy.evaluate --model bayes --decay 0.98   # Bayesian model with recency decay only
python -m decision_policy.evaluate --model placeholder          # simple counting model, for comparison
python -m decision_policy.evaluate --decay-sweep                # compare decay values (fig5, Table 4)
```

Other tests: `python -m decision_policy.test_decision_policy`,
`python -m opponent_model.test_opponent_model`.
