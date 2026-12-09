# Adaptive vs fixed agent: results

Opponent model: Bayesian with change detection (decay 1, window 30, threshold 0.3), range_trust learned from showdowns; policy: one-step EV. 2000 hands per seed, 20 seeds per matchup, seats swapped every hand. Payoffs are average RLCard payoff per hand for our agent (positive = winning); ± is a 95% confidence interval over seeds. Both agents play the same deals, so the difference column is a paired comparison.

## Table 1 - Performance against each opponent type

| Opponent | Fixed | Adaptive | Adaptive − Fixed | Hands won (F / A) |
|---|---|---|---|---|
| aggressive | -0.220 ± 0.025 | +1.038 ± 0.035 | +1.258 ± 0.035 * | 20.6% / 40.6% |
| conservative | -0.047 ± 0.015 | +0.124 ± 0.018 | +0.170 ± 0.020 * | 46.8% / 50.7% |
| random | +0.549 ± 0.018 | +1.115 ± 0.025 | +0.567 ± 0.026 * | 64.4% / 79.9% |
| calling_station | +0.381 ± 0.017 | +0.742 ± 0.022 | +0.362 ± 0.012 * | 39.7% / 40.1% |
| maniac | -0.385 ± 0.029 | +1.128 ± 0.044 | +1.513 ± 0.040 * | 16.8% / 40.2% |
| random_profile | +0.051 ± 0.186 | +0.893 ± 0.205 | +0.842 ± 0.259 * | 41.5% / 57.1% |
| cfr | -0.143 ± 0.014 | -0.042 ± 0.020 | +0.100 ± 0.019 * | 38.2% / 50.6% |
| aggressive->conservative | -0.126 ± 0.019 | +0.580 ± 0.025 | +0.705 ± 0.029 * | 33.7% / 45.4% |
| conservative->aggressive | -0.135 ± 0.020 | +0.548 ± 0.029 | +0.683 ± 0.022 * | 33.9% / 45.5% |
| periodic (every 250) | -0.136 ± 0.023 | +0.463 ± 0.033 | +0.600 ± 0.034 * | 33.7% / 45.3% |

\* the 95% interval of the difference excludes zero.

## Table 2 - Strategy switching

Average payoff in the W hands before a switch, the W hands right after it, and the last W hands before the next switch (settled), averaged over every switch in the match. Recovery = settled − just after.

| Opponent | Agent | W | Before switch | Just after | Settled | Recovery |
|---|---|---|---|---|---|---|
| aggressive->conservative | fixed | 200 | -0.140 ± 0.116 | -0.064 ± 0.038 | -0.026 ± 0.042 | +0.038 |
| aggressive->conservative | adaptive | 200 | +1.160 ± 0.137 | -0.010 ± 0.060 | +0.127 ± 0.048 | +0.137 |
| conservative->aggressive | fixed | 200 | -0.030 ± 0.050 | -0.312 ± 0.095 | -0.213 ± 0.101 | +0.100 |
| conservative->aggressive | adaptive | 200 | +0.170 ± 0.057 | +0.799 ± 0.122 | +1.050 ± 0.113 | +0.251 |
| periodic (every 250) | fixed | 62 | -0.122 ± 0.057 | -0.153 ± 0.045 | -0.081 ± 0.049 | +0.071 |
| periodic (every 250) | adaptive | 62 | +0.614 ± 0.081 | +0.228 ± 0.071 | +0.482 ± 0.061 | +0.254 |

## Table 3 - How each agent plays (share of its actions)

| Opponent | Agent | Fold | Check | Call | Raise |
|---|---|---|---|---|---|
| aggressive | fixed | 30.5% | 10.0% | 27.7% | 31.7% |
| aggressive | adaptive | 11.6% | 6.4% | 47.2% | 34.8% |
| conservative | fixed | 18.5% | 25.9% | 16.5% | 39.2% |
| conservative | adaptive | 8.1% | 29.5% | 31.5% | 30.9% |
| random | fixed | 17.9% | 18.3% | 23.6% | 40.2% |
| random | adaptive | 3.6% | 17.6% | 25.2% | 53.6% |
| calling_station | fixed | 1.9% | 46.5% | 9.1% | 42.5% |
| calling_station | adaptive | 1.3% | 34.3% | 15.3% | 49.1% |
| maniac | fixed | 35.3% | 3.2% | 30.7% | 30.8% |
| maniac | adaptive | 13.6% | 5.0% | 38.3% | 43.1% |
| random_profile | fixed | 25.9% | 13.6% | 25.0% | 35.5% |
| random_profile | adaptive | 9.6% | 13.0% | 35.0% | 42.4% |
| cfr | fixed | 29.4% | 21.8% | 12.7% | 36.1% |
| cfr | adaptive | 12.6% | 17.7% | 35.3% | 34.4% |
| aggressive->conservative | fixed | 25.4% | 16.7% | 23.1% | 34.8% |
| aggressive->conservative | adaptive | 10.0% | 16.0% | 41.0% | 33.0% |
| conservative->aggressive | fixed | 25.5% | 16.5% | 23.1% | 34.9% |
| conservative->aggressive | adaptive | 10.3% | 15.9% | 41.2% | 32.5% |
| periodic (every 250) | fixed | 25.5% | 16.7% | 22.9% | 34.9% |
| periodic (every 250) | adaptive | 10.0% | 15.9% | 41.8% | 32.4% |
