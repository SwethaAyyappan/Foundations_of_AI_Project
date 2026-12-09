# Adaptive vs fixed agent: results

Opponent model: Bayesian (Laplace smoothing, decay 0.95). 2000 hands per seed, 20 seeds per matchup, seats swapped every hand. Payoffs are average RLCard payoff per hand for our agent (positive = winning); ± is a 95% confidence interval over seeds. Both agents play the same deals, so the difference column is a paired comparison.

## Table 1 - Performance against each opponent type

| Opponent | Fixed | Adaptive | Adaptive − Fixed | Hands won (F / A) |
|---|---|---|---|---|
| aggressive | -0.220 ± 0.025 | +0.400 ± 0.037 | +0.619 ± 0.036 * | 20.6% / 31.1% |
| conservative | -0.047 ± 0.015 | +0.054 ± 0.021 | +0.101 ± 0.015 * | 46.8% / 49.8% |
| random | +0.549 ± 0.018 | +0.600 ± 0.015 | +0.052 ± 0.017 * | 64.4% / 65.6% |
| calling_station | +0.381 ± 0.017 | +0.733 ± 0.020 | +0.353 ± 0.010 * | 39.7% / 39.6% |
| maniac | -0.385 ± 0.029 | +0.561 ± 0.043 | +0.945 ± 0.035 * | 16.8% / 33.9% |
| random_profile | +0.051 ± 0.186 | +0.442 ± 0.112 | +0.391 ± 0.198 * | 41.5% / 48.8% |
| aggressive->conservative | -0.126 ± 0.019 | +0.248 ± 0.022 | +0.374 ± 0.025 * | 33.7% / 40.7% |
| conservative->aggressive | -0.135 ± 0.020 | +0.190 ± 0.029 | +0.325 ± 0.018 * | 33.9% / 39.9% |
| periodic (every 250) | -0.136 ± 0.023 | +0.128 ± 0.024 | +0.264 ± 0.019 * | 33.7% / 38.5% |

\* the 95% interval of the difference excludes zero.

## Table 2 - Strategy switching

Average payoff in the W hands before a switch, the W hands right after it, and the last W hands before the next switch (settled), averaged over every switch in the match. Recovery = settled − just after.

| Opponent | Agent | W | Before switch | Just after | Settled | Recovery |
|---|---|---|---|---|---|---|
| aggressive->conservative | fixed | 200 | -0.140 ± 0.116 | -0.064 ± 0.038 | -0.026 ± 0.042 | +0.038 |
| aggressive->conservative | adaptive | 200 | +0.575 ± 0.109 | +0.004 ± 0.045 | +0.112 ± 0.048 | +0.107 |
| conservative->aggressive | fixed | 200 | -0.030 ± 0.050 | -0.312 ± 0.095 | -0.213 ± 0.101 | +0.100 |
| conservative->aggressive | adaptive | 200 | +0.070 ± 0.062 | +0.128 ± 0.113 | +0.363 ± 0.087 | +0.235 |
| periodic (every 250) | fixed | 62 | -0.122 ± 0.057 | -0.153 ± 0.045 | -0.081 ± 0.049 | +0.071 |
| periodic (every 250) | adaptive | 62 | +0.242 ± 0.071 | -0.028 ± 0.046 | +0.188 ± 0.060 | +0.216 |

## Table 3 - How each agent plays (share of its actions)

| Opponent | Agent | Fold | Check | Call | Raise |
|---|---|---|---|---|---|
| aggressive | fixed | 30.5% | 10.0% | 27.7% | 31.7% |
| aggressive | adaptive | 21.4% | 6.9% | 40.6% | 31.2% |
| conservative | fixed | 18.5% | 25.9% | 16.5% | 39.2% |
| conservative | adaptive | 18.3% | 22.3% | 20.5% | 38.8% |
| random | fixed | 17.9% | 18.3% | 23.6% | 40.2% |
| random | adaptive | 16.5% | 16.6% | 24.4% | 42.4% |
| calling_station | fixed | 1.9% | 46.5% | 9.1% | 42.5% |
| calling_station | adaptive | 2.3% | 35.0% | 16.3% | 46.4% |
| maniac | fixed | 35.3% | 3.2% | 30.7% | 30.8% |
| maniac | adaptive | 19.8% | 0.0% | 49.1% | 31.1% |
| random_profile | fixed | 25.9% | 13.6% | 25.0% | 35.5% |
| random_profile | adaptive | 18.8% | 10.0% | 35.4% | 35.8% |
| aggressive->conservative | fixed | 25.4% | 16.7% | 23.1% | 34.8% |
| aggressive->conservative | adaptive | 19.9% | 13.3% | 32.6% | 34.3% |
| conservative->aggressive | fixed | 25.5% | 16.5% | 23.1% | 34.9% |
| conservative->aggressive | adaptive | 20.6% | 13.3% | 32.2% | 34.0% |
| periodic (every 250) | fixed | 25.5% | 16.7% | 22.9% | 34.9% |
| periodic (every 250) | adaptive | 20.8% | 14.1% | 31.9% | 33.1% |

## Table 4 - Decay sweep (adaptive agent, payoff per hand)

Decay = how much each older observation is kept when a new one arrives (1 = never forget). Placeholder = counting model without smoothing or decay. Best decay per opponent in bold.

| Decay | aggressive | conservative | maniac | aggressive->conservative | periodic (every 250) |
|---|---|---|---|---|---|
| 1 | **+0.601 ± 0.044** | +0.052 ± 0.021 | **+0.664 ± 0.055** | +0.294 ± 0.030 | +0.055 ± 0.029 |
| 0.995 | +0.564 ± 0.042 | +0.035 ± 0.015 | +0.642 ± 0.053 | +0.281 ± 0.028 | +0.044 ± 0.029 |
| 0.99 | +0.566 ± 0.048 | +0.045 ± 0.015 | +0.625 ± 0.052 | **+0.303 ± 0.029** | +0.047 ± 0.031 |
| 0.98 | +0.531 ± 0.043 | +0.052 ± 0.017 | +0.591 ± 0.048 | +0.293 ± 0.021 | +0.073 ± 0.029 |
| 0.95 | +0.400 ± 0.037 | +0.054 ± 0.021 | +0.561 ± 0.043 | +0.248 ± 0.022 | **+0.128 ± 0.024** |
| 0.9 | +0.260 ± 0.032 | **+0.055 ± 0.014** | +0.545 ± 0.037 | +0.174 ± 0.018 | +0.119 ± 0.027 |
| placeholder | +0.601 ± 0.044 | +0.052 ± 0.021 | +0.664 ± 0.055 | +0.294 ± 0.030 | +0.055 ± 0.029 |
