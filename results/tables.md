# Adaptive vs fixed agent: results

Opponent model: Bayesian with change detection (decay 1, window 30, threshold 0.3). 2000 hands per seed, 20 seeds per matchup, seats swapped every hand. Payoffs are average RLCard payoff per hand for our agent (positive = winning); ± is a 95% confidence interval over seeds. Both agents play the same deals, so the difference column is a paired comparison.

## Table 1 - Performance against each opponent type

| Opponent | Fixed | Adaptive | Adaptive − Fixed | Hands won (F / A) |
|---|---|---|---|---|
| aggressive | -0.220 ± 0.025 | +0.601 ± 0.053 | +0.820 ± 0.047 * | 20.6% / 35.0% |
| conservative | -0.047 ± 0.015 | +0.056 ± 0.021 | +0.103 ± 0.022 * | 46.8% / 50.4% |
| random | +0.549 ± 0.018 | +0.605 ± 0.022 | +0.056 ± 0.031 * | 64.4% / 65.7% |
| calling_station | +0.381 ± 0.017 | +0.735 ± 0.021 | +0.354 ± 0.011 * | 39.7% / 39.6% |
| maniac | -0.385 ± 0.029 | +0.664 ± 0.055 | +1.049 ± 0.045 * | 16.8% / 35.8% |
| random_profile | +0.051 ± 0.186 | +0.503 ± 0.120 | +0.453 ± 0.231 * | 41.5% / 50.3% |
| aggressive->conservative | -0.126 ± 0.019 | +0.320 ± 0.034 | +0.446 ± 0.037 * | 33.7% / 41.1% |
| conservative->aggressive | -0.135 ± 0.020 | +0.235 ± 0.028 | +0.370 ± 0.024 * | 33.9% / 41.3% |
| periodic (every 250) | -0.136 ± 0.023 | +0.141 ± 0.032 | +0.277 ± 0.023 * | 33.7% / 38.8% |

\* the 95% interval of the difference excludes zero.

## Table 2 - Strategy switching

Average payoff in the W hands before a switch, the W hands right after it, and the last W hands before the next switch (settled), averaged over every switch in the match. Recovery = settled − just after.

| Opponent | Agent | W | Before switch | Just after | Settled | Recovery |
|---|---|---|---|---|---|---|
| aggressive->conservative | fixed | 200 | -0.140 ± 0.116 | -0.064 ± 0.038 | -0.026 ± 0.042 | +0.038 |
| aggressive->conservative | adaptive | 200 | +0.776 ± 0.110 | -0.034 ± 0.050 | +0.059 ± 0.059 | +0.093 |
| conservative->aggressive | fixed | 200 | -0.030 ± 0.050 | -0.312 ± 0.095 | -0.213 ± 0.101 | +0.100 |
| conservative->aggressive | adaptive | 200 | +0.085 ± 0.057 | +0.121 ± 0.124 | +0.483 ± 0.082 | +0.362 |
| periodic (every 250) | fixed | 62 | -0.122 ± 0.057 | -0.153 ± 0.045 | -0.081 ± 0.049 | +0.071 |
| periodic (every 250) | adaptive | 62 | +0.236 ± 0.078 | -0.031 ± 0.050 | +0.167 ± 0.073 | +0.198 |

## Table 3 - How each agent plays (share of its actions)

| Opponent | Agent | Fold | Check | Call | Raise |
|---|---|---|---|---|---|
| aggressive | fixed | 30.5% | 10.0% | 27.7% | 31.7% |
| aggressive | adaptive | 17.2% | 6.8% | 44.7% | 31.2% |
| conservative | fixed | 18.5% | 25.9% | 16.5% | 39.2% |
| conservative | adaptive | 18.6% | 21.5% | 21.4% | 38.4% |
| random | fixed | 17.9% | 18.3% | 23.6% | 40.2% |
| random | adaptive | 16.5% | 16.8% | 22.4% | 44.4% |
| calling_station | fixed | 1.9% | 46.5% | 9.1% | 42.5% |
| calling_station | adaptive | 2.3% | 34.6% | 15.2% | 47.9% |
| maniac | fixed | 35.3% | 3.2% | 30.7% | 30.8% |
| maniac | adaptive | 18.3% | 0.2% | 45.0% | 36.6% |
| random_profile | fixed | 25.9% | 13.6% | 25.0% | 35.5% |
| random_profile | adaptive | 17.6% | 9.8% | 34.2% | 38.4% |
| aggressive->conservative | fixed | 25.4% | 16.7% | 23.1% | 34.8% |
| aggressive->conservative | adaptive | 17.7% | 14.0% | 35.5% | 32.8% |
| conservative->aggressive | fixed | 25.5% | 16.5% | 23.1% | 34.9% |
| conservative->aggressive | adaptive | 19.5% | 12.7% | 33.5% | 34.4% |
| periodic (every 250) | fixed | 25.5% | 16.7% | 22.9% | 34.9% |
| periodic (every 250) | adaptive | 20.2% | 14.6% | 32.8% | 32.5% |

## Table 4 - Decay sweep (adaptive agent, payoff per hand)

Decay = how much each older observation is kept when a new one arrives (1 = never forget). Change detection = decay 1 plus a reset when recent actions clearly differ. Placeholder = counting model without smoothing or decay. Best model per opponent in bold.

| Decay | aggressive | conservative | maniac | aggressive->conservative | periodic (every 250) |
|---|---|---|---|---|---|
| 1 | **+0.601 ± 0.044** | +0.052 ± 0.021 | **+0.664 ± 0.055** | +0.294 ± 0.030 | +0.055 ± 0.029 |
| 0.995 | +0.564 ± 0.042 | +0.035 ± 0.015 | +0.642 ± 0.053 | +0.281 ± 0.028 | +0.044 ± 0.029 |
| 0.99 | +0.566 ± 0.048 | +0.045 ± 0.015 | +0.625 ± 0.052 | +0.303 ± 0.029 | +0.047 ± 0.031 |
| 0.98 | +0.531 ± 0.043 | +0.052 ± 0.017 | +0.591 ± 0.048 | +0.293 ± 0.021 | +0.073 ± 0.029 |
| 0.95 | +0.400 ± 0.037 | +0.054 ± 0.021 | +0.561 ± 0.043 | +0.248 ± 0.022 | +0.128 ± 0.024 |
| 0.9 | +0.260 ± 0.032 | +0.055 ± 0.014 | +0.545 ± 0.037 | +0.174 ± 0.018 | +0.119 ± 0.027 |
| change detection | +0.601 ± 0.053 | **+0.056 ± 0.021** | +0.664 ± 0.055 | **+0.320 ± 0.034** | **+0.141 ± 0.032** |
| placeholder | +0.601 ± 0.044 | +0.052 ± 0.021 | +0.664 ± 0.055 | +0.294 ± 0.030 | +0.055 ± 0.029 |
