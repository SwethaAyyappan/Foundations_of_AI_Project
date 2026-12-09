# Adaptive vs fixed agent: results

Opponent model: Bayesian with change detection (decay 1, window 30, threshold 0.3), range_trust learned from showdowns; policy: look-ahead search. 2000 hands per seed, 20 seeds per matchup, seats swapped every hand. Payoffs are average RLCard payoff per hand for our agent (positive = winning); ± is a 95% confidence interval over seeds. Both agents play the same deals, so the difference column is a paired comparison.

## Table 1 - Performance against each opponent type

| Opponent | Fixed | Adaptive | Adaptive − Fixed | Hands won (F / A) |
|---|---|---|---|---|
| aggressive | +0.744 ± 0.035 | +0.972 ± 0.038 | +0.229 ± 0.024 * | 36.2% / 40.6% |
| conservative | +0.097 ± 0.017 | +0.209 ± 0.023 | +0.113 ± 0.014 * | 51.7% / 65.2% |
| random | +0.982 ± 0.017 | +1.469 ± 0.023 | +0.487 ± 0.021 * | 75.4% / 85.9% |
| calling_station | +0.637 ± 0.021 | +0.747 ± 0.022 | +0.110 ± 0.008 * | 40.2% / 40.2% |
| maniac | +0.582 ± 0.030 | +1.160 ± 0.040 | +0.578 ± 0.021 * | 33.5% / 40.2% |
| random_profile | +0.635 ± 0.158 | +1.028 ± 0.226 | +0.393 ± 0.091 * | 53.1% / 62.8% |
| cfr | -0.087 ± 0.020 | -0.096 ± 0.025 | -0.008 ± 0.022 | 46.4% / 54.9% |
| aggressive->conservative | +0.422 ± 0.024 | +0.572 ± 0.041 | +0.150 ± 0.033 * | 43.9% / 52.3% |
| conservative->aggressive | +0.415 ± 0.033 | +0.556 ± 0.039 | +0.141 ± 0.025 * | 43.9% / 52.5% |
| periodic (every 250) | +0.403 ± 0.030 | +0.387 ± 0.036 | -0.017 ± 0.023 | 43.7% / 49.6% |

\* the 95% interval of the difference excludes zero.

## Table 2 - Strategy switching

Average payoff in the W hands before a switch, the W hands right after it, and the last W hands before the next switch (settled), averaged over every switch in the match. Recovery = settled − just after.

| Opponent | Agent | W | Before switch | Just after | Settled | Recovery |
|---|---|---|---|---|---|---|
| aggressive->conservative | fixed | 200 | +0.829 ± 0.137 | +0.070 ± 0.053 | +0.102 ± 0.048 | +0.032 |
| aggressive->conservative | adaptive | 200 | +1.119 ± 0.144 | -0.025 ± 0.087 | +0.203 ± 0.072 | +0.228 |
| conservative->aggressive | fixed | 200 | +0.137 ± 0.055 | +0.681 ± 0.129 | +0.734 ± 0.093 | +0.053 |
| conservative->aggressive | adaptive | 200 | +0.246 ± 0.077 | +0.735 ± 0.144 | +1.020 ± 0.129 | +0.285 |
| periodic (every 250) | fixed | 62 | +0.462 ± 0.070 | +0.371 ± 0.053 | +0.369 ± 0.053 | -0.001 |
| periodic (every 250) | adaptive | 62 | +0.572 ± 0.076 | +0.109 ± 0.060 | +0.426 ± 0.066 | +0.318 |

## Table 3 - How each agent plays (share of its actions)

| Opponent | Agent | Fold | Check | Call | Raise |
|---|---|---|---|---|---|
| aggressive | fixed | 14.8% | 8.1% | 50.4% | 26.7% |
| aggressive | adaptive | 11.6% | 13.5% | 42.0% | 32.8% |
| conservative | fixed | 7.2% | 22.7% | 34.5% | 35.6% |
| conservative | adaptive | 7.6% | 10.7% | 22.0% | 59.7% |
| random | fixed | 6.2% | 14.3% | 45.3% | 34.2% |
| random | adaptive | 0.6% | 15.0% | 18.4% | 65.9% |
| calling_station | fixed | 0.5% | 33.6% | 18.5% | 47.4% |
| calling_station | adaptive | 1.0% | 33.3% | 13.1% | 52.6% |
| maniac | fixed | 20.0% | 2.6% | 54.9% | 22.5% |
| maniac | adaptive | 14.1% | 11.8% | 40.9% | 33.2% |
| random_profile | fixed | 12.8% | 10.9% | 47.2% | 29.1% |
| random_profile | adaptive | 8.9% | 12.7% | 31.4% | 47.0% |
| cfr | fixed | 7.9% | 18.9% | 40.7% | 32.5% |
| cfr | adaptive | 11.3% | 13.6% | 22.5% | 52.6% |
| aggressive->conservative | fixed | 11.7% | 14.1% | 43.9% | 30.3% |
| aggressive->conservative | adaptive | 9.9% | 13.1% | 33.5% | 43.6% |
| conservative->aggressive | fixed | 11.6% | 14.1% | 43.9% | 30.4% |
| conservative->aggressive | adaptive | 10.0% | 13.0% | 32.8% | 44.2% |
| periodic (every 250) | fixed | 11.8% | 14.0% | 43.8% | 30.3% |
| periodic (every 250) | adaptive | 9.6% | 15.0% | 32.1% | 43.3% |

## Table 4 - Decay sweep (adaptive agent, payoff per hand)

Decay = how much each older observation is kept when a new one arrives (1 = never forget). range_trust is fixed at 1 here, so only the opponent model differs. Change detection = decay 1 plus a reset when recent actions clearly differ. Placeholder = counting model without smoothing or decay. Best model per opponent in bold.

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
