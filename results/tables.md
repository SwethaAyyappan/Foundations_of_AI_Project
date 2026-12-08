# Adaptive vs fixed agent: results

2000 hands per seed, 20 seeds per matchup, seats swapped every hand. Payoffs are average RLCard payoff per hand for our agent (positive = winning); ± is a 95% confidence interval over seeds. Both agents play the same deals, so the difference column is a paired comparison.

## Table 1 - Performance against each opponent type

| Opponent | Fixed | Adaptive | Adaptive − Fixed | Hands won (F / A) |
|---|---|---|---|---|
| aggressive | -0.220 ± 0.025 | +0.601 ± 0.044 | +0.821 ± 0.040 * | 20.6% / 35.0% |
| conservative | -0.047 ± 0.015 | +0.052 ± 0.021 | +0.099 ± 0.022 * | 46.8% / 50.2% |
| random | +0.549 ± 0.018 | +0.600 ± 0.022 | +0.051 ± 0.029 * | 64.4% / 65.5% |
| calling_station | +0.381 ± 0.017 | +0.735 ± 0.021 | +0.354 ± 0.011 * | 39.7% / 39.6% |
| maniac | -0.385 ± 0.029 | +0.664 ± 0.055 | +1.049 ± 0.045 * | 16.8% / 35.8% |
| random_profile | +0.051 ± 0.186 | +0.502 ± 0.122 | +0.451 ± 0.232 * | 41.5% / 50.1% |
| aggressive->conservative | -0.126 ± 0.019 | +0.294 ± 0.030 | +0.419 ± 0.035 * | 33.7% / 41.4% |
| conservative->aggressive | -0.135 ± 0.020 | -0.011 ± 0.025 | +0.124 ± 0.019 * | 33.9% / 36.7% |
| periodic (every 250) | -0.136 ± 0.023 | +0.055 ± 0.029 | +0.191 ± 0.023 * | 33.7% / 37.2% |

\* the 95% interval of the difference excludes zero.

## Table 2 - Strategy switching

Average payoff in the W hands before a switch, the W hands right after it, and the last W hands before the next switch (settled), averaged over every switch in the match. Recovery = settled − just after.

| Opponent | Agent | W | Before switch | Just after | Settled | Recovery |
|---|---|---|---|---|---|---|
| aggressive->conservative | fixed | 200 | -0.140 ± 0.116 | -0.064 ± 0.038 | -0.026 ± 0.042 | +0.038 |
| aggressive->conservative | adaptive | 200 | +0.769 ± 0.112 | -0.071 ± 0.053 | +0.002 ± 0.041 | +0.073 |
| conservative->aggressive | fixed | 200 | -0.030 ± 0.050 | -0.312 ± 0.095 | -0.213 ± 0.101 | +0.100 |
| conservative->aggressive | adaptive | 200 | +0.088 ± 0.051 | -0.084 ± 0.131 | -0.026 ± 0.082 | +0.059 |
| periodic (every 250) | fixed | 62 | -0.122 ± 0.057 | -0.153 ± 0.045 | -0.081 ± 0.049 | +0.071 |
| periodic (every 250) | adaptive | 62 | +0.110 ± 0.080 | -0.032 ± 0.043 | +0.027 ± 0.078 | +0.059 |

## Table 3 - How each agent plays (share of its actions)

| Opponent | Agent | Fold | Check | Call | Raise |
|---|---|---|---|---|---|
| aggressive | fixed | 30.5% | 10.0% | 27.7% | 31.7% |
| aggressive | adaptive | 17.2% | 6.8% | 44.8% | 31.2% |
| conservative | fixed | 18.5% | 25.9% | 16.5% | 39.2% |
| conservative | adaptive | 18.7% | 21.6% | 21.6% | 38.0% |
| random | fixed | 17.9% | 18.3% | 23.6% | 40.2% |
| random | adaptive | 16.5% | 16.8% | 22.5% | 44.1% |
| calling_station | fixed | 1.9% | 46.5% | 9.1% | 42.5% |
| calling_station | adaptive | 2.3% | 34.6% | 15.2% | 47.9% |
| maniac | fixed | 35.3% | 3.2% | 30.7% | 30.8% |
| maniac | adaptive | 18.3% | 0.1% | 45.1% | 36.6% |
| random_profile | fixed | 25.9% | 13.6% | 25.0% | 35.5% |
| random_profile | adaptive | 17.6% | 9.9% | 34.4% | 38.1% |
| aggressive->conservative | fixed | 25.4% | 16.7% | 23.1% | 34.8% |
| aggressive->conservative | adaptive | 15.9% | 12.8% | 37.9% | 33.3% |
| conservative->aggressive | fixed | 25.5% | 16.5% | 23.1% | 34.9% |
| conservative->aggressive | adaptive | 24.7% | 14.5% | 29.7% | 31.2% |
| periodic (every 250) | fixed | 25.5% | 16.7% | 22.9% | 34.9% |
| periodic (every 250) | adaptive | 20.5% | 14.4% | 33.6% | 31.5% |
