# Adaptive vs fixed agent: results

2000 hands per seed, 5 seeds per matchup, seats swapped every hand. Payoffs are average RLCard payoff per hand for our agent (positive = winning); ± is a 95% confidence interval over seeds. Both agents play the same deals, so the difference column is a paired comparison.

## Table 1 - Performance against each opponent type

| Opponent | Fixed | Adaptive | Adaptive − Fixed | Hands won (F / A) |
|---|---|---|---|---|
| aggressive | -0.208 ± 0.063 | +0.677 ± 0.068 | +0.885 ± 0.079 * | 21.0% / 36.2% |
| conservative | -0.039 ± 0.049 | +0.064 ± 0.052 | +0.103 ± 0.013 * | 47.2% / 50.6% |
| random | +0.549 ± 0.057 | +0.592 ± 0.066 | +0.043 ± 0.056 | 64.5% / 65.1% |
| aggressive->conservative | -0.102 ± 0.051 | +0.350 ± 0.099 | +0.452 ± 0.140 * | 34.2% / 42.1% |
| conservative->aggressive | -0.123 ± 0.055 | +0.033 ± 0.031 | +0.156 ± 0.050 * | 34.3% / 37.8% |
| periodic (every 250) | -0.098 ± 0.059 | +0.111 ± 0.039 | +0.209 ± 0.074 * | 34.4% / 38.3% |

\* the 95% interval of the difference excludes zero.

## Table 2 - Strategy switching

Average payoff in the W hands before a switch, the W hands right after it, and the last W hands before the next switch (settled), averaged over every switch in the match. Recovery = settled − just after.

| Opponent | Agent | W | Before switch | Just after | Settled | Recovery |
|---|---|---|---|---|---|---|
| aggressive->conservative | fixed | 200 | -0.074 ± 0.250 | -0.057 ± 0.102 | -0.035 ± 0.115 | +0.022 |
| aggressive->conservative | adaptive | 200 | +0.975 ± 0.277 | -0.133 ± 0.074 | -0.021 ± 0.122 | +0.112 |
| conservative->aggressive | fixed | 200 | +0.001 ± 0.104 | -0.214 ± 0.182 | -0.296 ± 0.242 | -0.082 |
| conservative->aggressive | adaptive | 200 | +0.128 ± 0.137 | +0.114 ± 0.273 | -0.039 ± 0.228 | -0.152 |
| periodic (every 250) | fixed | 62 | -0.085 ± 0.112 | -0.118 ± 0.096 | -0.051 ± 0.094 | +0.067 |
| periodic (every 250) | adaptive | 62 | +0.268 ± 0.185 | +0.021 ± 0.067 | +0.196 ± 0.114 | +0.175 |

## Table 3 - How each agent plays (share of its actions)

| Opponent | Agent | Fold | Check | Call | Raise |
|---|---|---|---|---|---|
| aggressive | fixed | 30.6% | 10.0% | 27.9% | 31.5% |
| aggressive | adaptive | 16.7% | 6.7% | 45.3% | 31.3% |
| conservative | fixed | 18.5% | 26.2% | 16.6% | 38.7% |
| conservative | adaptive | 19.0% | 21.7% | 21.5% | 37.8% |
| random | fixed | 18.2% | 17.8% | 23.9% | 40.1% |
| random | adaptive | 16.7% | 17.8% | 22.4% | 43.1% |
| aggressive->conservative | fixed | 25.5% | 16.7% | 23.2% | 34.7% |
| aggressive->conservative | adaptive | 15.6% | 12.5% | 38.5% | 33.4% |
| conservative->aggressive | fixed | 25.4% | 16.8% | 23.3% | 34.5% |
| conservative->aggressive | adaptive | 24.4% | 14.2% | 29.7% | 31.7% |
| periodic (every 250) | fixed | 25.5% | 16.6% | 23.2% | 34.7% |
| periodic (every 250) | adaptive | 20.2% | 14.2% | 34.0% | 31.6% |
