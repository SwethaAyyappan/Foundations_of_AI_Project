# Starting trust in the opponent's raises

Adaptive agent (look-ahead policy, change-detection model, trust learned from showdowns). 200 hands x 40 seeds per opponent and starting value, same deals for every starting value. Payoff per hand for our agent; ± is a 95% interval over seeds. "vs default" is the paired difference from the default start of 50%; * = the interval excludes zero.

## Payoff vs the default start, first 50 hands

| Opponent | start 0% | start 25% | start 50% | start 75% | start 90% |
|---|---|---|---|---|---|
| aggressive | -0.032 ± 0.047 | -0.019 ± 0.049 | (default) | +0.027 ± 0.061 | +0.085 ± 0.068 * |
| conservative | -0.068 ± 0.024 * | -0.039 ± 0.020 * | (default) | +0.046 ± 0.026 * | +0.087 ± 0.030 * |
| random | +0.023 ± 0.094 | -0.044 ± 0.071 | (default) | -0.119 ± 0.098 * | -0.179 ± 0.120 * |
| calling_station | -0.010 ± 0.013 | -0.009 ± 0.010 | (default) | +0.003 ± 0.011 | +0.004 ± 0.016 |
| maniac | -0.026 ± 0.017 * | -0.010 ± 0.015 | (default) | +0.013 ± 0.025 | +0.016 ± 0.026 |
| cfr | -0.008 ± 0.083 | +0.019 ± 0.064 | (default) | +0.070 ± 0.071 | +0.016 ± 0.078 |
| **average** | -0.020 | -0.017 | (default) | +0.007 | +0.005 |

## Payoff vs the default start, all 200 hands

| Opponent | start 0% | start 25% | start 50% | start 75% | start 90% |
|---|---|---|---|---|---|
| aggressive | -0.003 ± 0.020 | +0.005 ± 0.018 | (default) | +0.007 ± 0.022 | +0.035 ± 0.024 * |
| conservative | -0.027 ± 0.011 * | -0.022 ± 0.009 * | (default) | +0.015 ± 0.009 * | +0.029 ± 0.012 * |
| random | +0.023 ± 0.054 | +0.021 ± 0.051 | (default) | -0.073 ± 0.061 * | -0.079 ± 0.069 * |
| calling_station | -0.004 ± 0.005 | -0.004 ± 0.004 | (default) | +0.002 ± 0.003 | +0.004 ± 0.005 |
| maniac | -0.007 ± 0.004 * | -0.003 ± 0.004 | (default) | +0.003 ± 0.006 | +0.004 ± 0.006 |
| cfr | -0.017 ± 0.041 | -0.018 ± 0.042 | (default) | +0.033 ± 0.042 | +0.024 ± 0.042 |
| **average** | -0.006 | -0.004 | (default) | -0.002 | +0.003 |
