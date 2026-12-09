# Synthetic transfer benchmark

Fixed synthetic context differences and a planted near-first cueing effect. Train on days 0-2. Warm up new learners on days 10-11 and score day 12 one response ahead on repeated item families. Estimate battery scores and order effects separately on day 10, each learner's first exposure. Equal pair weights; unanchored difficulties fixed at zero.

80 training learners, 40 held-out learners, 480 scored responses across 6 pairs.

| Model | Log-loss | Brier | ECE (10 bins) |
|---|---:|---:|---:|
| pooled | 0.6451 | 0.2268 | 0.0219 |
| context_specific | 0.5531 | 0.1844 | 0.0354 |

## Observed battery scores

Equal-weight matched scores with 95% learner-bootstrap intervals. Provenance is `observed_battery_gap`.

| Group | Near | Far | Near minus Far |
|---|---:|---:|---:|
| All | 0.704 [0.633, 0.775] | 0.325 [0.258, 0.392] | 0.379 [0.292, 0.463] |
| far_first | 0.708 [0.608, 0.808] | 0.292 [0.192, 0.400] | 0.417 [0.308, 0.517] |
| near_first | 0.700 [0.592, 0.792] | 0.358 [0.258, 0.459] | 0.342 [0.192, 0.467] |
| Near-first minus far-first | -0.008 [-0.142, 0.125] | 0.067 [-0.067, 0.208] | -0.075 [-0.250, 0.083] |

The arm contrast uses independent within-arm learner resampling. Order effects and model comparisons describe this simulator only. The JSON includes matched scores and simultaneous exact intervals for every held-out learner.
