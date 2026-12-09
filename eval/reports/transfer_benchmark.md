# Synthetic transfer benchmark

Fixed synthetic context differences and a planted near-first cueing effect. Train on days 0-2. Warm up new learners on days 10-11 and score day 12 one response ahead on repeated item families. Estimate battery scores and order effects separately on day 10, each learner's first exposure. Equal pair weights; unanchored difficulties fixed at zero.

80 training learners, 40 held-out learners, 240 scored responses.

| Model | Log-loss | Brier | ECE (10 bins) |
|---|---:|---:|---:|
| pooled | 0.6808 | 0.2436 | 0.0846 |
| context_specific | 0.5973 | 0.2044 | 0.0904 |

## Observed battery scores

Equal-weight matched scores with 95% learner-bootstrap intervals. Provenance is `observed_battery_gap`.

| Group | Near | Far | Near minus Far |
|---|---:|---:|---:|
| All | 0.700 [0.633, 0.767] | 0.325 [0.233, 0.417] | 0.375 [0.258, 0.483] |
| far_first | 0.717 [0.633, 0.800] | 0.283 [0.150, 0.433] | 0.433 [0.250, 0.583] |
| near_first | 0.683 [0.583, 0.783] | 0.367 [0.250, 0.483] | 0.317 [0.167, 0.467] |
| Near-first minus far-first | -0.033 [-0.167, 0.100] | 0.083 [-0.100, 0.267] | -0.117 [-0.333, 0.117] |

The arm contrast uses independent within-arm learner resampling. Order effects and model comparisons describe this simulator only. The JSON includes matched scores and simultaneous exact intervals for every held-out learner.
