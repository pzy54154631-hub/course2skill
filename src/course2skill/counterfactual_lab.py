"""DeltaTransfer-Bench: paired, seeded experiments on twelve synthetic systems.

A replay uses the same exogenous draws for every action on a task. Actions change
the estimator, operating policy, or validation design inside the family model.
The comparator and units are family-specific; raw errors are never pooled.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real
from typing import Callable

import numpy as np
from scipy.special import erfc, ndtr, ndtri, stdtr
from scipy.signal import lfilter

__all__ = [
    "LEVELS", "LEVEL_METADATA", "list_scenarios", "get_scenario", "simulate_scenario",
    "evaluate_counterfactual_response", "benchmark_reference_agents",
]

LEVELS = ("L0", "L1", "L2", "L3")
PROVENANCE = "executable_counterfactual_simulator"
KEEP = "keep_baseline_no_change"


def _level(en, zh, description_en, description_zh):
    return dict(label_en=en, label_zh=zh, description_en=description_en, description_zh=description_zh)


LEVEL_METADATA = {
    "L0": _level("Clean Textbook Baseline", "教科书基线", "Check the reference assumptions.", "检查基准假设。"),
    "L1": _level("Single Assumption Violation", "单一假设失效", "Diagnose one changed assumption.", "诊断一项失效假设。"),
    "L2": _level("Compound Production Failure", "复合生产故障", "Diagnose two interacting changes.", "诊断两项相互作用的变化。"),
    "L3": _level("Null-Trap Calibration Control", "零假设校准对照", "Verify an operating system with adequate controls.", "验证现有控制措施是否有效。"),
}


@dataclass(frozen=True)
class Run:
    estimate: float
    target: float
    signals: dict

    @property
    def error(self):
        return float(abs(self.estimate - self.target))


def _experiment(rng, level, s, actions):
    # Gaussian null score increments. Selective loss of high arm-B responses
    # creates both a count imbalance and a truncated-normal mean shift.
    looks = 18
    interim = round(8 * s)
    n = 220
    keep_b = (0.5 - 0.05 * s) / (0.5 + 0.05 * s) if level == "L2" else 1.
    if "restore_assignment_logs" in actions:
        keep_b = 1.
    nb = round(n * keep_b)
    z = rng.standard_normal((1024, looks))
    shift = 0.
    variance_b = 1.
    if keep_b < 1:
        cut = ndtri(keep_b)
        # In one fifth of logging partitions loss depends on the response;
        # the other partitions thin uniformly at the same retention rate.
        shift = .2 * np.exp(-cut**2 / 2) / (np.sqrt(2 * np.pi) * keep_b)
        variance_b -= cut * shift + shift**2
    increments = z * np.sqrt((1/n + variance_b/nb) / (1/n + 1/nb)) + shift / np.sqrt(1/n + 1/nb)
    scores = np.abs(np.cumsum(increments, axis=1)) / np.sqrt(np.arange(1, looks + 1))
    fixed_cut = ndtri(.975)
    reference = (np.abs(z.sum(axis=1)) / np.sqrt(looks) > fixed_cut).mean()
    monitoring = level != "L0"
    spending = level == "L3" or "spend_alpha" in actions
    scores = scores[:, [*range(interim), looks-1]]
    alpha = np.full(interim+1, .05)
    if spending:
        # Prespecified union-bound spending with most alpha reserved for close.
        alpha[:-1] = .0005 / interim
        alpha[-1] = .0495
    rejects = scores > ndtri(1 - alpha / 2)
    rate = (rejects.any(axis=1) if monitoring else rejects[:, -1]).mean()
    chi2 = looks * (n - nb)**2 / (n + nb)
    return Run(rate, reference, dict(empirical_fpr=rate, srm_chi2_p=erfc(np.sqrt(chi2/2)),
               allocation_fraction=n/(n+nb), cumulative_alpha=alpha.sum() if monitoring else alpha[-1]))


def _preprocess(rng, level, s, actions):
    # Group target means are a supervised preprocessing step. Training targets
    # use independent historical replicates; validation labels must stay unseen.
    n = 192
    x, u, test_x, test_u, v, history, innovation = rng.normal(size=(7, n))
    collinear = level == "L2"
    eps = .0004 / s if collinear else 1.
    train = np.column_stack((x, x + eps*u if collinear else u, history))
    live = np.column_stack((test_x, test_x + eps*test_u if collinear else test_u, history))
    raw = live.copy()
    y_train = .2*(x + u) + history
    y_val = .2*(test_x + test_u) + history + innovation
    leak = min(.9, .44 * s) if level in ("L1", "L2") and "fit_train_only" not in actions else 0.
    raw[:, 2] = (1-leak)*history + leak*y_val
    if collinear:
        # Bounded sensor error in an almost-null direction amplifies coefficients.
        live[:, 1] += .01 * v
    fit = np.vstack((train, raw)) if leak else train
    mean, sd = fit.mean(axis=0), fit.std(axis=0)
    a = (train - mean) / sd
    left, singular, right = np.linalg.svd(a, full_matrices=False)
    penalty = .001 if "ridge_regularize" in actions else 0.
    coef = right.T @ ((singular / (singular**2 + penalty)) * (left.T @ (y_train-y_train.mean())))
    def rmse(matrix):
        pred = (matrix-mean)/sd @ coef + y_train.mean()
        return np.sqrt(np.mean((pred-y_val)**2))
    validation, deployed = rmse(raw), rmse(live)
    return Run(validation, deployed, dict(condition_number=singular[0]/singular[-1],
               validation_label_weight=leak, validation_rmse=validation, deployment_rmse=deployed))


def _gradient(rng, level, s, actions):
    changed = level in ("L1", "L2")
    scale = np.clip(200*s, 100, 500) if changed else 1.
    curvature = np.array([1., scale**2])
    if "standardize_features" in actions:
        curvature[:] = 1.
    noise = rng.normal(0, .002, (12, 2)) if level == "L3" else np.zeros((12, 2))
    if level == "L2":
        noise += s * 30 * rng.standard_t(2, size=noise.shape)
    state = np.ones(2)
    for shock in noise:
        # Robust clipping of per-batch innovations around the model gradient.
        update = np.clip(shock, -.01, .01) if "clip_innovations" in actions else shock
        state -= .6 * (curvature * state + update)
    loss = .5 * (curvature @ state**2)
    return Run(loss, 0., dict(feature_scale_ratio=scale, max_gradient_innovation=np.abs(noise).max(),
                              terminal_loss=loss, spectral_radius=np.max(np.abs(1 - .6 * curvature))))


def _bayes(rng, level, s, actions):
    # Exact integration over three score bins. Jitter redistributes evidence
    # within the positive screen while keeping sensitivity and specificity .95.
    pos = rng.uniform(.69, .71)
    given_case = np.array([.05, .95-pos, pos])
    given_clear = np.array([.95, .03, .02])
    rare = level != "L0"
    prior = .005 / s**.3 if rare else .5
    fn = 20. if level in ("L2", "L3") else 1.
    fit_prior = prior if level == "L3" or "update_prior" in actions else .5
    threshold = 1/(1+fn) if level == "L3" or "price_errors" in actions else .5
    mass_case, mass_clear = prior*given_case, (1-prior)*given_clear
    mass = mass_case + mass_clear
    posterior = mass_case/mass
    fitted = fit_prior*given_case/(fit_prior*given_case + (1-fit_prior)*given_clear)
    def loss(scores, cutoff):
        # Unit Brier loss for a probability report plus operating decision cost.
        brier = mass_case @ (1-scores)**2 + mass_clear @ scores**2
        return brier + np.where(scores >= cutoff, mass_clear, fn*mass_case).sum()
    optimum = loss(posterior, 1/(1+fn))
    return Run(loss(fitted, threshold), optimum, dict(ppv=mass_case[1:].sum()/mass[1:].sum(),
               prior_mismatch=abs(fit_prior-prior), threshold_gap=abs(threshold-1/(1+fn)),
               naive_threshold_excess_cost=loss(posterior, .5)-optimum, live_prevalence=prior))


def _survival(rng, level, s, actions):
    n = 3072
    # Stratified inverse-CDF samples reduce Monte Carlo noise in the mean.
    exponential = -np.log((np.arange(n)+rng.random(n))/n)
    renewal = .5
    cliff = .20 + .05*s if level == "L2" else 0.
    jumped = (exponential > renewal) & (rng.random(n) < cliff)
    lifetime = np.where(jumped, renewal, exponential)
    # Independent administrative cap remains beyond the identified renewal day.
    cap = max(.55, -np.log(.45) / s**.6) if level != "L0" else np.inf
    time = np.minimum(lifetime, cap)
    event = lifetime <= cap
    hazard = event.sum()/time.sum()
    atom = (time == renewal) & event
    at_risk = (time >= renewal).sum()
    q = atom.sum()/at_risk
    likelihood = level == "L3" or "use_censored_likelihood" in actions
    # Under the naive sample-mean estimator active cases are counted at the cap.
    estimate = 1/hazard if likelihood else time.mean()
    if "fit_renewal_atom" in actions:
        total_events = event.sum() if likelihood else n
        continuous_rate = (total_events - atom.sum()) / time.sum()
        estimate = (1 - q*np.exp(-continuous_rate*renewal))/continuous_rate
    truth = 1 - cliff*np.exp(-renewal)
    return Run(estimate, truth, dict(censored_fraction=1-event.mean(), renewal_atom=q,
               hazard_mle=hazard, events_counted_fraction=event.mean() if likelihood else 1.))


def _temporal(rng, level, s, actions):
    # Panels of independent forecast origins sharing an AR coefficient. Shuffled
    # five-fold interpolation sees future neighbors; production forecasts six
    # steps ahead using only the last available outcome (random-walk forecast).
    panels, length, horizon = 256, 100, 6
    phi = min(.97, .68 + .14*s) if level in ("L1", "L2") else 0.
    noise = rng.normal(size=(panels, length))
    noise[:, 0] /= np.sqrt(1-phi**2)
    y = lfilter([1.], [1., -phi], noise, axis=1)
    split = 70
    y[:, split:] += 4*s if level == "L2" else 0.
    walk = level == "L3" or "walk_forward" in actions
    historical = np.arange(20, split)
    rollout = np.arange(split, split+horizon)
    shift = abs(y[:, rollout].mean()-y[:, historical].mean())
    live_blocks = "holdout_new_regime" in actions and shift > .6
    lag_corr = np.corrcoef(y[:, 1:split].ravel(), y[:, :split-1].ravel())[0, 1]
    def forecast_error(origins, causal):
        if causal:
            # Expanding mean on iid panels; persistence at the forecast origin
            # for dependent panels (the same production rule in every fold).
            if lag_corr > .4:
                pred = y[:, origins-horizon]
            else:
                pred = np.cumsum(y, axis=1)[:, origins-horizon] / (origins-horizon+1)
        else:
            folds = fold_ids[origins]
            training = fold_ids[None, :] != folds[:, None]
            # Fold training is restricted to the evaluation period's history.
            training[:, origins[-1]+1:] = False
            if lag_corr > .4:
                index = np.arange(length)
                past = np.where(training & (index < origins[:, None]), index, -1).max(axis=1)
                future = np.where(training & (index > origins[:, None]), index, length).min(axis=1)
                future = np.where(future == length, past, future)
                pred = (y[:, past] + y[:, future])/2
            else:
                # Five fold means suffice for every iid validation prediction.
                cutoff = origins[-1]+1
                means = np.stack([y[:, :cutoff][:, fold_ids[:cutoff] != k].mean(axis=1)
                                  for k in range(5)], axis=1)
                pred = means[:, folds]
        return np.mean((y[:, origins]-pred)**2)
    fold_ids = rng.permutation(length) % 5
    estimate = forecast_error(rollout if live_blocks else historical, walk)
    target = forecast_error(rollout, True)
    return Run(estimate, target, dict(lag1_correlation=lag_corr, shuffled_folds=float(not walk),
               rollout_mean_shift=shift,
               validation_mse=estimate, rollout_mse=target))


def _response_times(arrivals, service):
    """FCFS departure minus arrival via the prefix form of Lindley's recursion."""
    work = np.cumsum(service)
    idle = np.maximum.accumulate(np.maximum(0., arrivals - (work-service)))
    return work + idle - arrivals


def _queue(rng, level, s, actions):
    n = 2048
    arrivals = np.cumsum(rng.exponential(1., n))
    jobs = rng.exponential(1., n)
    changed = level in ("L1", "L2")
    serial = changed and "partition_lock" not in actions
    service_mean = .25 + .65 * s**.35 if serial else .25
    # Retries from upstream timeout clients join the same FCFS server.
    can_retry = rng.random(n)
    retrying = level in ("L2", "L3")
    bounded = level == "L3" or "bound_retries" in actions
    retry = (can_retry < min(.95, .52*s)) & retrying
    if bounded:
        # Circuit opens on overload. Only isolated half-open probes enter.
        retry &= np.diff(arrivals, prepend=0.) > 4
    extra = (arrivals + rng.uniform(.05, .45, n))[retry]
    schedule = np.concatenate((arrivals, extra))
    work = np.concatenate((jobs, jobs[retry])) * service_mean
    order = np.argsort(schedule)
    times = _response_times(schedule[order], work[order])
    p99 = np.quantile(times, .99)
    ref = np.quantile(_response_times(arrivals, .25*jobs), .99)
    return Run(ref, p99, dict(p99_ms=p99, utilization=work.sum()/arrivals[-1],
               retry_fraction=retry.mean(), mean_lock_service_ms=service_mean*jobs.mean(), sla_ms=4.))


def _replica(rng, level, s, actions):
    n, shards = 2048, 8
    arrivals = np.cumsum(rng.exponential(.42, n))
    service = rng.uniform(.85, 1.15, n)
    uniform = rng.random(n)
    ranks = np.arange(1, shards+1)
    skew = level == "L2" and "rebalance_shards" not in actions
    weights = ranks.astype(float)**(-1.6*s if skew else 0.)
    def latency(prob):
        assignment = np.searchsorted(np.cumsum(prob/prob.sum()), uniform)
        times = np.empty(n)
        for shard in range(shards):
            idx = assignment == shard
            if idx.any():
                times[idx] = _response_times(arrivals[idx], service[idx])
        return times, (assignment == 0).mean()
    base, _ = latency(np.ones(shards))
    times, hot_share = latency(weights)
    has_replica = level != "L0"
    replay_lag = rng.exponential(6*s, n) if has_replica else np.zeros(n)
    read_primary = level in ("L0", "L3") or "pin_session_primary" in actions
    read_age = rng.uniform(.1, 2., n)
    wait = np.zeros(n) if read_primary else np.maximum(0., replay_lag - read_age)
    # Freshness latency includes waiting for the session's write watermark.
    fresh = np.quantile(times + wait, .99)
    return Run(np.quantile(base, .99), fresh, dict(stale_fraction=(wait>0).mean(),
               shard0_share=hot_share, p99_fresh_ms=fresh, p99_service_ms=np.quantile(times, .99),
               replica_lag_p95_ms=np.quantile(replay_lag, .95)))


def _causal(rng, level, s, actions):
    # Replicate estimation across independent outcome shocks at a fixed, blocked
    # continuous-dose design. Orthogonal columns give exact covariate balance
    # in the randomized control and a controlled partial first-stage F.
    n = 96
    x = rng.normal(size=(n, 3))
    z, severity, independent = (np.linalg.qr(x-x.mean(axis=0))[0] * np.sqrt(n)).T
    confounded = level in ("L1", "L2")
    conf = .9*np.sqrt(s) if confounded else 0.
    weak = level == "L2" and "strengthen_encouragement" not in actions
    strength = .06 / s**.4 if weak else 1.3
    dose = strength*z + conf*severity + independent
    truth = 1.
    outcome = truth*dose + (2+2*s)*severity + rng.normal(0, .35, (96, n))
    # Adjust both estimators for the recorded pre-treatment covariate.
    adjusted = "adjust_confounder" in actions
    residual = dose - (dose@severity/n)*severity if adjusted else dose
    ols = (outcome @ residual)/(residual@residual)
    iv = (outcome @ z)/(dose@z)
    errors = np.concatenate((ols-truth, iv-truth))
    explained = (dose@z/n)*z
    unexplained = dose - explained - (dose@severity/n)*severity
    first_f = (explained@explained) / ((unexplained@unexplained)/(n-3))
    corr = np.corrcoef(dose, severity)[0, 1]
    balance_p = 2*stdtr(n-2, -abs(corr)*np.sqrt((n-2)/(1-corr**2)))
    return Run(np.sqrt(np.mean(errors**2)), 0., dict(ols_effect=ols.mean(), iv_sd=iv.std(),
               first_stage_f=first_f, covariate_correlation=corr, balance_p=balance_p))


def _hedge(rng, level, s, actions):
    # Zero rates, unit maturity, one short ATM call. Self-financing stock/cash
    # account with proportional execution costs. A traded same-strike put
    # overlay spans the jump via put-call parity.
    paths, steps, sigma, strike = 96, 64, .2, 100.
    innovation = rng.normal(size=(paths, steps))
    log_return = sigma/np.sqrt(steps)*innovation - .5*sigma**2/steps
    base = np.column_stack((np.full(paths, strike), strike*np.exp(np.cumsum(log_return, axis=1))))
    jump = level == "L2"
    spot = base.copy()
    if jump:
        # A single scheduled gap per path, independently up/down.
        multiplier = np.exp(rng.choice([-1., 1.], paths)*.24*s)
        spot[:, steps//2:] *= multiplier[:, None]
    impaired = level in ("L1", "L2")
    liquid = "route_liquid_rebalances" in actions
    spread = .006*s if impaired and not liquid else .00002 if level == "L3" else 0.
    stride = 8 if impaired and not liquid else 1
    premium = strike*(2*ndtr(.5*sigma)-1)
    def tail_loss(prices, every, half_spread, use_put=False):
        if use_put:
            # Buy stock plus put and borrow strike. Pay spread on entry.
            terminal = prices[:, -1] + np.maximum(strike-prices[:, -1], 0.) - strike
            pnl = terminal - np.maximum(prices[:, -1]-strike, 0.) - half_spread*(strike+premium)
        else:
            dates = np.arange(0, steps, every)
            start = prices[:, dates]
            tau = 1-dates/steps
            delta = ndtr((np.log(start/strike)+.5*sigma**2*tau)/(sigma*np.sqrt(tau)))
            change = np.diff(delta, axis=1, prepend=0.)
            fees = (half_spread*np.abs(change)*start).sum(axis=1)
            pnl = premium + (delta*(prices[:, dates+every]-start)).sum(axis=1)
            pnl -= np.maximum(prices[:, -1]-strike, 0.) + fees
        return -np.sort(pnl)[:max(1, paths//10)].mean()
    reference = tail_loss(base, 1, 0.)
    actual = tail_loss(spot, stride, spread, "buy_jump_protection" in actions)
    # Tracking mandate is an upper bound on expected shortfall.
    allowance = reference + .01*premium
    return Run(0., max(0., actual-allowance), dict(tail_loss=actual, half_spread=spread,
               rebalance_steps=stride, overnight_log_gap=np.abs(np.log(spot[:, steps//2]/base[:, steps//2])).max(),
               frictionless_tail_loss=reference))


def _control(rng, level, s, actions):
    # First-order plant dx/dt = u - x, PID with filtered derivative on the
    # measured output. A temporary high setpoint stresses actuator headroom.
    dt, ticks = .1, 480
    stressed = level != "L0"
    aw = level == "L3" or "back_calculate" in actions
    limit = 1.4 if stressed else np.inf
    high = 1.5 + 1.6*s if stressed else 1.
    total_drift = .5*s if level == "L2" else 0.
    noise = rng.normal(0, .002, ticks) if level == "L3" else np.zeros(ticks)
    x = integral = prev = derivative = 0.
    overshoot = peak_i = missed_tracking = 0.
    tail = []
    for k, err in enumerate(noise):
        ref = high if k < 40 else 1.
        drift = total_drift*k/(ticks-1)
        reading = x + err + drift
        if "calibrate_sensor" in actions:
            reading -= drift  # reference-sensor calibration
        derivative = .7*derivative + .3*(reading-prev)/dt
        command = 2*(ref-reading) + integral - .05*derivative
        applied = min(limit, max(-limit, command))
        tracking = 2*(applied-command) if aw else 0.
        missed_tracking += abs(command-applied+tracking/2)*dt
        integral += dt * (1.2*(ref-reading) + tracking)
        peak_i = max(peak_i, abs(integral))
        x += dt*(applied-x)
        prev = reading
        # Recovery spec after a two-time-constant settling allowance.
        if k >= 60:
            overshoot = max(overshoot, x-1.)
        if k >= ticks-20:
            tail.append(x-1.)
    offset = abs(np.mean(tail))
    return Run(100*(overshoot+offset), 0., dict(overshoot_pct=100*overshoot,
               uncompensated_saturation=missed_tracking, sensor_drift=total_drift, steady_error=offset,
               integral_peak=peak_i))


def _cohort(rng, level, s, actions):
    # Equal-sized severity strata; constant causal RD. Block randomization and
    # stratified uniforms reduce finite-cohort noise in all four risk cells.
    n = 2000
    confounded = level != "L0"
    imbalance = .32*min(s, 1.4) if confounded else 0.
    treated_n = [round(n*(.5-imbalance)), round(n*(.5+imbalance))]
    counts = np.zeros((2, 2))
    events = np.zeros((2, 2))
    loss = np.zeros((2, 2))
    rd = -.12
    for h, nt in enumerate(treated_n):
        for a, count in enumerate((n-nt, nt)):
            risk = (.23 if h == 0 else .73) + rd*a
            event = ((np.arange(count)+rng.random(count))/count) < risk
            # Informative loss of healthy treated and ill comparison patients.
            susceptible = event != bool(a)
            missing = (rng.random(count) < min(.85, .45*s)) & susceptible & (level == "L2")
            observed = ~missing if "recover_followup" not in actions else np.ones(count, bool)
            counts[h, a] = observed.sum()
            events[h, a] = event[observed].sum()
            loss[h, a] = 1-observed.mean()
    crude = np.diff(events.sum(axis=0)/counts.sum(axis=0))[0]
    risks = events/counts
    weights = np.prod(counts, axis=1)/counts.sum(axis=1)
    mh = np.average(risks[:, 1]-risks[:, 0], weights=weights)
    stratify = level == "L3" or "mh_stratify" in actions
    return Run(mh if stratify else crude, rd, dict(crude_rd=crude, mh_rd=mh,
               severity_imbalance=(treated_n[1]-treated_n[0])/n,
               max_dropout=loss.max(), adjustment_gap=abs(crude-mh) if not stratify else 0.))


@dataclass(frozen=True)
class Signature:
    violation: tuple
    intervention: tuple
    check: tuple
    detect: Callable[[dict], bool]


@dataclass(frozen=True)
class Family:
    id: str
    discipline: str
    concept: str
    title: tuple
    assumption: tuple
    formula: str
    metric: tuple
    description: tuple
    signatures: tuple
    distractor: tuple
    surface: Callable[[dict], bool]
    run: Callable


# Each detector consumes observable telemetry only. The deliberately limited
# surface policy gets one scalar check; it never evaluates a second signature.
_FAMILIES = (
    Family("stat_testing_to_ab_experimentation", "ds_math", "hypothesis_testing_power",
           ("Monitoring an online experiment", "在线实验监控"),
           ("The null test has a prespecified error budget and intact assignment logs.", "零假设检验预先分配错误预算，且分组日志完整。"),
           r"Z_k=(\bar X_A-\bar X_B)/\sqrt{1/n_A+1/n_B}",
           ("Null rejection frequency", "零假设拒绝率", "fraction"),
           ("Compare the monitored rejection frequency with the paired fixed-horizon null runs. Selective logging changes both allocation and the score distribution.",
            "比较逐次监控与同批固定终点实验的误报率。选择性记录会同时改变样本比例和统计量分布。"),
           (Signature(("repeated_peeking", "Repeated unadjusted looks", "重复查看未校正"), ("spend_alpha", "Allocate alpha across looks", "按查看次数分配显著性预算"),
                      ("audit_alpha", "Sum the planned look-wise alpha", "核查各次显著性预算总和"), lambda d: d["cumulative_alpha"] > .051),
            Signature(("sample_ratio_mismatch", "Selective assignment logging", "分组日志选择性缺失"), ("restore_assignment_logs", "Reconcile original assignments", "恢复原始分组日志"),
                      ("check_srm", "Test allocation against 1:1", "检验分流是否均等"), lambda d: d["srm_chi2_p"] < .05)),
           ("clustered_visits", "Repeated visitors within blocks", "区组内访客重复"), lambda d: d["empirical_fpr"] > .075, _experiment),
    Family("linalg_svd_to_stable_ml_preprocessing", "ds_math", "svd_conditioning_projection",
           ("Auditing a validation pipeline", "验证流水线审计"),
           ("Feature fitting is confined to training observations and measurement perturbations are small relative to singular values.", "仅使用训练数据拟合特征，测量扰动相对奇异值很小。"),
           r"X=U\Sigma V^\top,\quad \hat\beta_\lambda=V(\Sigma^2+\lambda I)^{-1}\Sigma U^\top y",
           ("Prediction RMSE", "预测均方根误差", "response units"),
           ("Compare validation RMSE with deployment RMSE for the fitted model. Group target encoding can borrow validation outcomes; sensor noise amplifies nearly singular directions.",
            "比较拟合模型在验证与部署时的均方根误差。目标编码可能借用验证标签，传感器噪声会放大近奇异方向的误差。"),
           (Signature(("fit_before_split", "Validation labels enter feature fitting", "特征拟合使用验证标签"), ("fit_train_only", "Fit encoding and scaling on training records", "仅用训练记录拟合编码和缩放"),
                      ("trace_fit_rows", "Trace validation rows in the fit", "追踪验证行是否参与拟合"), lambda d: d["validation_label_weight"] > 0),
            Signature(("near_collinearity", "Nearly dependent features", "特征近似共线"), ("ridge_regularize", "Regularize small singular values", "正则化小奇异值"),
                      ("inspect_spectrum", "Inspect the singular spectrum", "检查奇异值谱"), lambda d: d["condition_number"] > 1000)),
           ("label_inversion", "Reversed outcome coding", "结果标签反转"), lambda d: d["validation_label_weight"] > .18, _preprocess),
    Family("calc_gradients_to_optimization_diagnostics", "ds_math", "gradients_taylor_approximation",
           ("Quadratic optimizer stability", "二次优化器稳定性"),
           ("The step size resolves all curvature directions and gradient noise is small.", "步长适配各方向曲率，梯度噪声较小。"),
           r"w_{k+1}=w_k-\eta(Hw_k+\epsilon_k)",
           ("Terminal objective above minimum", "终点目标函数超额值", "objective units"),
           ("The spectral radius measures stability of the quadratic update. Large gradient innovations can displace even a rescaled iterate.",
            "谱半径决定二次迭代的稳定性。梯度突变在缩放后仍可能使迭代点偏离最优点。"),
           (Signature(("scale_mismatch", "Unequal feature scales", "特征尺度失衡"), ("standardize_features", "Optimize in standardized coordinates", "在标准化坐标中优化"),
                      ("check_curvature", "Inspect update spectral radius", "检查迭代谱半径"), lambda d: d["spectral_radius"] >= 1),
            Signature(("gradient_outliers", "Heavy-tailed gradient innovations", "重尾梯度扰动"), ("clip_innovations", "Clip batch gradient innovations", "裁剪批次梯度扰动"),
                      ("audit_gradient_tails", "Inspect gradient extremes", "检查梯度极值"), lambda d: d["max_gradient_innovation"] > .1)),
           ("flat_objective", "Vanishing curvature in all directions", "各方向曲率均消失"), lambda d: d["spectral_radius"] > 1, _gradient),
    Family("bayes_to_decision_thresholding", "ds_math", "bayes_theorem",
           ("Pricing a screening decision", "筛查决策成本"),
           ("Reported probabilities use live prevalence and the cutoff reflects both error costs.", "预测概率反映实际发生率，阈值计入两类错误成本。"),
           r"P(D\mid +)=\frac{Se\,\pi}{Se\,\pi+(1-Sp)(1-\pi)},\quad t^*=\frac{c_{FP}}{c_{FP}+c_{FN}}",
           ("Brier loss plus decision cost", "布里尔损失与决策成本之和", "loss per case"),
           ("The reference integrates calibrated probability loss and minimum decision cost over three score bins. PPV pools the two positive bins.",
            "基准在三个评分区间内积分校准概率损失和最小决策成本。阳性预测值合并两个阳性区间计算。"),
           (Signature(("prior_shift", "Calibration prior differs from live prevalence", "校准先验偏离实际发生率"), ("update_prior", "Reweight to live prevalence", "按实际发生率重加权"),
                      ("reconstruct_ppv", "Reconstruct PPV from live counts", "用实际频数重建阳性预测值"), lambda d: d["prior_mismatch"] > .01),
            Signature(("asymmetric_cost", "Threshold ignores asymmetric costs", "阈值忽略非对称成本"), ("price_errors", "Set the cost-optimal cutoff", "设置成本最优阈值"),
                      ("check_cost_curve", "Integrate expected decision costs", "计算期望决策成本"), lambda d: d["threshold_gap"] > .01)),
           ("sensitivity_decay", "Detector sensitivity has declined", "检测灵敏度下降"), lambda d: d["ppv"] < .15, _bayes),
    Family("mle_to_censored_and_misspecified_modeling", "ds_math", "mle",
           ("Estimating subscriber lifetime", "订阅周期估计"),
           ("Each observed exposure and event contributes to the likelihood and the hazard model fits renewals.", "所有观测时长和事件均计入似然，风险模型适配续费行为。"),
           r"\hat\lambda=d/\sum_i t_i",
           ("Mean lifetime", "平均生存时间", "time units"),
           ("Compare the estimated mean with the integral of the generating survival curve. Capped exposure contributes time; a renewal-day atom removes survivors discretely.",
            "将估计均值与生成模型生存曲线的积分比较。截尾记录贡献暴露时间，续费日的集中流失使存活人数离散下降。"),
           (Signature(("ignored_censoring", "Censored records treated as completed", "把删失记录当作完整事件"), ("use_censored_likelihood", "Use event and exposure likelihood", "使用事件与暴露似然"),
                      ("audit_risk_set", "Audit censor flags and exposure", "核查删失标记与暴露时长"), lambda d: d["events_counted_fraction"] + d["censored_fraction"] > 1.01),
            Signature(("renewal_cliff", "Renewal-day point hazard", "续费日集中风险"), ("fit_renewal_atom", "Fit a renewal-day hazard atom", "拟合续费日离散风险"),
                      ("check_renewal_hazard", "Estimate conditional renewal losses", "估计续费日条件流失率"), lambda d: d["renewal_atom"] > .01)),
           ("left_truncation", "Delayed entry into observation", "延迟进入观察期"), lambda d: d["censored_fraction"] > .2, _survival),
    Family("bias_variance_to_temporal_shift_validation", "ds_math", "bias_variance",
           ("Auditing a forecast backtest", "预测回测审计"),
           ("Validation uses the deployment horizon and includes the current regime.", "验证保留部署预测时距且包含当前状态。"),
           r"\mathrm{MSE}_h=E[(Y_{t+h}-\hat Y_{t+h\mid t})^2]",
           ("Forecast MSE", "预测均方误差", "squared response units"),
           ("Compare validation folds with a six-step rollout. Adjacent future observations enable interpolation; a level shift changes rollout errors at the boundary.",
            "将验证折与六步预测比较。相邻未来观测使插值成为可能，水平突变会改变状态边界附近的预测误差。"),
           (Signature(("future_neighbors", "Future neighbors in dependent folds", "相关验证折含未来邻点"), ("walk_forward", "Use expanding historical origins", "使用扩展窗口的历史预测起点"),
                      ("audit_fold_time", "Check fold ordering and horizon", "核查验证折顺序和时距"), lambda d: d["shuffled_folds"] and d["lag1_correlation"] > .4),
            Signature(("regime_shift", "New rollout level", "部署期间水平突变"), ("holdout_new_regime", "Replay matured rollout holdouts", "回放已有完整结果的新状态留出集"),
                      ("check_rollout_shift", "Compare historical and rollout means", "比较历史与部署均值"), lambda d: d["rollout_mean_shift"] > .6)),
           ("seasonal_aliasing", "Unresolved seasonal cycle", "未分辨季节周期"), lambda d: d["lag1_correlation"] > .6, _temporal),
    Family("cs_dsa_to_production_latency", "cs_swe", "queueing",
           ("Lookup latency under contention", "竞争条件下的查询延迟"),
           ("A constant-time lookup has adequate service capacity and retries are bounded.", "常数时间查询拥有充足处理能力，且重试次数有界。"),
           r"W_{i+1}=\max(0,W_i+S_i-A_i)",
           ("Queue response p99", "队列响应时间第99百分位", "ms"),
           ("Replay arrivals on a shared lock. The p99 includes queued work from originals and retries; the reference partitions the lock and serves original arrivals.",
            "在共享锁上回放请求。第99百分位包含原始及重试任务的等待，基准对锁分区并处理原始请求。"),
           (Signature(("lock_contention", "Serialized lock service", "锁竞争串行化"), ("partition_lock", "Partition the hot lock", "拆分热点锁"),
                      ("profile_lock", "Measure lock service and utilization", "测量锁服务时间与利用率"), lambda d: d["mean_lock_service_ms"] > .5),
            Signature(("retry_storm", "Unbounded retry traffic", "无上限重试流量"), ("bound_retries", "Gate retries with jittered half-open probes", "以带抖动的半开探测限制重试"),
                      ("measure_retry_load", "Measure retry traffic", "测量重试流量"), lambda d: d["retry_fraction"] > .07)),
           ("hash_collisions", "Degenerate hash buckets", "哈希桶退化"), lambda d: d["p99_ms"] > 4, _queue),
    Family("cs_db_to_distributed_consistency", "cs_swe", "distributed_consistency",
           ("Session freshness across shards", "跨分片会话新鲜度"),
           ("A session can see its committed write and shards have balanced service demand.", "会话可读到已提交写入，各分片负载均衡。"),
           r"T_{\rm fresh}=W+S+\max(0,L_{\rm replay}-A_{\rm read})",
           ("p99 time to fresh read", "读到最新提交的第99百分位耗时", "ms"),
           ("A read before its write watermark is stale. Fresh-response latency includes replication delay and the queue on the selected shard.",
            "在写入水位之前读取会得到旧版本。新鲜响应耗时包含复制延迟以及目标分片的队列等待。"),
           (Signature(("replica_lag", "Replica behind session watermark", "副本落后于会话水位"), ("pin_session_primary", "Route session reads to the primary", "将会话读取路由到主节点"),
                      ("check_watermarks", "Compare read and write watermarks", "比较读写水位"), lambda d: d["stale_fraction"] > .01),
            Signature(("hot_shard", "Zipf-skewed shard keys", "分片键呈齐普偏斜"), ("rebalance_shards", "Redistribute hot keys", "重新分配热点键"),
                      ("check_shard_load", "Measure per-shard arrivals", "测量各分片到达量"), lambda d: d["shard0_share"] > .17)),
           ("lost_commit", "Primary drops committed writes", "主节点丢失已提交写入"), lambda d: d["stale_fraction"] > .25, _replica),

    Family("econ_ols_to_causal_endogeneity", "econ_fin", "causal_inference",
           ("Identifying a dose effect", "剂量效应识别"),
           ("Assignment is exogenous and the instrument predicts treatment conditional on baseline covariates.", "分配具有外生性，且工具变量在控制基线协变量后能预测处理。"),
           r"\hat\beta_{IV}=\frac{Z^\top Y}{Z^\top D}",
           ("Pooled OLS and IV effect RMSE", "最小二乘与工具变量效应合并均方根误差", "effect units"),
           ("The exact dose effect is one. RMSE weights OLS and IV estimates equally across independent outcome draws; baseline imbalance biases OLS and weak encouragement destabilizes IV.",
            "真实单位剂量效应为一。对独立结果抽样中的两种估计等权计算均方根误差。基线不平衡使最小二乘有偏，弱鼓励使工具变量估计不稳定。"),
           (Signature(("omitted_confounder", "Omitted baseline confounder", "遗漏基线混杂变量"), ("adjust_confounder", "Adjust for the recorded baseline", "控制已记录基线变量"),
                      ("check_balance", "Check dose–covariate balance", "检查剂量和协变量平衡"), lambda d: abs(d["covariate_correlation"]) > .08),
            Signature(("weak_instrument", "Weak first stage", "弱第一阶段"), ("strengthen_encouragement", "Increase randomized encouragement strength", "加强随机鼓励强度"),
                      ("check_first_stage", "Compute the partial first-stage F", "计算第一阶段偏F统计量"), lambda d: d["first_stage_f"] < 4)),
           ("outcome_miscoding", "Outcome sign miscoded", "结果符号编码错误"), lambda d: d["balance_p"] < .05, _causal),
    Family("fin_bs_to_liquidity_slippage", "econ_fin", "delta_hedging",
           ("Hedge execution and gap risk", "对冲执行与跳跃风险"),
           ("Rebalancing is sufficiently liquid and continuous diffusion represents price changes.", "调仓流动性充足，连续扩散可描述价格变化。"),
           r"\Delta=\Phi(d_1),\quad V_T=V_0+\sum_t\Delta_t\,\Delta S_t-\sum_t c S_t|\Delta_t-\Delta_{t-1}|",
           ("Tail loss above tolerance", "超出容限的尾部损失", "currency per contract"),
           ("Average the worst decile of hedge losses. The mandate allows the fine-grid frictionless tail loss plus one percent of the initial option premium.",
            "计算最差十分之一对冲损失的均值。容限为细网格无摩擦尾部损失加上期初权利金的百分之一。"),
           (Signature(("execution_slippage", "Costly coarse rebalancing", "低频调仓执行成本高"), ("route_liquid_rebalances", "Use the liquid fine-grid venue", "在流动性充足的市场细粒度调仓"),
                      ("audit_execution", "Reconcile fills and spread costs", "核对成交与价差成本"), lambda d: d["half_spread"] > .001),
            Signature(("jump_gap", "Discontinuous price gap", "价格不连续跳跃"), ("buy_jump_protection", "Span the gap with a protective put", "使用保护性看跌期权覆盖跳跃"),
                      ("stress_jump", "Replay the close-to-open gap", "回放收盘至开盘跳跃"), lambda d: d["overnight_log_gap"] > .03)),
           ("rate_shock", "Funding rate shock", "融资利率冲击"), lambda d: d["tail_loss"] > 5., _hedge),
    Family("ece_control_to_sensor_drift", "ece_eng", "feedback_control",
           ("Closed-loop recovery after saturation", "饱和后的闭环恢复"),
           ("The integrator tracks achievable commands and feedback has negligible bias.", "积分器跟踪可执行指令，反馈偏差可忽略。"),
           r"u=K_pe+K_i\int e\,dt+K_d\dot e,\quad \dot x=u_{\rm applied}-x",
           ("Recovery overshoot plus terminal offset", "恢复超调与终点偏差之和", "% of setpoint"),
           ("Measure true plant output after a setpoint release. Overshoot is measured after a settling allowance; terminal offset uses the last twenty samples.",
            "释放设定值后测量真实输出。在允许的调节时间后计算超调，并用最后二十次采样估计终点偏差。"),
           (Signature(("integral_windup", "Integrator winds up in saturation", "饱和时积分累积"), ("back_calculate", "Back-calculate from applied output", "由实际执行量反算积分"),
                      ("trace_integrator", "Trace integrator recovery", "追踪积分器恢复"), lambda d: d["uncompensated_saturation"] > .05),
            Signature(("sensor_drift", "Drifting sensor bias", "传感器偏差漂移"), ("calibrate_sensor", "Subtract reference-sensor drift", "扣除参考传感器测得的漂移"),
                      ("compare_sensor_reference", "Compare independent sensor reference", "比较独立传感器参考值"), lambda d: d["sensor_drift"] > .01)),
           ("sample_delay", "One-cycle feedback delay", "反馈延迟一个周期"), lambda d: d["integral_peak"] > 1.6, _control),
    Family("bio_rct_to_observational_confounding", "bio_health", "clinical_risk_difference",
           ("Treatment effects with incomplete follow-up", "随访不完整时的干预效应"),
           ("Treatment groups are exchangeable within severity strata and outcomes are ascertained.", "各严重度分层内处理组可交换，且结局随访完整。"),
           r"RD_{MH}=\frac{\sum_h w_h(p_{1h}-p_{0h})}{\sum_h w_h},\quad w_h=n_{1h}n_{0h}/n_h",
           ("Treatment risk difference", "干预风险差", "risk difference"),
           ("The generating risk difference is constant across strata. Compare the crude estimate with the Mantel–Haenszel risk difference and inspect differential follow-up.",
            "生成模型在各层具有相同风险差。比较粗风险差与曼特尔–亨泽尔分层风险差，并检查差异性失访。"),
           (Signature(("severity_confounding", "Baseline severity confounding", "基线严重度混杂"), ("mh_stratify", "Estimate the stratified risk difference", "估计分层风险差"),
                      ("compare_strata", "Compare crude and stratified effects", "比较粗效应与分层效应"), lambda d: d["adjustment_gap"] > .02),
            Signature(("informative_dropout", "Outcome-dependent differential dropout", "结局相关的差异性失访"), ("recover_followup", "Ascertain missing outcomes by follow-up", "补充随访以查明缺失结局"),
                      ("audit_followup", "Audit follow-up by treatment and stratum", "分组分层核查随访"), lambda d: d["max_dropout"] > .02)),
           ("treatment_crossover", "Participants switch treatments", "受试对象交叉换组"), lambda d: abs(d["severity_imbalance"]) > .15, _cohort),
)

_CATALOG = {f.id: f for f in _FAMILIES}
_NO_CHANGE = (KEEP, "Keep the current procedure", "保留现行流程")


def _family(family_id):
    if not isinstance(family_id, str) or family_id not in _CATALOG:
        raise ValueError(f"Unknown scenario family {family_id!r}")
    return _CATALOG[family_id]


def _options(items):
    return [dict(id=key, label_en=en, label_zh=zh) for key, en, zh in sorted(items)]


def get_scenario(family_id: str) -> dict:
    f = _family(family_id)
    return dict(family_id=f.id, discipline=f.discipline, canonical_concept=f.concept,
                title_en=f.title[0], title_zh=f.title[1], textbook_formula_latex=f.formula,
                available_violations=_options([f.distractor, *(sig.violation for sig in f.signatures)]),
                available_interventions=_options([_NO_CHANGE, *(sig.intervention for sig in f.signatures)]),
                verification_metrics=_options(sig.check for sig in f.signatures),
                severity_label_en="Mutation intensity", severity_label_zh="假设变化强度", default_severity=1.)


def list_scenarios(discipline: str | None = None) -> list[dict]:
    return [get_scenario(f.id) for f in _FAMILIES if discipline is None or f.discipline == discipline]


def _validate(level, severity, seed):
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}")
    if isinstance(severity, bool) or not isinstance(severity, Real) or not .25 <= severity <= 2.:
        raise ValueError("severity must be a finite number from 0.25 to 2.0")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")


def _replay(family, level, severity, seed, actions=()):
    return family.run(np.random.default_rng(seed), level, severity, frozenset(actions))


def simulate_scenario(family_id: str, level: str = "L1", *, severity: float = 1.0,
                      seed: int = 42, ui_language: str = "en-US") -> dict:
    f = _family(family_id)
    _validate(level, severity, seed)
    run = _replay(f, level, float(severity), int(seed))
    active = f.signatures[:{"L0": 0, "L1": 1, "L2": 2, "L3": 0}[level]]
    checks = active or f.signatures
    signals = {key: float(value) for key, value in run.signals.items()}
    truth = dict(metric_name_en=f.metric[0], metric_name_zh=f.metric[1], metric_unit=f.metric[2],
                 textbook_naive_estimate=float(run.estimate), production_ground_truth=float(run.target),
                 failure_delta=run.error, failure_severity_band={"L1": "moderate", "L2": "severe"}.get(level, "nominal"),
                 active_violations=[sig.violation[0] for sig in active],
                 expected_action="intervene" if active else "apply_baseline",
                 recommended_interventions=[sig.intervention[0] for sig in active] or [KEEP],
                 recommended_verifications=[sig.check[0] for sig in checks], diagnostic_signals=signals)
    lang = int(ui_language.lower().startswith("zh"))
    catalog = get_scenario(f.id)
    return dict(provenance=PROVENANCE, family_id=f.id, discipline=f.discipline, level=level,
                level_label=LEVEL_METADATA[level]["label_zh" if lang else "label_en"],
                severity=float(severity), seed=int(seed), title=f.title[lang],
                prompt_en=f"{f.title[0]}. Inspect the measurements, choose an action, and specify how to verify it.",
                prompt_zh=f"{f.title[1]}。检查测量值，选择行动并说明验证方法。",
                textbook_assumption_en=f.assumption[0], textbook_assumption_zh=f.assumption[1],
                textbook_formula_latex=f.formula, ground_truth=truth,
                candidate_violations=catalog["available_violations"],
                candidate_interventions=catalog["available_interventions"],
                candidate_verifications=catalog["verification_metrics"],
                explanation_en=f"{f.description[0]} {f.metric[0]} is {run.estimate:.5g} against a reference of {run.target:.5g}.",
                explanation_zh=f"{f.description[1]}{f.metric[1]}为 {run.estimate:.5g}，基准为 {run.target:.5g}。")


def _f1(actual, expected):
    return 2*len(actual & expected)/(len(actual)+len(expected)) if actual or expected else 1.


def _ids(values):
    if not isinstance(values, (list, tuple)) or not all(isinstance(x, str) for x in values):
        raise ValueError("Response choices must be lists of string IDs")
    return set(values)


def evaluate_counterfactual_response(family_id: str, level: str, *, detected_violations: list[str],
                                     proposed_interventions: list[str], verification_checks: list[str],
                                     action_decision: str = "auto", concept_identified: str | None = None,
                                     severity: float = 1.0, seed: int = 42, ui_language: str = "en-US",
                                     include_reference: bool = False) -> dict:
    """Replay the selected actions; an explicit baseline decision executes no mutation."""
    task = simulate_scenario(family_id, level, severity=severity, seed=seed, ui_language=ui_language)
    f = _family(family_id)
    truth = task["ground_truth"]
    found, proposed, checks = map(_ids, (detected_violations, proposed_interventions, verification_checks))
    if action_decision not in ("auto", "intervene", "apply_baseline"):
        raise ValueError("Unknown action decision")
    mutations = proposed - {KEEP}
    execute = mutations if action_decision != "apply_baseline" else set()
    decision = ("intervene" if mutations else "apply_baseline") if action_decision == "auto" else action_decision
    violations = set(truth["active_violations"])
    recommended = set(truth["recommended_interventions"])
    expected_checks = set(truth["recommended_verifications"])
    before = truth["failure_delta"]
    counterfactual = _replay(f, level, float(severity), int(seed), execute)
    after = counterfactual.error
    false_alarm = not violations and bool(found or mutations or decision == "intervene")
    if violations:
        ratio = float(np.clip((before-after)/max(before, 1e-9), 0., 1.))
    else:
        ratio = float(not (mutations or decision == "intervene"))
    choices = proposed or ({KEEP} if decision == "apply_baseline" else set())
    precision = len(choices & recommended)/max(1, len(choices))
    rewards = dict(concept_selection=float(concept_identified in (None, f.id, f.concept)),
                   assumption_abduction=_f1(found, violations), intervention_repair=ratio*precision,
                   executable_verification=_f1(checks, expected_checks))
    total = (.15*rewards["concept_selection"] + .30*rewards["assumption_abduction"]
             + .35*rewards["intervention_repair"] + .20*rewards["executable_verification"])
    missing = [sig.intervention for sig in f.signatures if sig.intervention[0] in recommended - execute]
    advice_en = "Replay " + ", ".join(item[1] for item in missing) + "." if missing else "Verify the operating measurements."
    advice_zh = "请回放：" + "、".join(item[2] for item in missing) + "。" if missing else "请核查运行测量值。"
    if false_alarm:
        advice_en, advice_zh = "Recheck the control evidence before changing the procedure.", "更改流程前请先复核对照证据。"
    reference = {}
    if include_reference:
        reference = {key: truth[key] for key in ("active_violations", "expected_action",
                                                 "recommended_interventions", "recommended_verifications")}
        reference.update(explanation_en=task["explanation_en"], explanation_zh=task["explanation_zh"])
    return dict(**reference, provenance=PROVENANCE, family_id=f.id, discipline=f.discipline, level=level,
                severity=float(severity), seed=int(seed), action_decision=decision,
                detected_violations=sorted(found), proposed_interventions=sorted(proposed),
                executed_interventions=sorted(execute), verification_checks=sorted(checks),
                diagnostic_signals_after={key: float(value) for key, value in counterfactual.signals.items()},
                error_before=before, error_after=after, repair_ratio=ratio, process_rewards=rewards,
                total_process_reward=total, false_alarm=false_alarm, abduction_exact_match=found == violations,
                intervention_repaired=ratio >= .65 if violations else not false_alarm,
                feedback_en=f"Absolute error changed from {before:.5g} to {after:.5g}. {advice_en}",
                feedback_zh=f"绝对误差由 {before:.5g} 变为 {after:.5g}。{advice_zh}")


_POLICIES = ("textbook_baseline", "over_cautious_heuristic", "surface_cue_heuristic", "delta_transfer_neurosymbolic")


def _policy(policy, f, telemetry):
    """Decide blind to level, expected IDs, comparator and intervention outcomes."""
    if policy == "delta_transfer_neurosymbolic":
        selected = [sig for sig in f.signatures if sig.detect(telemetry)]
    elif policy == "over_cautious_heuristic" or (policy == "surface_cue_heuristic" and f.surface(telemetry)):
        selected = f.signatures[:1]
    else:
        selected = ()
    return dict(detected_violations=[sig.violation[0] for sig in selected],
                proposed_interventions=[sig.intervention[0] for sig in selected] or [KEEP],
                verification_checks=[sig.check[0] for sig in (selected or f.signatures)])


def _aggregate(rows, seed):
    by_level = {level: [r for r in rows if r["level"] == level] for level in LEVELS}
    scores = {level+"_score": float(np.mean([r["total_process_reward"] for r in by_level[level]]))
              for level in LEVELS[:3]}
    changed = by_level["L1"] + by_level["L2"]
    paired = {}
    for row in rows:
        paired.setdefault(row["family_id"], {})[row["level"]] = row["total_process_reward"]
    baseline = np.array([v["L0"] for v in paired.values()])
    mutated = np.array([.5*(v["L1"]+v["L2"]) for v in paired.values()])
    battery = np.column_stack((baseline, mutated, baseline-mutated))
    # Resample whole pathways, keeping levels and agents paired. These intervals
    # describe between-family variation on the observed synthetic battery.
    draws = np.random.default_rng(seed).integers(len(paired), size=(1024, len(paired)))
    intervals = np.quantile(battery[draws].mean(axis=1), [.025, .975], axis=0).T
    return dict(provenance=PROVENANCE, **scores,
                L3_specificity=float(np.mean([not r["false_alarm"] for r in by_level["L3"]])),
                mean_mutated_score=float(mutated.mean()), delta_cf=float((baseline-mutated).mean()),
                pathway_bootstrap_ci95=dict(zip(("L0_score", "mean_mutated_score", "delta_cf"), intervals.tolist())),
                abduction_f1=float(np.mean([r["process_rewards"]["assumption_abduction"] for r in rows])),
                intervention_repair_rate=float(np.mean([r["intervention_repaired"] for r in changed])),
                mean_process_reward=float(np.mean([r["total_process_reward"] for r in rows])))


def benchmark_reference_agents(*, severity: float = 1.0, seed: int = 42) -> dict:
    """Equal family weights. Specificity uses controls; repair rate uses mutated tasks."""
    raw = []
    agents = {}
    disciplines = dict.fromkeys(f.discipline for f in _FAMILIES)
    by_discipline = {key: {} for key in disciplines}
    for f in _FAMILIES:
        # Expose applied cases before the textbook case, with stateless policies.
        for level in ("L1", "L2", "L3", "L0"):
            task = simulate_scenario(f.id, level, severity=severity, seed=seed)
            for policy in _POLICIES:
                response = _policy(policy, f, task["ground_truth"]["diagnostic_signals"])
                result = evaluate_counterfactual_response(f.id, level, severity=severity, seed=seed, **response)
                raw.append(dict(agent=policy, **result))
    for policy in _POLICIES:
        rows = [r for r in raw if r["agent"] == policy]
        agents[policy] = _aggregate(rows, seed)
        for discipline in disciplines:
            by_discipline[discipline][policy] = _aggregate([r for r in rows if r["discipline"] == discipline], seed)
    return dict(provenance=PROVENANCE, seed=int(seed), severity=float(severity), task_count=len(_FAMILIES)*len(LEVELS),
                gap_description="Observed battery gap in process reward, L0 minus mean L1/L2. "
                                "Percentile intervals resample pathways and collapse for a single pathway.",
                agents=agents, per_discipline=by_discipline, per_task=raw)

