"""Statistical indicator functions.
Port of: src/indicators/statistical.rs
"""
import math
from typing import List, Optional

from engine.candle import (
    Candle,
    CorrelationResult,
    EntropyResult,
    ZScoreResult,
    KalmanResult,
    MarkovResult,
    OUProcessResult,
    FractalDimResult,
    SkewnessResult,
    KurtosisResult,
    HillTailResult,
    VarianceRatioResult,
)
from engine.math_utils import closes, mean, std_dev, variance


def compute_correlation_result(candles: List[Candle]) -> Optional[CorrelationResult]:
    p = closes(candles)
    if len(p) < 10:
        return None
    ret = [(p[i + 1] - p[i]) / p[i] for i in range(len(p) - 1)]
    if len(ret) < 3:
        return None
    n = len(ret) - 1
    r0 = ret[:n]
    r1 = ret[1:]
    m0 = mean(r0)
    m1 = mean(r1)
    num = 0.0
    d0 = 0.0
    d1 = 0.0
    for i in range(n):
        num += (r0[i] - m0) * (r1[i] - m1)
        d0 += (r0[i] - m0) ** 2
        d1 += (r1[i] - m1) ** 2
    c = 0.0 if (d0 * d1) ** 0.5 == 0.0 else num / (d0 * d1) ** 0.5
    if c > 0.3:
        interp = "trending"
    elif c < -0.3:
        interp = "mean_reverting"
    else:
        interp = "random"
    return CorrelationResult(auto_corr_lag1=c, interpretation=interp)


def _count_matches(data: List[float], m: int, r: float) -> int:
    """Count similar template matches (SampEn helper)."""
    n = len(data)
    cnt = 0
    for i in range(n - m):
        for j in range(i + 1, n - m + 1):
            if all(abs(data[i + k] - data[j + k]) < r for k in range(m)):
                cnt += 1
    return cnt


def compute_entropy_result(candles: List[Candle]) -> Optional[EntropyResult]:
    p = closes(candles)
    if len(p) < 30:
        return None
    sd = std_dev(p)
    r = 0.2 * sd
    b = _count_matches(p, 2, r)
    a = _count_matches(p, 3, r)
    if b > 0 and a > 0:
        se = -math.log(a / b)
    else:
        se = None

    # Hurst exponent via R/S analysis
    log_ret = [math.log(p[i + 1] / p[i]) for i in range(len(p) - 1)]
    total = len(log_ret)
    hurst = None
    if total >= 20:
        max_n = max(total // 4, 5)
        rs_pairs: list = []
        bs = 5
        while bs <= max_n:
            num_sub = total // bs
            if num_sub >= 2:
                rs_sum = 0.0
                cnt = 0
                for bi in range(num_sub):
                    sub = log_ret[bi * bs : min((bi + 1) * bs, total)]
                    if len(sub) < 2:
                        continue
                    m = mean(sub)
                    dev = [x - m for x in sub]
                    cum: list = []
                    acc = 0.0
                    for d in dev:
                        acc += d
                        cum.append(acc)
                    r_val = max(cum) - min(cum)
                    s = std_dev(sub)
                    if s > 0.0:
                        rs_sum += r_val / s
                        cnt += 1
                if cnt > 0:
                    mrs = rs_sum / cnt
                    if mrs > 0.0:
                        rs_pairs.append((math.log(bs), math.log(mrs)))
            bs *= 2
        if len(rs_pairs) >= 3:
            nx = float(len(rs_pairs))
            xm = sum(x for x, _ in rs_pairs) / nx
            ym = sum(y for _, y in rs_pairs) / nx
            num = 0.0
            den = 0.0
            for x, y in rs_pairs:
                num += (x - xm) * (y - ym)
                den += (x - xm) ** 2
            h = max(0.0, min(1.0, 0.5 if den == 0.0 else num / den))
            hurst = h

    if hurst is not None and hurst > 0.55:
        mt = "trending"
    elif hurst is not None and hurst < 0.45:
        mt = "mean_reverting"
    else:
        mt = "random_walk"

    return EntropyResult(sample_entropy=se, hurst_exponent=hurst, market_type=mt)


def compute_zscore_result(candles: List[Candle]) -> Optional[ZScoreResult]:
    p = closes(candles)
    if len(p) < 10:
        return None
    last = p[-1] if p else 0.0
    m = mean(p)
    sd = std_dev(p)
    z = 0.0 if sd == 0.0 else (last - m) / sd
    return ZScoreResult(z_score=z, outlier=abs(z) > 3.0)


def compute_kalman(candles: List[Candle]) -> Optional[KalmanResult]:
    if len(candles) < 3:
        return None
    p = closes(candles)
    x = p[0]
    vel = 0.0
    p_est = 1.0
    q = 0.01
    r = 1.0
    for i in range(1, len(p)):
        x = x + vel
        p_est = p_est + q
        k = p_est / (p_est + r)
        residual = p[i] - x
        x = x + k * residual
        vel = vel + k * residual * 0.1
        p_est = (1.0 - k) * p_est
    residual = p[-1] - x
    return KalmanResult(estimated=x, velocity=vel, residual=residual)


def compute_markov(candles: List[Candle]) -> Optional[MarkovResult]:
    if len(candles) < 10:
        return None
    p = closes(candles)
    up_up = 0
    up_down = 0
    down_up = 0
    down_down = 0
    for i in range(2, len(p)):
        prev_up = p[i - 1] > p[i - 2]
        curr_up = p[i] > p[i - 1]
        if prev_up and curr_up:
            up_up += 1
        elif prev_up and not curr_up:
            up_down += 1
        elif not prev_up and curr_up:
            down_up += 1
        else:
            down_down += 1
    total_up = up_up + up_down
    total_down = down_up + down_down
    p_ug_up = 0.5 if total_up == 0 else up_up / total_up
    p_dg_down = 0.5 if total_down == 0 else down_down / total_down
    denom = 2.0 - p_ug_up - p_dg_down
    steady_up = 0.5 if denom == 0.0 else (1.0 - p_dg_down) / denom
    if steady_up > 0.6:
        regime = "bullish_biased"
    elif steady_up < 0.4:
        regime = "bearish_biased"
    else:
        regime = "neutral"
    return MarkovResult(
        p_up_given_up=p_ug_up,
        p_down_given_down=p_dg_down,
        steady_state_up=steady_up,
        regime=regime,
    )


def compute_ou_process(candles: List[Candle]) -> Optional[OUProcessResult]:
    p = closes(candles)
    if len(p) < 10:
        return None
    dt = 1.0
    sum_x = 0.0
    sum_y = 0.0
    sum_xy = 0.0
    sum_x2 = 0.0
    n = len(p) - 1
    for i in range(1, len(p)):
        x = p[i - 1]
        y = p[i] - p[i - 1]
        sum_x += x
        sum_y += y
        sum_xy += x * y
        sum_x2 += x * x
    denom_b = float(n) * sum_x2 - sum_x * sum_x
    b = 0.0 if denom_b == 0.0 else (float(n) * sum_xy - sum_x * sum_y) / denom_b
    theta = -b
    if theta == 0.0:
        mu = sum(p) / len(p)
    else:
        mu = (b * sum_x - sum_y) / (float(n) * b)
    resid2 = 0.0
    for i in range(1, len(p)):
        expected = p[i - 1] + theta * (mu - p[i - 1]) * dt
        res = p[i] - expected
        resid2 += res * res
    sigma = (resid2 / float(n)) ** 0.5
    half_life = math.log(2.0) / theta if theta > 0.0 else 0.0
    return OUProcessResult(theta=theta, mu=mu, sigma=sigma, half_life=half_life)


def compute_fractal_dim(candles: List[Candle]) -> Optional[FractalDimResult]:
    p = closes(candles)
    if len(p) < 10:
        return None
    n = len(p) - 1
    path_len = sum(abs(p[i + 1] - p[i]) for i in range(len(p) - 1))
    first = p[0]
    last = p[-1]
    d = max(max(abs(p[i] - first) for i in range(len(p))), abs(last - first))
    if d <= 0.0 or path_len <= 0.0 or n == 0:
        fractal_dim = 1.0
    else:
        fractal_dim = 1.0 + math.log(path_len / d) / math.log(n)
    hurst_from_fd = max(0.0, min(1.0, 2.0 - fractal_dim))
    if hurst_from_fd > 0.55:
        market_type = "trending"
    elif hurst_from_fd < 0.45:
        market_type = "mean_reverting"
    else:
        market_type = "random"
    return FractalDimResult(
        fractal_dim=fractal_dim,
        hurst_from_fd=hurst_from_fd,
        market_type=market_type,
    )


def compute_skewness(candles: List[Candle]) -> Optional[SkewnessResult]:
    p = closes(candles)
    if len(p) < 5:
        return None
    m = mean(p)
    sd = std_dev(p)
    if sd == 0.0:
        return None
    n = float(len(p))
    # Sample skewness with correction: n/((n-1)*(n-2)) * sum((xi-mean)/s)^3
    correction = n / ((n - 1.0) * (n - 2.0))
    skew = correction * sum(((v - m) / sd) ** 3 for v in p)
    if skew > 0.5:
        signal = "right_skewed"
    elif skew < -0.5:
        signal = "left_skewed"
    else:
        signal = "symmetric"
    return SkewnessResult(skewness=skew, signal=signal)


def compute_kurtosis(candles: List[Candle]) -> Optional[KurtosisResult]:
    p = closes(candles)
    if len(p) < 5:
        return None
    m = mean(p)
    sd = std_dev(p)
    if sd == 0.0:
        return None
    n = float(len(p))
    # Fisher-Pearson corrected excess kurtosis (unbiased estimator)
    m4 = sum(((v - m) / sd) ** 4 for v in p)
    kurt = (
        (n * (n + 1.0) / ((n - 1.0) * (n - 2.0) * (n - 3.0))) * m4
        - 3.0 * (n - 1.0) ** 2 / ((n - 2.0) * (n - 3.0))
    )
    if kurt > 1.0:
        signal = "leptokurtic"
    elif kurt < -0.5:
        signal = "platykurtic"
    else:
        signal = "mesokurtic"
    return KurtosisResult(kurtosis=kurt, signal=signal)


def compute_hill_tail(candles: List[Candle]) -> Optional[HillTailResult]:
    p = closes(candles)
    if len(p) < 20:
        return None
    returns = [(p[i + 1] - p[i]) / p[i] for i in range(len(p) - 1)]
    abs_ret = sorted([abs(r) for r in returns], reverse=True)
    k = int(len(abs_ret) ** 0.5)
    k = max(5, min(k, len(abs_ret) // 2))
    if k < 2:
        return None
    threshold = abs_ret[k]
    if threshold <= 0.0:
        return None
    sum_ln = sum(math.log(x / threshold) for x in abs_ret[:k])
    tail_index = k / sum_ln if sum_ln > 0.0 else 0.0
    if tail_index < 2.0:
        signal = "fat_tailed"
    elif tail_index < 4.0:
        signal = "moderate"
    else:
        signal = "thin_tailed"
    return HillTailResult(tail_index=tail_index, signal=signal)


def compute_variance_ratio(candles: List[Candle]) -> Optional[VarianceRatioResult]:
    p = closes(candles)
    if len(p) < 30:
        return None
    returns = [(p[i + 1] - p[i]) / p[i] for i in range(len(p) - 1)]
    n = len(returns)
    if n < 10:
        return None
    q = 2
    r1_var = variance(returns)
    rq = [sum(returns[i : i + q]) for i in range(len(returns) - q + 1)]
    rq_var = variance(rq)
    vr = 1.0 if r1_var == 0.0 else rq_var / (q * r1_var)
    theta = 2.0 * (2.0 * q - 1.0) * (q - 1.0) / (3.0 * q)
    if theta <= 0.0:
        z = 0.0
    else:
        z = (vr - 1.0) * n ** 0.5 / theta ** 0.5
    signal = "not_random_walk" if abs(z) > 2.0 else "random_walk"
    return VarianceRatioResult(vr_stat=vr, z_score=z, signal=signal)
