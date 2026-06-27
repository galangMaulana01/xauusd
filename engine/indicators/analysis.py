"""Advanced analysis indicators.
Ported from: src/indicators/analysis.rs
"""
import math
from typing import List, Optional

from engine.candle import Candle, FourierResult, LyapunovResult, PathSignatureResult, PermEntropyResult, DfaResult, RenyiEntropyResult, MutualInfoResult
from engine.math_utils import closes, mean


def compute_fourier(candles: List[Candle]) -> Optional[FourierResult]:
    """DFT-based dominant cycle detection."""
    prices = closes(candles)
    n = len(prices)
    if n < 10:
        return None
    max_k = min(n // 2, 30)
    pk = []
    for k in range(1, max_k + 1):
        re = 0.0
        im = 0.0
        for i, p in enumerate(prices):
            a = 2.0 * math.pi * k * i / n
            re += p * math.cos(a)
            im += p * math.sin(a)
        pk.append((k, math.sqrt(re * re + im * im) / n))
    pk.sort(key=lambda x: -x[1])
    top = pk[:3]
    last_price = prices[-1] if prices else 0.0
    direction = "upward" if last_price > mean(prices) else "downward"
    return FourierResult(
        dominant_periods=[round(n / k) for k, _ in top],
        dominant_magnitudes=[m for _, m in top],
        cycle_direction=direction,
    )


def compute_lyapunov(candles: List[Candle]) -> Optional[LyapunovResult]:
    """Estimate largest Lyapunov exponent from price series."""
    p = closes(candles)
    n = len(p)
    if n < 20:
        return None
    embed = 3
    n_pts = n - embed + 1
    sum_lyap = 0.0
    count = 0
    min_dist = 1e-10
    for i in range(min(n_pts, 50)):
        best_dist = float("inf")
        best_j = 0
        for j in range(n_pts):
            if abs(i - j) < 10:
                continue
            d = 0.0
            for k in range(embed):
                diff = p[i + k] - p[j + k]
                d += diff * diff
            if d < best_dist and d > min_dist:
                best_dist = d
                best_j = j
        if best_dist >= float("inf") or best_dist <= min_dist:
            continue
        log_div = 0.0
        steps = 0
        best_dist_init = best_dist
        max_t = min(5, n - i - embed, n - best_j - embed)
        for t in range(1, max_t + 1):
            d = 0.0
            for k in range(embed):
                diff = p[i + t + k] - p[best_j + t + k]
                d += diff * diff
            if d > min_dist:
                log_div += math.log(math.sqrt(d)) - math.log(math.sqrt(best_dist_init))
                steps += 1
        if steps > 0:
            sum_lyap += log_div / steps
            count += 1
    exponent = sum_lyap / count if count > 0 else 0.0
    if exponent > 0.01:
        signal = "chaotic"
    elif exponent < -0.01:
        signal = "stable"
    else:
        signal = "neutral"
    return LyapunovResult(exponent=exponent, signal=signal)


def compute_path_signature(candles: List[Candle]) -> Optional[PathSignatureResult]:
    """Compute path signature (first few levels) of the price path."""
    if len(candles) < 3:
        return None
    p = closes(candles)
    n = len(p)
    sig0 = 0.0
    sig1 = 0.0
    sig2 = 0.0
    for i in range(1, n):
        dx = p[i] - p[i - 1]
        sig1 += dx
        sig2 += dx * (p[i - 1] - p[0])
        sig0 += dx * dx
    if sig1 > 0.0:
        signal = "bullish"
    elif sig1 < 0.0:
        signal = "bearish"
    else:
        signal = "neutral"
    return PathSignatureResult(sig0=sig0, sig1=sig1, sig2=sig2, signal=signal)


def compute_perm_entropy(candles: List[Candle]) -> Optional[PermEntropyResult]:
    """Compute permutation entropy of the price series."""
    p = closes(candles)
    dim = 4
    n_patterns = 24  # dim!
    if len(p) < dim * 10:
        return None
    counts = [0] * n_patterns
    n_windows = len(p) - dim + 1
    for i in range(n_windows):
        ord_indices = list(range(dim))
        # Sort by value, using stable sort for ties (NaN-safe: treat NaN as equal)
        ord_indices.sort(key=lambda a: p[i + a] if not math.isnan(p[i + a]) else float("-inf"))
        code = 0
        for j in range(dim):
            smaller = 0
            for k in range(j + 1, dim):
                if ord_indices[k] < ord_indices[j]:
                    smaller += 1
            code = code * (dim - j) + smaller
        counts[code] += 1
    total = float(n_windows)
    pe = 0.0
    for c in counts:
        if c > 0:
            prob = c / total
            pe -= prob * math.log(prob)
    max_pe = math.log(n_patterns)
    normalized = pe / max_pe if max_pe > 0.0 else 0.0
    if normalized < 0.4:
        signal = "structured"
    elif normalized > 0.75:
        signal = "chaotic"
    else:
        signal = "neutral"
    return PermEntropyResult(perm_entropy=pe, normalized=normalized, signal=signal)


def compute_dfa(candles: List[Candle]) -> Optional[DfaResult]:
    """Detrended Fluctuation Analysis."""
    p = closes(candles)
    if len(p) < 20:
        return None
    mean_p = mean(p)
    # Cumulative sum of deviations
    y = []
    acc = 0.0
    for x in p:
        acc += x - mean_p
        y.append(acc)
    n = len(y)
    min_win = 4
    max_win = n // 4
    pairs = []
    win = min_win
    while win <= max_win:
        num_windows = n // win
        if num_windows < 2:
            win += 1
            continue
        f2_sum = 0.0
        for w in range(num_windows):
            start = w * win
            end = min((w + 1) * win, n)
            seg = y[start:end]
            seg_len = float(len(seg))
            xm = (seg_len - 1.0) / 2.0
            ym = mean(seg)
            num = 0.0
            den = 0.0
            for i, v in enumerate(seg):
                xi = float(i)
                num += (xi - xm) * (v - ym)
                den += (xi - xm) ** 2
            slope = num / den if den != 0.0 else 0.0
            intercept = ym - slope * xm
            var = 0.0
            for i, v in enumerate(seg):
                trend = slope * i + intercept
                var += (v - trend) ** 2
            f2_sum += var / seg_len
        f = math.sqrt(f2_sum / num_windows)
        if f > 0.0:
            pairs.append((math.log(float(win)), math.log(f)))
        win *= 2
    if len(pairs) < 3:
        return None
    nx = float(len(pairs))
    xm = sum(x for x, _ in pairs) / nx
    ym = sum(y for _, y in pairs) / nx
    num = 0.0
    den = 0.0
    for x, y_val in pairs:
        num += (x - xm) * (y_val - ym)
        den += (x - xm) ** 2
    alpha = num / den if den != 0.0 else 0.5
    if alpha > 0.9:
        interpretation = "persistent"
    elif alpha > 0.5:
        interpretation = "trending"
    elif alpha > 0.3:
        interpretation = "random_walk"
    else:
        interpretation = "mean_reverting"
    return DfaResult(alpha=alpha, interpretation=interpretation)


def compute_renyi_entropy(candles: List[Candle]) -> Optional[RenyiEntropyResult]:
    """Compute Rényi entropy (q=2) of return distribution."""
    p = closes(candles)
    returns = []
    for i in range(len(p) - 1):
        if abs(p[i]) < 1e-15:
            returns.append(0.0)
        else:
            returns.append((p[i + 1] - p[i]) / p[i])
    if len(returns) < 20:
        return None
    q = 2.0
    nbins = 10
    min_r = min(returns)
    max_r = max(returns)
    rng = max_r - min_r
    if rng <= 0.0:
        return None
    bin_size = rng / nbins
    bins = [0] * nbins
    for r in returns:
        idx = int((r - min_r) / bin_size)
        idx = min(idx, nbins - 1)
        bins[idx] += 1
    total = float(len(returns))
    sum_pq = 0.0
    for c in bins:
        if c > 0:
            pr = c / total
            sum_pq += pr ** q
    entropy = (1.0 / (1.0 - q)) * math.log(sum_pq) if sum_pq > 0.0 else 0.0
    max_entropy = math.log(nbins)
    normalized = entropy / max_entropy if max_entropy > 0.0 else 0.0
    if normalized > 0.8:
        signal = "high_uncertainty"
    elif normalized < 0.3:
        signal = "low_uncertainty"
    else:
        signal = "moderate"
    return RenyiEntropyResult(renyi_entropy=entropy, q=q, signal=signal)


def compute_mutual_info(candles: List[Candle]) -> Optional[MutualInfoResult]:
    """Compute mutual information between returns at lag 1."""
    p = closes(candles)
    if len(p) < 20:
        return None
    returns = []
    for i in range(len(p) - 1):
        if abs(p[i]) < 1e-15:
            returns.append(0.0)
        else:
            returns.append((p[i + 1] - p[i]) / p[i])
    if len(returns) < 10:
        return None
    lag = 1
    n = len(returns) - lag
    min_r = min(returns)
    max_r = max(returns)
    rng = max_r - min_r
    if rng <= 0.0:
        return None
    nbins = 8
    bin_size = rng / nbins

    def to_bin(v: float) -> int:
        return int((v - min_r) / bin_size) % nbins

    joint = [[0] * nbins for _ in range(nbins)]
    marg_x = [0] * nbins
    marg_y = [0] * nbins
    for i in range(n):
        bx = to_bin(returns[i])
        by = to_bin(returns[i + lag])
        joint[bx][by] += 1
        marg_x[bx] += 1
        marg_y[by] += 1
    total = float(n)
    mi = 0.0
    for i in range(nbins):
        for j in range(nbins):
            pxy = joint[i][j] / total
            px = marg_x[i] / total
            py = marg_y[j] / total
            if pxy > 0.0 and px > 0.0 and py > 0.0:
                mi += pxy * math.log(pxy / (px * py))
    if mi > 0.1:
        signal = "dependent"
    elif mi > 0.02:
        signal = "weak"
    else:
        signal = "independent"
    return MutualInfoResult(mutual_info=mi, lag=lag, signal=signal)
