"""Information theory measures for time series analysis.
Replaces: src/indicators/information_theory.py
"""
import math
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple

from engine.candle import Candle
from engine.math_utils import closes, highs, lows, mean, std_dev


# ─── Result Dataclasses ──────────────────────────────────────────────────────


@dataclass
class ApEnResult:
    apen: float = 0.0
    interpretation: str = ""


@dataclass
class TransferEntropyResult:
    te_value: float = 0.0
    direction: str = ""


@dataclass
class MultiscaleEntropyResult:
    scale_entropies: List[float] = field(default_factory=list)
    complexity_index: float = 0.0
    interpretation: str = ""


@dataclass
class ShannonEntropyResult:
    entropy: float = 0.0
    normalized_entropy: float = 0.0
    interpretation: str = ""


@dataclass
class FisherInformationResult:
    fisher_info: float = 0.0
    interpretation: str = ""


@dataclass
class DCCAResult:
    dcca_coefficient: float = 0.0
    interpretation: str = ""


# ─── 1. Approximate Entropy ─────────────────────────────────────────────────


def _phi_func(data: List[float], m: int, r: float) -> float:
    """Phi function for approximate entropy computation."""
    n = len(data)
    count = n - m + 1
    if count == 0:
        return 0.0
    total = 0.0
    for i in range(count):
        matches = 0
        for j in range(count):
            # Chebyshev distance between template vectors
            max_dist = 0.0
            for k in range(m):
                d = abs(data[i + k] - data[j + k])
                if d > max_dist:
                    max_dist = d
            if max_dist < r:
                matches += 1
        cm = matches / count
        if cm > 0.0:
            total += math.log(cm)
    return total / count


def _approximate_entropy_inner(data: List[float], m: int, r: float) -> float:
    """Compute approximate entropy for given m and r."""
    phi_m = _phi_func(data, m, r)
    phi_m1 = _phi_func(data, m + 1, r)
    return phi_m - phi_m1


def compute_approximate_entropy(candles: List[Candle]) -> Optional[ApEnResult]:
    """Compute Approximate Entropy (ApEn) for a time series.

    Standard ApEn uses self-matches (i can match j=i), unlike sample entropy.
    For m=2, r=0.2*stddev(data):
      Cm(i) = (number of j where d(x[i],x[j]) < r) / (N-m+1)
      phi(m) = (1/(N-m+1)) * sum(ln(Cm(i)))
      ApEn = phi(m) - phi(m+1)
    """
    data = closes(candles)
    if len(data) < 20:
        return None
    sd = std_dev(data)
    if sd == 0.0:
        return ApEnResult(apen=0.0, interpretation="constant_series")
    r = 0.2 * sd
    apen = _approximate_entropy_inner(data, 2, r)
    if apen < 0.1:
        interpretation = "very_regular_predictable"
    elif apen < 0.3:
        interpretation = "moderately_regular"
    elif apen < 0.7:
        interpretation = "moderate_complexity"
    else:
        interpretation = "highly_complex_random"
    return ApEnResult(apen=apen, interpretation=interpretation)


# ─── 2. Transfer Entropy ────────────────────────────────────────────────────


def compute_transfer_entropy(candles: List[Candle]) -> Optional[TransferEntropyResult]:
    """Compute Transfer Entropy from X to Y (self-lagged: price to price).

    TE(X->Y) = sum( p(y[t+1], y[t], x[t]) * ln( p(y[t+1]|y[t],x[t]) / p(y[t+1]|y[t]) ) )
    Discretize returns into bins (8 bins).
    Uses lag 1 for both x and y (self-lagged: x = returns, y = returns shifted).
    """
    prices = closes(candles)
    if len(prices) < 30:
        return None
    # Compute returns
    returns = [(prices[i + 1] - prices[i]) / prices[i] for i in range(len(prices) - 1)]
    if len(returns) < 20:
        return None
    n = len(returns)
    # We need: y[t+1], y[t], x[t] for t = 1..n-2
    # y[t+1] = returns[t+1], y[t] = returns[t], x[t] = returns[t-1]
    nbins = 8
    # Collect triplets
    triplets = []
    for t in range(1, n - 1):
        triplets.append((returns[t + 1], returns[t], returns[t - 1]))
    if len(triplets) < 20:
        return None
    # Find min/max for binning
    all_vals = []
    for a, b, c in triplets:
        all_vals.extend([a, b, c])
    min_val = min(all_vals)
    max_val = max(all_vals)
    rng = max_val - min_val
    if rng == 0.0:
        return TransferEntropyResult(te_value=0.0, direction="no_information_flow")
    bin_width = rng / nbins

    def discretize(v: float) -> int:
        idx = int((v - min_val) / bin_width)
        return min(idx, nbins - 1)

    # Build frequency tables
    count_yt1_yt_xt: Dict[Tuple[int, int, int], int] = {}
    count_yt1_yt: Dict[Tuple[int, int], int] = {}
    count_yt: Dict[int, int] = {}

    for yt1, yt, xt in triplets:
        b_yt1 = discretize(yt1)
        b_yt = discretize(yt)
        b_xt = discretize(xt)
        key3 = (b_yt1, b_yt, b_xt)
        key2 = (b_yt1, b_yt)
        count_yt1_yt_xt[key3] = count_yt1_yt_xt.get(key3, 0) + 1
        count_yt1_yt[key2] = count_yt1_yt.get(key2, 0) + 1
        count_yt[b_yt] = count_yt.get(b_yt, 0) + 1

    total = float(len(triplets))

    # TE = sum over (y[t+1], y[t], x[t]) of:
    #   p(y[t+1], y[t], x[t]) * ln( p(y[t+1]|y[t],x[t]) / p(y[t+1]|y[t]) )
    te = 0.0
    for (b_yt1, b_yt, b_xt), cnt_3 in count_yt1_yt_xt.items():
        p_3 = cnt_3 / total
        # p(y[t+1] | y[t], x[t]) = p(y[t+1], y[t], x[t]) / p(y[t], x[t])
        # p(y[t], x[t]) = sum over y[t+1] of p(y[t+1], y[t], x[t])
        cnt_yt_xt = 0
        for (a, b, c), v in count_yt1_yt_xt.items():
            if b == b_yt and c == b_xt:
                cnt_yt_xt += v
        if cnt_yt_xt == 0:
            continue
        p_yt1_given_yt_xt = cnt_3 / cnt_yt_xt
        # p(y[t+1] | y[t])
        cnt_yt1_yt_val = count_yt1_yt.get((b_yt1, b_yt), 0)
        cnt_yt_val = count_yt.get(b_yt, 1)
        p_yt1_given_yt = cnt_yt1_yt_val / cnt_yt_val
        if p_yt1_given_yt > 0.0 and p_yt1_given_yt_xt > 0.0:
            te += p_3 * math.log(p_yt1_given_yt_xt / p_yt1_given_yt)
    direction = "information_flow_present" if te > 0.01 else "no_information_flow"
    return TransferEntropyResult(te_value=te, direction=direction)


# ─── 3. Multiscale Entropy ──────────────────────────────────────────────────


def _coarse_grain(data: List[float], scale: int) -> List[float]:
    """Coarse-grain a time series by averaging over non-overlapping windows."""
    n = len(data) // scale
    result = []
    for j in range(n):
        start = j * scale
        end = start + scale
        result.append(sum(data[start:end]) / scale)
    return result


def _sample_entropy_inner(data: List[float], m: int, r: float) -> float:
    """Sample entropy (used internally for MSE; does NOT use self-matches)."""
    n = len(data)
    if n < m + 2 or r == 0.0:
        return 0.0
    count_m = n - m
    count_m1 = n - m - 1
    if count_m == 0 or count_m1 == 0:
        return 0.0
    a = 0  # matches for m+1
    b = 0  # matches for m
    for i in range(count_m):
        for j in range(i + 1, count_m):
            # Chebyshev distance for m-length template
            max_dist_m = 0.0
            for k in range(m):
                d = abs(data[i + k] - data[j + k])
                if d > max_dist_m:
                    max_dist_m = d
            if max_dist_m < r:
                b += 1
                # Check m+1 length
                if i < count_m1 and j < count_m1:
                    d_ext = abs(data[i + m] - data[j + m])
                    if d_ext < r:
                        a += 1
    if b == 0:
        return 10.0  # Cap: no matches found
    if a == 0:
        return 10.0  # Cap: very regular series
    return -math.log(a / b)


def compute_multiscale_entropy(candles: List[Candle]) -> Optional[MultiscaleEntropyResult]:
    """Compute Multiscale Entropy (MSE).

    For scale factors s = 1, 2, ..., 10:
      Coarse-grain: y_s[j] = (1/s) * sum(x[i], i=(j-1)*s..j*s) (0-indexed)
      Compute Sample Entropy for each coarse-grained series
    Returns entropy values at each scale and complexity index.
    """
    data = closes(candles)
    if len(data) < 30:
        return None
    max_scale = 10
    scale_entropies = []
    for s in range(1, max_scale + 1):
        if len(data) // s < 10:
            break
        # Coarse-grain the series
        cg = _coarse_grain(data, s)
        if len(cg) < 10:
            break
        se = _sample_entropy_inner(cg, 2, 0.2 * std_dev(data))
        scale_entropies.append(se)
    if not scale_entropies:
        return None
    # Complexity index = area under the MSE curve
    complexity_index = sum(scale_entropies)
    if complexity_index < 0.5:
        interpretation = "low_complexity_regime"
    elif complexity_index < 2.0:
        interpretation = "moderate_complexity"
    else:
        interpretation = "high_complexity_regime"
    return MultiscaleEntropyResult(
        scale_entropies=scale_entropies,
        complexity_index=complexity_index,
        interpretation=interpretation,
    )


# ─── 4. Shannon Entropy ─────────────────────────────────────────────────────


def compute_shannon_entropy(candles: List[Candle]) -> Optional[ShannonEntropyResult]:
    """Compute Shannon Entropy of the returns distribution.

    Discretize returns into nbins=20.
    p[i] = count in bin i / total
    H = -sum(p[i] * ln(p[i]))
    Normalized: H / ln(nbins)
    """
    prices = closes(candles)
    if len(prices) < 22:
        return None
    returns = [(prices[i + 1] - prices[i]) / prices[i] for i in range(len(prices) - 1)]
    if len(returns) < 20:
        return None
    nbins = 20
    min_val = min(returns)
    max_val = max(returns)
    rng = max_val - min_val
    if rng == 0.0:
        return ShannonEntropyResult(
            entropy=0.0,
            normalized_entropy=0.0,
            interpretation="deterministic_no_uncertainty",
        )
    bin_width = rng / nbins
    bins = [0] * nbins
    for r in returns:
        idx = int((r - min_val) / bin_width)
        idx = min(idx, nbins - 1)
        bins[idx] += 1
    total = float(len(returns))
    h = 0.0
    for count in bins:
        if count > 0:
            p = count / total
            h -= p * math.log(p)
    max_h = math.log(nbins)
    normalized = h / max_h if max_h > 0.0 else 0.0
    if normalized < 0.6:
        interpretation = "low_entropy_concentrated_distribution"
    elif normalized < 0.85:
        interpretation = "moderate_entropy"
    else:
        interpretation = "high_entropy_nearly_uniform"
    return ShannonEntropyResult(
        entropy=h,
        normalized_entropy=normalized,
        interpretation=interpretation,
    )


# ─── 5. Fisher Information Measure ──────────────────────────────────────────


def compute_fisher_information(candles: List[Candle]) -> Optional[FisherInformationResult]:
    """Compute Fisher Information Measure for discrete distribution.

    FI = sum( (sqrt(p[i]) - sqrt(p[i-1]))^2 ) for i=1..nbins
    where p is the probability distribution discretized into nbins bins.
    """
    prices = closes(candles)
    if len(prices) < 22:
        return None
    returns = [(prices[i + 1] - prices[i]) / prices[i] for i in range(len(prices) - 1)]
    if len(returns) < 20:
        return None
    nbins = 20
    min_val = min(returns)
    max_val = max(returns)
    rng = max_val - min_val
    if rng == 0.0:
        return FisherInformationResult(fisher_info=0.0, interpretation="deterministic_distribution")
    bin_width = rng / nbins
    bins = [0] * nbins
    for r in returns:
        idx = int((r - min_val) / bin_width)
        idx = min(idx, nbins - 1)
        bins[idx] += 1
    total = float(len(returns))
    p = [c / total for c in bins]
    # FI = sum( (sqrt(p[i]) - sqrt(p[i-1]))^2 )
    fi = 0.0
    for i in range(1, len(p)):
        diff = p[i] ** 0.5 - p[i - 1] ** 0.5
        fi += diff * diff
    # Normalize: FI * n / pi
    normalized_fi = fi * nbins / math.pi
    if normalized_fi < 0.1:
        interpretation = "smooth_distribution_low_sensitivity"
    elif normalized_fi < 1.0:
        interpretation = "moderate_sensitivity"
    else:
        interpretation = "high_sensitivity_distribution_shifts"
    return FisherInformationResult(fisher_info=normalized_fi, interpretation=interpretation)


# ─── 6. Detrended Cross-Correlation Analysis (DCCA) ─────────────────────────


def _linear_regression_seq(y: List[float], n: int) -> Tuple[float, float]:
    """Linear regression of y values against indices 0..n. Returns (slope, intercept)."""
    nf = float(n)
    mx = (nf - 1.0) / 2.0
    my = mean(y[:n])
    num = 0.0
    den = 0.0
    for i in range(n):
        xi = float(i)
        num += (xi - mx) * (y[i] - my)
        den += (xi - mx) * (xi - mx)
    slope = 0.0 if den == 0.0 else num / den
    intercept = my - slope * mx
    return slope, intercept


def _linear_regression_pair(x: List[float], y: List[float], n: int) -> Tuple[List[float], List[float]]:
    """Compute linear trend for two series simultaneously, returning trend values."""
    sx, ix = _linear_regression_seq(x, n)
    trend_x = [sx * i + ix for i in range(n)]
    sy, iy = _linear_regression_seq(y, n)
    trend_y = [sy * i + iy for i in range(n)]
    return trend_x, trend_y


def _linear_regression_xy(x: List[float], y: List[float]) -> Tuple[float, float]:
    """Simple linear regression: returns (slope, intercept)."""
    mx = mean(x)
    my = mean(y)
    num = 0.0
    den = 0.0
    for i in range(len(x)):
        num += (x[i] - mx) * (y[i] - my)
        den += (x[i] - mx) * (x[i] - mx)
    slope = 0.0 if den == 0.0 else num / den
    intercept = my - slope * mx
    return slope, intercept


def compute_dcca(candles: List[Candle]) -> Optional[DCCAResult]:
    """Compute DCCA coefficient.

    rho_DCCA = F_DCCA^2(x,y) / (F_DFA(x) * F_DFA(y))
    Uses window sizes from 4 to N/4, log-log regression for scaling exponent.
    Returns the DCCA coefficient as an indicator of cross-correlation strength.
    """
    prices = closes(candles)
    if len(prices) < 40:
        return None
    # Use price returns as x and volume proxy (high-low range) as y
    returns = [(prices[i + 1] - prices[i]) / prices[i] for i in range(len(prices) - 1)]
    hl_range = [candles[i + 1].high - candles[i + 1].low for i in range(len(candles) - 1)]
    n = min(len(returns), len(hl_range))
    if n < 20:
        return None
    x = returns[:n]
    y = hl_range[:n]
    # Cumulative deviation from mean
    mean_x = mean(x)
    mean_y = mean(y)
    cum_x = []
    cum_y = []
    sx = 0.0
    sy = 0.0
    for i in range(n):
        sx += x[i] - mean_x
        sy += y[i] - mean_y
        cum_x.append(sx)
        cum_y.append(sy)
    # Window sizes: 4 to n/4, logarithmically spaced
    max_win = n // 4
    if max_win < 4:
        return None
    windows = []
    w = 4
    while w <= max_win:
        windows.append(w)
        w = int(math.ceil(w * 1.2))
        if w == windows[-1]:
            w += 1
    if len(windows) < 3:
        return None
    # Compute F_DFA(x), F_DFA(y), F_DCCA(x,y) for each window size
    log_ws = []
    log_dfa_x = []
    log_dfa_y = []
    log_dcca = []
    raw_f_dcca = []
    for ws in windows:
        num_segments = n // ws
        if num_segments < 1:
            continue
        f_dfa_x_sum = 0.0
        f_dfa_y_sum = 0.0
        f_dcca_sum = 0.0
        seg_count = 0
        for seg in range(num_segments):
            start = seg * ws
            end = start + ws
            seg_x = cum_x[start:end]
            seg_y = cum_y[start:end]
            # Linear regression (detrending)
            trend_x, trend_y = _linear_regression_pair(seg_x, seg_y, ws)
            # Detrended fluctuation
            dx_sum = 0.0
            dy_sum = 0.0
            dxy_sum = 0.0
            for i in range(ws):
                dx = seg_x[i] - trend_x[i]
                dy = seg_y[i] - trend_y[i]
                dx_sum += dx * dx
                dy_sum += dy * dy
                dxy_sum += dx * dy
            f_dfa_x_sum += dx_sum / ws
            f_dfa_y_sum += dy_sum / ws
            f_dcca_sum += dxy_sum / ws
            seg_count += 1
        if seg_count == 0:
            continue
        f_dfa_x = (f_dfa_x_sum / seg_count) ** 0.5
        f_dfa_y = (f_dfa_y_sum / seg_count) ** 0.5
        f_dcca = f_dcca_sum / seg_count
        if f_dfa_x > 0.0 and f_dfa_y > 0.0:
            log_ws.append(math.log(ws))
            log_dfa_x.append(math.log(f_dfa_x))
            log_dfa_y.append(math.log(f_dfa_y))
            log_dcca.append(math.log(abs(f_dcca)) if f_dcca != 0.0 else float('-inf'))
            raw_f_dcca.append(f_dcca)
    if len(log_ws) < 3:
        return None
    # Compute rho_DCCA at the largest window size
    last_idx = len(log_ws) - 1
    f_dfa_x_last = math.exp(log_dfa_x[last_idx])
    f_dfa_y_last = math.exp(log_dfa_y[last_idx])
    f_dcca_last = raw_f_dcca[last_idx]
    denom = f_dfa_x_last * f_dfa_y_last
    rho = f_dcca_last / denom if denom > 0.0 else 0.0
    # Clamp to [-1, 1]
    rho_clamped = max(-1.0, min(1.0, rho))
    # Scaling exponents via log-log regression (computed but not stored, matching Rust)
    _alpha_x, _ = _linear_regression_xy(log_ws, log_dfa_x)
    _alpha_y, _ = _linear_regression_xy(log_ws, log_dfa_y)
    _alpha_dcca, _ = _linear_regression_xy(log_ws, log_dcca)
    if rho_clamped > 0.7:
        interpretation = "strong_positive_cross_correlation"
    elif rho_clamped > 0.3:
        interpretation = "moderate_positive_cross_correlation"
    elif rho_clamped > -0.3:
        interpretation = "weak_cross_correlation"
    else:
        interpretation = "negative_cross_correlation"
    return DCCAResult(dcca_coefficient=rho_clamped, interpretation=interpretation)
