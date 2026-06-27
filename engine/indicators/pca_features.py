"""PCA feature analysis indicators.
Ported from: src/indicators/pca_features.rs
"""
import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from engine.candle import Candle
from engine.math_utils import (
    closes, highs, lows, mean, std_dev, compute_ema_values, highest, lowest,
)


# ─── Result Structs ──────────────────────────────────────────────────────────

@dataclass
class PcaResult:
    eigenvalues: List[float] = field(default_factory=list)
    explained_variance_ratio: List[float] = field(default_factory=list)
    cumulative_variance: float = 0.0
    loadings: List[List[float]] = field(default_factory=list)


@dataclass
class FeatureRedundancyResult:
    correlation_matrix: List[float] = field(default_factory=list)
    redundant_pairs: List[Tuple[int, int, float]] = field(default_factory=list)
    recommended_subset: List[int] = field(default_factory=list)


@dataclass
class InformationGainResult:
    indicators: List[Tuple[int, float]] = field(default_factory=list)


# ─── Indicator computations ──────────────────────────────────────────────────

INDICATOR_NAMES = [
    "RSI", "MACD_hist", "StochK", "BB_pctB", "CCI", "ROC", "ADX", "ATR_norm",
]


def _compute_rsi(closes_: List[float], period: int) -> List[float]:
    n = len(closes_)
    if n < period + 1:
        return [float('nan')] * n
    rsi = [float('nan')] * n
    gains = 0.0
    losses = 0.0
    for i in range(1, period + 1):
        change = closes_[i] - closes_[i - 1]
        if change >= 0.0:
            gains += change
        else:
            losses -= change
    avg_gain = gains / period
    avg_loss = losses / period
    if avg_loss == 0.0:
        rsi[period] = 100.0
    else:
        rsi[period] = 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    for i in range(period + 1, n):
        change = closes_[i] - closes_[i - 1]
        g = change if change >= 0.0 else 0.0
        l = -change if change < 0.0 else 0.0
        avg_gain = (avg_gain * (period - 1.0) + g) / period
        avg_loss = (avg_loss * (period - 1.0) + l) / period
        if avg_loss == 0.0:
            rsi[i] = 100.0
        else:
            rsi[i] = 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    return rsi


def _compute_macd_histogram(closes_: List[float]) -> List[float]:
    ema12 = compute_ema_values(closes_, 12)
    ema26 = compute_ema_values(closes_, 26)
    n = len(closes_)
    if not ema12 or not ema26:
        return [float('nan')] * n
    offset = n - len(ema12)
    offset26 = n - len(ema26)
    macd_line: List[float] = []
    for i in range(len(ema26)):
        idx12 = i + offset26 - offset
        if idx12 < len(ema12):
            macd_line.append(ema12[idx12] - ema26[i])
        else:
            macd_line.append(0.0)
    if len(macd_line) < 9:
        return [float('nan')] * n
    signal = compute_ema_values(macd_line, 9)
    sig_offset = len(macd_line) - len(signal)
    result = [float('nan')] * n
    start = offset26 + sig_offset
    for i, s in enumerate(signal):
        full_idx = start + i
        macd_idx = sig_offset + i
        if full_idx < n and macd_idx < len(macd_line):
            result[full_idx] = macd_line[macd_idx] - s
    return result


def _compute_stochastic_k(highs_: List[float], lows_: List[float], closes_: List[float], period: int) -> List[float]:
    n = len(closes_)
    k = [float('nan')] * n
    for i in range(period - 1, n):
        h = highest(highs_[i + 1 - period:i + 1])
        l = lowest(lows_[i + 1 - period:i + 1])
        rng = h - l
        if abs(rng) < 1e-12:
            k[i] = 50.0
        else:
            k[i] = (closes_[i] - l) / rng * 100.0
    return k


def _compute_bollinger_pctb(closes_: List[float], period: int) -> List[float]:
    n = len(closes_)
    pctb = [float('nan')] * n
    for i in range(period - 1, n):
        window = closes_[i + 1 - period:i + 1]
        m = mean(window)
        sd = std_dev(window)
        upper = m + 2.0 * sd
        lower = m - 2.0 * sd
        bandwidth = upper - lower
        if abs(bandwidth) < 1e-12:
            pctb[i] = 0.5
        else:
            pctb[i] = (closes_[i] - lower) / bandwidth
    return pctb


def _compute_cci(highs_: List[float], lows_: List[float], closes_: List[float], period: int) -> List[float]:
    n = len(closes_)
    cci = [float('nan')] * n
    tp = [(highs_[i] + lows_[i] + closes_[i]) / 3.0 for i in range(n)]
    for i in range(period - 1, n):
        window = tp[i + 1 - period:i + 1]
        m = mean(window)
        md = sum(abs(v - m) for v in window) / period
        if abs(md) < 1e-12:
            cci[i] = 0.0
        else:
            cci[i] = (tp[i] - m) / (0.015 * md)
    return cci


def _compute_roc(closes_: List[float], period: int) -> List[float]:
    n = len(closes_)
    roc = [float('nan')] * n
    for i in range(period, n):
        if abs(closes_[i - period]) < 1e-12:
            roc[i] = 0.0
        else:
            roc[i] = (closes_[i] - closes_[i - period]) / closes_[i - period] * 100.0
    return roc


def _smooth_wilder(data: List[float], period: int) -> List[float]:
    n = len(data)
    if n < period:
        return [0.0] * n
    result = [0.0] * n
    s = sum(data[:period])
    result[period - 1] = s
    for i in range(period, n):
        result[i] = result[i - 1] - result[i - 1] / period + data[i]
    return result


def _compute_adx(highs_: List[float], lows_: List[float], closes_: List[float], period: int) -> List[float]:
    n = len(closes_)
    if n < period + 1:
        return [float('nan')] * n
    tr = [0.0] * n
    plus_dm = [0.0] * n
    minus_dm = [0.0] * n
    for i in range(1, n):
        hl = highs_[i] - lows_[i]
        hc = abs(highs_[i] - closes_[i - 1])
        lc = abs(lows_[i] - closes_[i - 1])
        tr[i] = max(hl, hc, lc)
        up = highs_[i] - highs_[i - 1]
        down = lows_[i - 1] - lows_[i]
        plus_dm[i] = up if up > down and up > 0.0 else 0.0
        minus_dm[i] = down if down > up and down > 0.0 else 0.0
    atr_smooth = _smooth_wilder(tr, period)
    plus_dm_smooth = _smooth_wilder(plus_dm, period)
    minus_dm_smooth = _smooth_wilder(minus_dm, period)
    dx = [0.0] * n
    for i in range(n):
        sum_dm = plus_dm_smooth[i] + minus_dm_smooth[i]
        if abs(atr_smooth[i]) < 1e-12 or abs(sum_dm) < 1e-12:
            dx[i] = 0.0
        else:
            pdi = plus_dm_smooth[i] / atr_smooth[i] * 100.0
            mdi = minus_dm_smooth[i] / atr_smooth[i] * 100.0
            di_sum = pdi + mdi
            if abs(di_sum) < 1e-12:
                dx[i] = 0.0
            else:
                dx[i] = abs(pdi - mdi) / di_sum * 100.0
    return _smooth_wilder(dx, period)


def _compute_atr_normalized(highs_: List[float], lows_: List[float], closes_: List[float], period: int) -> List[float]:
    n = len(closes_)
    if n < 2:
        return [float('nan')] * n
    tr = [0.0] * n
    tr[0] = highs_[0] - lows_[0]
    for i in range(1, n):
        hl = highs_[i] - lows_[i]
        hc = abs(highs_[i] - closes_[i - 1])
        lc = abs(lows_[i] - closes_[i - 1])
        tr[i] = max(hl, hc, lc)
    atr = _smooth_wilder(tr, period)
    result = [float('nan')] * n
    for i in range(period - 1, n):
        if abs(closes_[i]) < 1e-12:
            result[i] = 0.0
        else:
            result[i] = atr[i] / period / closes_[i] * 100.0
    return result


def _build_indicator_matrix(candles: List[Candle]) -> Optional[List[List[float]]]:
    c = closes(candles)
    h = highs(candles)
    l = lows(candles)
    n = len(c)
    if n < 30:
        return None
    return [
        _compute_rsi(c, 14),
        _compute_macd_histogram(c),
        _compute_stochastic_k(h, l, c, 14),
        _compute_bollinger_pctb(c, 20),
        _compute_cci(h, l, c, 20),
        _compute_roc(c, 10),
        _compute_adx(h, l, c, 14),
        _compute_atr_normalized(h, l, c, 14),
    ]


def _standardize_columns(cols: List[List[float]]) -> Tuple[List[List[float]], List[float], List[float]]:
    n = len(cols[0])
    k = len(cols)
    means = [0.0] * k
    sds = [0.0] * k
    out = [[0.0] * n for _ in range(k)]
    for j in range(k):
        valid = [v for v in cols[j] if not math.isnan(v)]
        if not valid:
            continue
        m = mean(valid)
        sd = std_dev(valid)
        means[j] = m
        sds[j] = 1.0 if abs(sd) < 1e-12 else sd
        for i in range(n):
            if math.isnan(cols[j][i]):
                out[j][i] = 0.0
            else:
                out[j][i] = (cols[j][i] - m) / sds[j]
    return out, means, sds


# ─── Linear algebra helpers ──────────────────────────────────────────────────

def _covariance_matrix(std_cols: List[List[float]]) -> List[List[float]]:
    k = len(std_cols)
    n = float(len(std_cols[0]))
    cov = [[0.0] * k for _ in range(k)]
    for i in range(k):
        for j in range(i, k):
            dot = sum(a * b for a, b in zip(std_cols[i], std_cols[j]))
            cov[i][j] = dot / n
            cov[j][i] = cov[i][j]
    return cov


def _power_iteration_sym(matrix: List[List[float]], max_iter: int = 200, tol: float = 1e-10) -> Tuple[float, List[float]]:
    """Power iteration: extract the dominant eigenvector of a symmetric matrix."""
    k = len(matrix)
    v = [1.0 if i == 0 else 0.0 for i in range(k)]
    eigenvalue = 0.0
    for _ in range(max_iter):
        w = [sum(a * b for a, b in zip(matrix[i], v)) for i in range(k)]
        norm = math.sqrt(sum(x * x for x in w))
        if norm < 1e-15:
            break
        new_lambda = sum(a * b for a, b in zip(v, w))
        v = [x / norm for x in w]
        if abs(new_lambda - eigenvalue) < tol:
            eigenvalue = new_lambda
            break
        eigenvalue = new_lambda
    return eigenvalue, v


def _deflate_sym(matrix: List[List[float]], eigenvalue: float, eigenvector: List[float]) -> List[List[float]]:
    k = len(matrix)
    out = [[0.0] * k for _ in range(k)]
    for i in range(k):
        for j in range(k):
            out[i][j] = matrix[i][j] - eigenvalue * eigenvector[i] * eigenvector[j]
    return out


def _entropy2(p1: float, p2: float) -> float:
    h = 0.0
    if p1 > 1e-15:
        h -= p1 * math.log(p1)
    if p2 > 1e-15:
        h -= p2 * math.log(p2)
    return h


# ─── Public API ──────────────────────────────────────────────────────────────

def compute_pca(candles: List[Candle]) -> Optional[PcaResult]:
    """Compute PCA on 8 technical indicators extracted from candles.

    Returns the top 3 principal components, their eigenvalues, explained
    variance ratios, and the loadings matrix (how each indicator maps to each
    PC).
    """
    raw_cols = _build_indicator_matrix(candles)
    if raw_cols is None:
        return None
    std_cols, _m, _s = _standardize_columns(raw_cols)
    k = len(std_cols)
    cov = _covariance_matrix(std_cols)
    total_variance = sum(cov[i][i] for i in range(k))

    num_components = 3
    eigenvalues: List[float] = []
    eigenvectors: List[List[float]] = []
    current = cov

    for _ in range(num_components):
        val, vec = _power_iteration_sym(current, 200, 1e-10)
        if abs(val) < 1e-15:
            break
        eigenvalues.append(val)
        eigenvectors.append(vec[:])
        current = _deflate_sym(current, val, vec)

    if not eigenvalues:
        return None

    if abs(total_variance) < 1e-15:
        explained_variance_ratio = [0.0] * len(eigenvalues)
    else:
        explained_variance_ratio = [ev / total_variance for ev in eigenvalues]
    cumulative_variance = sum(explained_variance_ratio)

    nc = len(eigenvectors)
    loadings = [[eigenvectors[j][i] for j in range(nc)] for i in range(k)]

    return PcaResult(
        eigenvalues=eigenvalues,
        explained_variance_ratio=explained_variance_ratio,
        cumulative_variance=cumulative_variance,
        loadings=loadings,
    )


def compute_feature_redundancy(candles: List[Candle]) -> Optional[FeatureRedundancyResult]:
    """Compute pairwise Pearson correlations between all 8 indicators and
    identify redundant pairs with |correlation| > 0.8.
    """
    raw_cols = _build_indicator_matrix(candles)
    if raw_cols is None:
        return None
    k = len(raw_cols)
    n = len(raw_cols[0])

    corr_matrix = [0.0] * (k * k)
    means = [0.0] * k
    sds = [0.0] * k
    for j in range(k):
        valid = [v for v in raw_cols[j] if not math.isnan(v)]
        means[j] = mean(valid)
        sd = std_dev(valid)
        sds[j] = 1.0 if abs(sd) < 1e-12 else sd
    for i in range(k):
        for j in range(k):
            num = 0.0
            count = 0
            for t in range(n):
                if not math.isnan(raw_cols[i][t]) and not math.isnan(raw_cols[j][t]):
                    num += (raw_cols[i][t] - means[i]) * (raw_cols[j][t] - means[j])
                    count += 1
            denom = sds[i] * sds[j] * count
            corr_matrix[i * k + j] = 0.0 if abs(denom) < 1e-15 else num / denom

    redundant_pairs: List[Tuple[int, int, float]] = []
    for i in range(k):
        for j in range(i + 1, k):
            c = corr_matrix[i * k + j]
            if abs(c) > 0.8:
                redundant_pairs.append((i, j, c))

    # Recommended subset: greedily pick features that are not redundant with
    # already-selected ones, preferring features that appear in fewer
    # redundant pairs (more unique information).
    skip = [False] * k
    pair_count = [0] * k
    for a, b, _ in redundant_pairs:
        pair_count[a] += 1
        pair_count[b] += 1
    order = list(range(k))
    order.sort(key=lambda idx: pair_count[idx])
    recommended: List[int] = []
    for idx in order:
        if skip[idx]:
            continue
        recommended.append(idx)
        for j in range(k):
            if j != idx and abs(corr_matrix[idx * k + j]) > 0.8:
                skip[j] = True
    recommended.sort()

    return FeatureRedundancyResult(
        correlation_matrix=corr_matrix,
        redundant_pairs=redundant_pairs,
        recommended_subset=recommended,
    )


def compute_information_gain(candles: List[Candle]) -> Optional[InformationGainResult]:
    """Compute information gain of each indicator with respect to next-candle
    direction (up / down). Indicators are discretised into 5 bins.

    IG(X) = H(Y) - H(Y|X)

    where Y = next candle direction (1=up, 0=down).
    """
    raw_cols = _build_indicator_matrix(candles)
    if raw_cols is None:
        return None
    k = len(raw_cols)
    n = len(raw_cols[0])
    if n < 2:
        return None

    closes_vals = closes(candles)
    y = [0] * n
    valid_rows: List[int] = []
    for i in range(n - 1):
        y[i] = 1 if closes_vals[i + 1] > closes_vals[i] else 0
        all_valid = all(not math.isnan(raw_cols[j][i]) for j in range(k))
        if all_valid:
            valid_rows.append(i)
    if not valid_rows:
        return None

    count_up = sum(1 for i in valid_rows if y[i] == 1)
    total = float(len(valid_rows))
    p_up = count_up / total
    p_down = 1.0 - p_up
    h_y = _entropy2(p_up, p_down)

    num_bins = 5
    ig_scores: List[Tuple[int, float]] = []

    for j in range(k):
        vals = [raw_cols[j][i] for i in valid_rows]
        sorted_vals = sorted(vals)
        breakpoints: List[float] = []
        for q in range(1, num_bins):
            idx = int(q / num_bins * len(sorted_vals))
            idx = min(idx, len(sorted_vals) - 1)
            breakpoints.append(sorted_vals[idx])
        # dedup
        deduped: List[float] = []
        for bp in breakpoints:
            if not deduped or abs(bp - deduped[-1]) >= 1e-15:
                deduped.append(bp)
        breakpoints = deduped

        bins: List[int] = []
        for v in vals:
            b = 0
            for idx, bp in enumerate(breakpoints):
                if v > bp:
                    b = idx + 1
            bins.append(b)

        num_actual_bins = len(breakpoints) + 1
        h_y_given_x = 0.0
        for bin_idx in range(num_actual_bins):
            bin_indices = [i for i in range(len(valid_rows)) if bins[i] == bin_idx]
            if not bin_indices:
                continue
            bin_size = float(len(bin_indices))
            bin_up = sum(1 for i in bin_indices if y[valid_rows[i]] == 1)
            bin_p = bin_size / total
            bin_p_up = bin_up / bin_size
            bin_p_down = 1.0 - bin_p_up
            h_y_given_x += bin_p * _entropy2(bin_p_up, bin_p_down)

        ig = h_y - h_y_given_x
        ig_scores.append((j, ig))

    ig_scores.sort(key=lambda x: x[1], reverse=True)

    return InformationGainResult(indicators=ig_scores)
