"""Math helper functions.
Replaces: src/math/helpers.rs
"""
import math
from typing import List

from engine.candle import Candle


def closes(candles: List[Candle]) -> List[float]:
    return [float(c.close) for c in candles]

def highs(candles: List[Candle]) -> List[float]:
    return [float(c.high) for c in candles]

def lows(candles: List[Candle]) -> List[float]:
    return [float(c.low) for c in candles]

def opens(candles: List[Candle]) -> List[float]:
    return [float(c.open) for c in candles]

def timestamps(candles: List[Candle]) -> List[int]:
    return [c.timestamp for c in candles]

def typical(candles: List[Candle]) -> List[float]:
    return [(c.high + c.low + c.close) / 3.0 for c in candles]


def mean(data: List[float]) -> float:
    if not data:
        return 0.0
    total = 0.0
    count = 0
    for v in data:
        if math.isfinite(v):
            total += v
            count += 1
    return total / count if count > 0 else 0.0


def std_dev(data: List[float]) -> float:
    if len(data) < 2:
        return 0.0
    m = mean(data)
    sum_sq = 0.0
    count = 0
    for v in data:
        if math.isfinite(v):
            sum_sq += (v - m) ** 2
            count += 1
    return math.sqrt(sum_sq / (count - 1)) if count >= 2 else 0.0


def variance(data: List[float]) -> float:
    if len(data) < 2:
        return 0.0
    m = mean(data)
    sum_sq = 0.0
    count = 0
    for v in data:
        if math.isfinite(v):
            sum_sq += (v - m) ** 2
            count += 1
    return sum_sq / (count - 1) if count >= 2 else 0.0


def compute_ema_values(prices: List[float], period: int) -> List[float]:
    if len(prices) < period:
        return []
    alpha = 2.0 / (period + 1)
    ema = [sum(prices[:period]) / period]
    for i in range(period, len(prices)):
        ema.append(prices[i] * alpha + ema[-1] * (1.0 - alpha))
    return ema


def ema(data: List[float], period: int) -> List[float]:
    """EMA for the full series (returns same length as input)."""
    if not data:
        return []
    k = 2.0 / (period + 1)
    result = [data[0]]
    for i in range(1, len(data)):
        result.append(data[i] * k + result[-1] * (1 - k))
    return result


def sma(data: List[float], period: int) -> List[float]:
    """Simple moving average, returns list starting at index period-1."""
    if len(data) < period:
        return []
    result = []
    s = sum(data[:period])
    result.append(s / period)
    for i in range(period, len(data)):
        s += data[i] - data[i - period]
        result.append(s / period)
    return result


def sma_full(data: List[float], period: int) -> List[float]:
    """SMA returning same length as input (NaN-padded)."""
    result = [float('nan')] * len(data)
    if len(data) < period:
        return result
    s = sum(data[:period])
    result[period - 1] = s / period
    for i in range(period, len(data)):
        s += data[i] - data[i - period]
        result[i] = s / period
    return result


def wma(data: List[float], period: int) -> List[float]:
    """Weighted moving average."""
    if len(data) < period:
        return []
    denom = period * (period + 1) / 2
    result = []
    for i in range(period - 1, len(data)):
        total = 0.0
        for j in range(period):
            total += data[i - period + 1 + j] * (j + 1)
        result.append(total / denom)
    return result


def highest(data: List[float]) -> float:
    if not data:
        return 0.0
    return max(data)


def lowest(data: List[float]) -> float:
    if not data:
        return 0.0
    return min(data)


def rolling_highest(data: List[float], period: int) -> List[float]:
    """Rolling highest over window."""
    result = [float('nan')] * (period - 1)
    for i in range(period - 1, len(data)):
        result.append(max(data[i - period + 1:i + 1]))
    return result


def rolling_lowest(data: List[float], period: int) -> List[float]:
    result = [float('nan')] * (period - 1)
    for i in range(period - 1, len(data)):
        result.append(min(data[i - period + 1:i + 1]))
    return result


def safe_div(a: float, b: float, default: float = 0.0) -> float:
    if abs(b) < 1e-15:
        return default
    return a / b


def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def linear_regression(y: List[float]):
    """Simple linear regression. Returns (slope, intercept, r_squared)."""
    n = len(y)
    if n < 2:
        return 0.0, 0.0, 0.0
    x_mean = (n - 1) / 2.0
    y_mean = sum(y) / n
    ss_xy = 0.0
    ss_xx = 0.0
    ss_yy = 0.0
    for i in range(n):
        dx = i - x_mean
        dy = y[i] - y_mean
        ss_xy += dx * dy
        ss_xx += dx * dx
        ss_yy += dy * dy
    slope = ss_xy / ss_xx if ss_xx > 0 else 0.0
    intercept = y_mean - slope * x_mean
    if ss_yy > 0:
        r_sq = (ss_xy * ss_xy) / (ss_xx * ss_yy)
    else:
        r_sq = 0.0
    return slope, intercept, r_sq


def correlation(x: List[float], y: List[float]) -> float:
    """Pearson correlation coefficient."""
    n = min(len(x), len(y))
    if n < 2:
        return 0.0
    mx = mean(x[:n])
    my = mean(y[:n])
    sxy = sxx = syy = 0.0
    for i in range(n):
        dx = x[i] - mx
        dy = y[i] - my
        sxy += dx * dy
        sxx += dx * dx
        syy += dy * dy
    denom = math.sqrt(sxx * syy)
    return sxy / denom if denom > 0 else 0.0


def skewness(data: List[float]) -> float:
    n = len(data)
    if n < 3:
        return 0.0
    m = mean(data)
    s = std_dev(data)
    if s == 0:
        return 0.0
    return sum((v - m) ** 3 for v in data) / (n * s ** 3)


def kurtosis(data: List[float]) -> float:
    """Excess kurtosis (Fisher definition)."""
    n = len(data)
    if n < 4:
        return 0.0
    m = mean(data)
    s = std_dev(data)
    if s == 0:
        return 0.0
    m4 = sum((v - m) ** 4 for v in data) / n
    return m4 / (s ** 4) - 3.0
