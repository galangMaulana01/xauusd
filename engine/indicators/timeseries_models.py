"""Time series models for price analysis.
Replaces: src/indicators/timeseries_models.rs
"""
import math
from dataclasses import dataclass, field
from typing import List, Optional

from engine.candle import Candle
from engine.math_utils import (
    closes, highs, lows, mean, std_dev, variance,
    compute_ema_values,
)


# ─── Result Dataclasses ──────────────────────────────────────────────────────


@dataclass
class ArResult:
    coefficients: List[float] = field(default_factory=list)
    predicted_value: float = 0.0
    residual_variance: float = 0.0
    aic: float = 0.0


@dataclass
class HoltWintersResult:
    level: float = 0.0
    trend: float = 0.0
    forecast_1: float = 0.0
    forecast_5: float = 0.0
    forecast_10: float = 0.0


@dataclass
class ThetaResult:
    theta_forecast: float = 0.0
    theta_component: float = 0.0
    ses_component: float = 0.0


@dataclass
class CoppockResult:
    value: float = 0.0
    signal: str = ""


@dataclass
class TemaResult:
    tema: float = 0.0
    trend: str = ""


@dataclass
class RmiResult:
    rmi: float = 0.0
    signal: str = ""


@dataclass
class SavitzkyGolayResult:
    smoothed_price: float = 0.0
    velocity: float = 0.0
    acceleration: float = 0.0


# ─── 1. AR(p) Autoregressive Model ──────────────────────────────────────────


def compute_ar(candles: List[Candle]) -> Optional[ArResult]:
    """Fit an AR(p) model using Durbin-Levinson recursion.
    p = min(5, n//10). Returns coefficients, predicted next value, residual variance, and AIC.
    """
    prices = closes(candles)
    n = len(prices)
    if n < 12:
        return None
    p = min(5, n // 10)
    if p == 0:
        return None
    m = mean(prices)
    var = variance(prices)
    if var == 0.0:
        return None
    # Compute autocorrelation r[k] for k = 0..=p
    r = [0.0] * (p + 1)
    for k in range(p + 1):
        s = 0.0
        for i in range(k, n):
            s += (prices[i] - m) * (prices[i - k] - m)
        r[k] = s / (n * var)
    r[0] = 1.0
    # Durbin-Levinson recursion
    phi = [[0.0] * (p + 1) for _ in range(p + 1)]
    phi[1][1] = r[1]
    for k in range(2, p + 1):
        num = r[k]
        den = 1.0
        for j in range(1, k):
            num -= phi[k - 1][j] * r[k - j]
            den -= phi[k - 1][j] * r[j]
        phi[k][k] = 0.0 if abs(den) < 1e-15 else num / den
        for j in range(1, k):
            phi[k][j] = phi[k - 1][j] - phi[k][k] * phi[k - 1][k - j]
    # Extract final coefficients
    coeffs = [phi[p][j] for j in range(1, p + 1)]
    # Constant term c = mean * (1 - sum of coefficients)
    coeff_sum = sum(coeffs)
    c = m * (1.0 - coeff_sum)
    # Predicted value: c + sum(phi[p,j] * y[n-j]) for j=1..p
    predicted = c
    for j in range(p):
        predicted += coeffs[j] * prices[n - 1 - j]
    # Residual variance
    min_train = p + 1
    sse = 0.0
    count = 0
    for t in range(min_train, n):
        fitted = c
        for j in range(p):
            fitted += coeffs[j] * prices[t - 1 - j]
        resid = prices[t] - fitted
        sse += resid * resid
        count += 1
    residual_variance = sse / count if count > 0 else var
    # AIC = n*ln(sigma^2) + 2*(p+1)
    if residual_variance > 0.0:
        aic = count * math.log(residual_variance) + 2.0 * (p + 1.0)
    else:
        aic = float('-inf')
    return ArResult(
        coefficients=coeffs,
        predicted_value=predicted,
        residual_variance=residual_variance,
        aic=aic,
    )


# ─── 2. Holt-Winters Triple Exponential Smoothing (no seasonality) ───────────


def compute_holt_winters(candles: List[Candle]) -> Optional[HoltWintersResult]:
    """Holt-Winters double exponential smoothing (no seasonality component).
    Returns level, trend, and 1/5/10-step ahead forecasts.
    """
    prices = closes(candles)
    n = len(prices)
    if n < 3:
        return None
    alpha = 0.3
    beta = 0.1
    # Initialize
    level = prices[0]
    trend = prices[1] - prices[0]
    # Update through all observations
    for t in range(1, n):
        new_level = alpha * prices[t] + (1.0 - alpha) * (level + trend)
        trend = beta * (new_level - level) + (1.0 - beta) * trend
        level = new_level
    return HoltWintersResult(
        level=level,
        trend=trend,
        forecast_1=level + 1.0 * trend,
        forecast_5=level + 5.0 * trend,
        forecast_10=level + 10.0 * trend,
    )


# ─── 3. Theta Model ─────────────────────────────────────────────────────────


def compute_theta(candles: List[Candle]) -> Optional[ThetaResult]:
    """Theta model for time series decomposition and forecasting.
    Uses theta=0.5 and SES alpha=0.5.
    """
    prices = closes(candles)
    n = len(prices)
    if n < 5:
        return None
    theta = 0.5
    ses_alpha = 0.5
    # Theta line 1: short-term, y1[t] = y[t] * theta
    y1 = [v * theta for v in prices]
    # Theta line 2: long-term via SES, y2[t] = SES(y[t]) * (2 - theta)
    # SES initialization
    ses = prices[0]
    for i in range(1, n):
        ses = ses_alpha * prices[i] + (1.0 - ses_alpha) * ses
    # ses is now the last SES value applied to the full series
    # Forecast for line 1: use last value (SES of y1 with same alpha)
    ses_y1 = y1[0]
    for i in range(1, n):
        ses_y1 = ses_alpha * y1[i] + (1.0 - ses_alpha) * ses_y1
    # Forecast for line 2: SES extrapolation
    y2_forecast = ses * (2.0 - theta)
    # Theta forecast = average of both lines' forecasts
    theta_forecast = (ses_y1 + y2_forecast) / 2.0
    return ThetaResult(
        theta_forecast=theta_forecast,
        theta_component=ses_y1,
        ses_component=y2_forecast,
    )


# ─── 4. Coppock Curve ───────────────────────────────────────────────────────


def compute_coppock(candles: List[Candle]) -> Optional[CoppockResult]:
    """Coppock Curve indicator.
    ROC_14 + ROC_11 smoothed with WMA(10).
    """
    prices = closes(candles)
    n = len(prices)
    if n < 25:
        return None
    roc_long = 14
    roc_short = 11
    wma_period = 10
    start = roc_long  # first index where both ROCs are valid
    # Compute ROC sum: ROC_14 + ROC_11
    roc_sum = []
    for i in range(start, n):
        roc14 = ((prices[i] - prices[i - roc_long]) / prices[i - roc_long] * 100.0
                 if prices[i - roc_long] != 0.0 else 0.0)
        roc11 = ((prices[i] - prices[i - roc_short]) / prices[i - roc_short] * 100.0
                 if prices[i - roc_short] != 0.0 else 0.0)
        roc_sum.append(roc14 + roc11)
    if len(roc_sum) < wma_period:
        return None
    # WMA with linear weights over the last wma_period values
    weight_sum = sum(range(1, wma_period + 1))
    last_wma_slice = roc_sum[len(roc_sum) - wma_period:]
    coppock = 0.0
    for i, val in enumerate(last_wma_slice):
        coppock += (i + 1.0) * val
    coppock /= weight_sum
    # Signal: buy when Coppock crosses above zero from below
    # Check if previous value was <= 0 and current > 0
    if len(roc_sum) >= wma_period + 1:
        prev_wma_slice = roc_sum[len(roc_sum) - wma_period - 1: len(roc_sum) - 1]
    else:
        signal = "bullish" if coppock > 0.0 else "bearish"
        return CoppockResult(value=coppock, signal=signal)
    prev_coppock = 0.0
    for i, val in enumerate(prev_wma_slice):
        prev_coppock += (i + 1.0) * val
    prev_coppock /= weight_sum
    if prev_coppock <= 0.0 and coppock > 0.0:
        signal = "buy_crossover"
    elif coppock > 0.0:
        signal = "bullish"
    else:
        signal = "bearish"
    return CoppockResult(value=coppock, signal=signal)


# ─── 5. TEMA (Triple EMA) ──────────────────────────────────────────────────


def compute_tema(candles: List[Candle]) -> Optional[TemaResult]:
    """Triple Exponential Moving Average (TEMA).
    TEMA = 3*EMA1 - 3*EMA2 + EMA3
    """
    prices = closes(candles)
    period = 20
    if len(prices) < period * 3:
        return None
    ema1 = compute_ema_values(prices, period)
    if len(ema1) < period:
        return None
    ema2 = compute_ema_values(ema1, period)
    if len(ema2) < period:
        return None
    ema3 = compute_ema_values(ema2, period)
    if not ema3:
        return None
    e1 = ema1[-1]
    e2 = ema2[-1]
    e3 = ema3[-1]
    tema = 3.0 * e1 - 3.0 * e2 + e3
    last_price = prices[-1]
    trend = "bullish" if last_price > tema else "bearish"
    return TemaResult(tema=tema, trend=trend)


# ─── 6. Relative Momentum Index (RMI) ───────────────────────────────────────


def compute_rmi(candles: List[Candle]) -> Optional[RmiResult]:
    """Relative Momentum Index (RMI).
    RSI applied to momentum-lagged differences instead of raw price changes.
    """
    rsi_period = 14
    momentum_period = 5
    prices = closes(candles)
    n = len(prices)
    if n < rsi_period + momentum_period + 1:
        return None
    # Compute momentum-lagged differences: diff[i] = price[i] - price[i - momentum_period]
    diffs = []
    for i in range(momentum_period, n):
        diffs.append(prices[i] - prices[i - momentum_period])
    if len(diffs) < rsi_period:
        return None
    # Compute initial average gain/loss over first rsi_period differences
    avg_gain = 0.0
    avg_loss = 0.0
    for i in range(rsi_period):
        if diffs[i] > 0.0:
            avg_gain += diffs[i]
        else:
            avg_loss += -diffs[i]
    avg_gain /= rsi_period
    avg_loss /= rsi_period
    # Smooth using Wilder's method
    for i in range(rsi_period, len(diffs)):
        gain = diffs[i] if diffs[i] > 0.0 else 0.0
        loss = -diffs[i] if diffs[i] < 0.0 else 0.0
        avg_gain = (avg_gain * (rsi_period - 1.0) + gain) / rsi_period
        avg_loss = (avg_loss * (rsi_period - 1.0) + loss) / rsi_period
    rs = 100.0 if avg_loss == 0.0 else avg_gain / avg_loss
    rmi = 100.0 - 100.0 / (1.0 + rs)
    if rmi > 70.0:
        signal = "overbought"
    elif rmi < 30.0:
        signal = "oversold"
    else:
        signal = "neutral"
    return RmiResult(rmi=rmi, signal=signal)


# ─── 7. Savitzky-Golay Filter (polynomial smoothing, k=3, w=15) ─────────────

# Precomputed Savitzky-Golay coefficients for window=15, polynomial order=3.
# Source: standard tables (e.g. Steinier et al. 1972 / Gorry 1990).
# Smoothing coefficients (normalized by 1/sum_of_weights for unit DC gain):
# Raw integer numerators for w=15, k=3:
#   [-78, -13, 42, 87, 122, 147, 162, 167, 162, 147, 122, 87, 42, -13, -78]
# Denominator = 1105
_SG_SMOOTH = [
    -78.0 / 1105.0,
    -13.0 / 1105.0,
    42.0 / 1105.0,
    87.0 / 1105.0,
    122.0 / 1105.0,
    147.0 / 1105.0,
    162.0 / 1105.0,
    167.0 / 1105.0,
    162.0 / 1105.0,
    147.0 / 1105.0,
    122.0 / 1105.0,
    87.0 / 1105.0,
    42.0 / 1105.0,
    -13.0 / 1105.0,
    -78.0 / 1105.0,
]

# First-derivative coefficients for w=15, k=3.
# Numerators divided by 334152. Antisymmetric: c[i] = -c[N-1-i], center = 0, sum = 0.
_SG_DERIV1 = [
    12922.0 / 334152.0,
    -4121.0 / 334152.0,
    -14150.0 / 334152.0,
    -18334.0 / 334152.0,
    -17842.0 / 334152.0,
    -13843.0 / 334152.0,
    -7506.0 / 334152.0,
    0.0,
    7506.0 / 334152.0,
    13843.0 / 334152.0,
    17842.0 / 334152.0,
    18334.0 / 334152.0,
    14150.0 / 334152.0,
    4121.0 / 334152.0,
    -12922.0 / 334152.0,
]

# Second-derivative coefficients for w=15, k=3.
# Numerators divided by 6188. Symmetric: c[i] = c[N-1-i], sum = 0.
_SG_DERIV2 = [
    91.0 / 6188.0,
    52.0 / 6188.0,
    19.0 / 6188.0,
    -8.0 / 6188.0,
    -29.0 / 6188.0,
    -44.0 / 6188.0,
    -53.0 / 6188.0,
    -56.0 / 6188.0,
    -53.0 / 6188.0,
    -44.0 / 6188.0,
    -29.0 / 6188.0,
    -8.0 / 6188.0,
    19.0 / 6188.0,
    52.0 / 6188.0,
    91.0 / 6188.0,
]


def _convolve_center(data: List[float], kernel: List[float], center: int) -> float:
    """Apply a 15-point symmetric convolution kernel to data at the center of a window."""
    half = 7
    result = 0.0
    for k_idx, coeff in enumerate(kernel):
        idx = center + k_idx
        if idx >= half and idx - half < len(data):
            result += coeff * data[idx - half]
    return result


def compute_savitzky_golay(candles: List[Candle]) -> Optional[SavitzkyGolayResult]:
    """Savitzky-Golay filter with window=15, polynomial order=3.
    Returns smoothed price, velocity (1st derivative), and acceleration (2nd derivative).
    """
    prices = closes(candles)
    n = len(prices)
    window = 15
    if n < window:
        return None
    # Apply at the rightmost valid center (needs 7 points on each side)
    # center + 7 must be < n, so center = n - 8
    center = n - 8
    smoothed_price = _convolve_center(prices, _SG_SMOOTH, center)
    velocity = _convolve_center(prices, _SG_DERIV1, center)
    acceleration = _convolve_center(prices, _SG_DERIV2, center)
    return SavitzkyGolayResult(
        smoothed_price=smoothed_price,
        velocity=velocity,
        acceleration=acceleration,
    )
