"""Volatility indicators.
Replaces: src/indicators/volatility.rs
"""
from typing import Optional, List

from engine.candle import (
    Candle,
    VolatilityResult,
    AtrResult,
    BollingerResult,
    KeltnerResult,
    ChoppinessResult,
    GarmanKlassResult,
    ParkinsonResult,
    VortexResult,
    ChaikinVolResult,
)
from engine.math_utils import (
    closes,
    highs,
    lows,
    mean,
    std_dev,
    highest,
    lowest,
    compute_ema_values,
)

import math


def compute_volatility(candles: List[Candle]) -> Optional[VolatilityResult]:
    """Standard deviation of close prices with classification."""
    p = closes(candles)
    if len(p) < 10:
        return None
    sd = std_dev(p)
    if sd < 5.0:
        c = "low"
    elif sd > 20.0:
        c = "high"
    else:
        c = "normal"
    return VolatilityResult(std_dev=sd, classification=c)


def compute_atr(candles: List[Candle]) -> Optional[AtrResult]:
    """Average True Range (14-period Wilder smoothed)."""
    period = 14
    if len(candles) < period + 1:
        return None

    trs: List[float] = []
    for i in range(1, len(candles)):
        h = float(candles[i].high)
        l = float(candles[i].low)
        pc = float(candles[i - 1].close)
        tr = max(h - l, abs(h - pc), abs(l - pc))
        trs.append(tr)

    if len(trs) < period:
        return None

    atr = sum(trs[:period]) / period
    for i in range(period, len(trs)):
        atr = (atr * (period - 1.0) + trs[i]) / period

    last_close = float(candles[-1].close)
    norm = 0.0 if last_close == 0.0 else atr / last_close * 100.0

    return AtrResult(atr=atr, normalized_atr=norm)


def compute_bollinger(candles: List[Candle]) -> Optional[BollingerResult]:
    """Bollinger Bands (20-period, 2-sigma)."""
    period = 20
    prices = closes(candles)
    if len(prices) < period:
        return None

    r = prices[len(prices) - period:]
    m = mean(r)
    sd = std_dev(r)
    upper = m + 2.0 * sd
    lower = m - 2.0 * sd

    bw = 0.0 if m == 0.0 else (upper - lower) / m

    if upper == lower:
        pb = 0.5
    else:
        last_price = prices[-1] if prices else m
        pb = (last_price - lower) / (upper - lower)

    if bw < 0.05:
        squeeze = "squeeze"
    elif bw > 0.15:
        squeeze = "wide"
    else:
        squeeze = "normal"

    return BollingerResult(
        upper=upper,
        middle=m,
        lower=lower,
        bandwidth=bw,
        percent_b=pb,
        squeeze=squeeze,
    )


def compute_keltner(candles: List[Candle]) -> Optional[KeltnerResult]:
    """Keltner Channels (20-period EMA ± 1.5× ATR)."""
    period = 20
    if len(candles) < period:
        return None

    p = closes(candles)
    e = compute_ema_values(p, period)
    if not e:
        return None

    atr_result = compute_atr(candles)
    atr_val = atr_result.atr if atr_result is not None else 0.0
    mid = e[-1]

    return KeltnerResult(
        upper=mid + 1.5 * atr_val,
        middle=mid,
        lower=mid - 1.5 * atr_val,
    )


def compute_choppiness(candles: List[Candle]) -> Optional[ChoppinessResult]:
    """Choppiness Index (14-period)."""
    period = 14
    if len(candles) < period:
        return None

    hs = highs(candles)
    ls = lows(candles)
    cs = closes(candles)
    n = len(cs)

    tr_sum = 0.0
    for i in range(n - period, n):
        if i > 0:
            tr = max(hs[i] - ls[i], abs(hs[i] - cs[i - 1]), abs(ls[i] - cs[i - 1]))
        else:
            tr = hs[i] - ls[i]
        tr_sum += tr

    highest_period = highest(hs[n - period:])
    lowest_period = lowest(ls[n - period:])
    rng = highest_period - lowest_period

    if rng == 0.0:
        ci = 50.0
    else:
        ci = math.log10(tr_sum / rng) / math.log10(period) * 100.0

    if ci > 60.0:
        mt = "choppy/ranging"
    elif ci < 38.2:
        mt = "trending"
    else:
        mt = "mixed"

    return ChoppinessResult(ci=ci, market_type=mt)


def compute_garman_klass(candles: List[Candle]) -> Optional[GarmanKlassResult]:
    """Garman-Klass volatility estimator."""
    if not candles:
        return None

    total = 0.0
    for c in candles:
        o = float(c.open)
        h = float(c.high)
        l = float(c.low)
        cl = float(c.close)
        if o == 0.0 or l == 0.0:
            continue
        u = math.log(h / o)
        d = math.log(l / o)
        c_ = math.log(cl / o)
        total += 0.5 * (u - d) ** 2 - (2.0 * math.log(2.0) - 1.0) * c_ ** 2

    variance = total / len(candles)
    volatility = math.sqrt(variance)
    return GarmanKlassResult(variance=variance, volatility=volatility)


def compute_parkinson(candles: List[Candle]) -> Optional[ParkinsonResult]:
    """Parkinson volatility estimator."""
    if not candles:
        return None

    total = 0.0
    for c in candles:
        h = float(c.high)
        l = float(c.low)
        if l == 0.0:
            continue
        total += math.log(h / l) ** 2

    variance = total / (4.0 * math.log(2.0) * len(candles))
    volatility = math.sqrt(variance)
    return ParkinsonResult(variance=variance, volatility=volatility)


def compute_vortex(candles: List[Candle]) -> Optional[VortexResult]:
    """Vortex Indicator (14-period)."""
    period = 14
    if len(candles) < period + 1:
        return None

    n = len(candles)
    vmp = 0.0
    vmm = 0.0
    tr_sum = 0.0

    for i in range(n - period, n):
        h = float(candles[i].high)
        l = float(candles[i].low)
        pl = float(candles[i - 1].low)
        ph = float(candles[i - 1].high)
        vmp += abs(h - pl)
        vmm += abs(l - ph)
        pc = float(candles[i - 1].close)
        tr = max(h - l, abs(h - pc), abs(l - pc))
        tr_sum += tr

    if tr_sum == 0.0:
        return None

    vi_plus = vmp / tr_sum
    vi_minus = vmm / tr_sum
    trend = "bullish" if vi_plus > vi_minus else "bearish"

    return VortexResult(vi_plus=vi_plus, vi_minus=vi_minus, trend=trend)


def compute_chaikin_vol(candles: List[Candle]) -> Optional[ChaikinVolResult]:
    """Chaikin Volatility (10-period EMA of high-low spread, 10-bar ROC)."""
    period = 10
    roc_lag = 10
    if len(candles) < period + roc_lag + 1:
        return None

    spreads = [float(c.high - c.low) for c in candles]
    ema1 = compute_ema_values(spreads, period)
    if not ema1 or len(ema1) < roc_lag + 1:
        return None

    current = ema1[-1]
    prev = ema1[len(ema1) - 1 - roc_lag]
    chaikin_vol = 0.0 if prev == 0.0 else (current - prev) / prev * 100.0

    if chaikin_vol > 10.0:
        signal = "expanding"
    elif chaikin_vol < -10.0:
        signal = "contracting"
    else:
        signal = "neutral"

    return ChaikinVolResult(chaikin_vol=chaikin_vol, signal=signal)
