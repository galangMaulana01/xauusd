"""Momentum indicators.
Ports: src/indicators/momentum.rs
"""
from typing import List, Optional
from engine.candle import (
    Candle, RsiResult, StochasticResult, WilliamsResult, CciResult,
    RocResult, CmoResult, ElderRayResult, DpoResult,
)
from engine.math_utils import (
    closes, highs, lows, typical, mean, highest, lowest,
    compute_ema_values,
)


def compute_rsi(candles: List[Candle]) -> Optional[RsiResult]:
    """Relative Strength Index (Wilder, period=14)."""
    period = 14
    prices = closes(candles)
    if len(prices) < period + 1:
        return None
    gains: List[float] = []
    losses: List[float] = []
    for i in range(1, len(prices)):
        d = prices[i] - prices[i - 1]
        gains.append(d if d > 0.0 else 0.0)
        losses.append(-d if d < 0.0 else 0.0)
    ag = sum(gains[:period]) / period
    al = sum(losses[:period]) / period
    for i in range(period, len(gains)):
        ag = (ag * (period - 1) + gains[i]) / period
        al = (al * (period - 1) + losses[i]) / period
    rs = 100.0 if al == 0.0 else ag / al
    rsi = 100.0 - 100.0 / (1.0 + rs)
    if rsi > 70.0:
        signal = "overbought"
    elif rsi < 30.0:
        signal = "oversold"
    else:
        signal = "neutral"
    return RsiResult(value=rsi, signal=signal)


def compute_stochastic(candles: List[Candle]) -> Optional[StochasticResult]:
    """Stochastic Oscillator (%K / %D, period=14)."""
    period = 14
    if len(candles) < period:
        return None
    hs = highs(candles)
    ls = lows(candles)
    cs = closes(candles)
    n = len(cs)
    hh = highest(hs[n - period:])
    ll = lowest(ls[n - period:])
    if hh == ll:
        k = 50.0
    else:
        k = (cs[-1] - ll) / (hh - ll) * 100.0
    ks: List[float] = []
    for i in range(period + 1, n + 1):
        hh2 = highest(hs[i - period:i])
        ll2 = lowest(ls[i - period:i])
        if hh2 == ll2:
            ks.append(50.0)
        else:
            ks.append((cs[i - 1] - ll2) / (hh2 - ll2) * 100.0)
    if len(ks) < 3:
        d = k
    else:
        d = sum(ks[-3:]) / 3.0
    if k > 80.0:
        signal = "overbought"
    elif k < 20.0:
        signal = "oversold"
    else:
        signal = "neutral"
    return StochasticResult(k=k, d=d, signal=signal)


def compute_williams(candles: List[Candle]) -> Optional[WilliamsResult]:
    """Williams %R (period=14)."""
    period = 14
    if len(candles) < period:
        return None
    hs = highs(candles)
    ls = lows(candles)
    cs = closes(candles)
    n = len(cs)
    hh = highest(hs[n - period:])
    ll = lowest(ls[n - period:])
    if hh == ll:
        wr = -50.0
    else:
        wr = (hh - cs[-1]) / (hh - ll) * -100.0
    if wr < -80.0:
        signal = "oversold"
    elif wr > -20.0:
        signal = "overbought"
    else:
        signal = "neutral"
    return WilliamsResult(wr=wr, signal=signal)


def compute_cci(candles: List[Candle]) -> Optional[CciResult]:
    """Commodity Channel Index (period=20)."""
    period = 20
    if len(candles) < period:
        return None
    tp = typical(candles)
    recent = tp[len(tp) - period:]
    m = mean(recent)
    mad = sum(abs(v - m) for v in recent) / period
    if mad == 0.0:
        cci = 0.0
    else:
        cci = (tp[-1] - m) / (0.015 * mad)
    if cci > 100.0:
        signal = "overbought"
    elif cci < -100.0:
        signal = "oversold"
    else:
        signal = "neutral"
    return CciResult(cci=cci, signal=signal)


def compute_roc_result(candles: List[Candle]) -> Optional[RocResult]:
    """Rate of Change (5 and 10 period)."""
    p = closes(candles)
    r5: Optional[float] = None
    r10: Optional[float] = None
    if len(p) >= 6:
        r5 = (p[-1] - p[len(p) - 6]) / p[len(p) - 6] * 100.0
    if len(p) >= 11:
        r10 = (p[-1] - p[len(p) - 11]) / p[len(p) - 11] * 100.0
    if r5 is not None:
        if r5 > 0.5:
            mom = "strong_positive"
        elif r5 < -0.5:
            mom = "strong_negative"
        elif r5 > 0.0:
            mom = "positive"
        elif r5 < 0.0:
            mom = "negative"
        else:
            mom = "neutral"
    else:
        mom = "neutral"
    return RocResult(roc_5=r5, roc_10=r10, momentum=mom)


def compute_cmo(candles: List[Candle]) -> Optional[CmoResult]:
    """Chande Momentum Oscillator (period=14)."""
    period = 14
    p = closes(candles)
    if len(p) < period + 1:
        return None
    sum_up = 0.0
    sum_down = 0.0
    for i in range(len(p) - period, len(p)):
        diff = p[i] - p[i - 1]
        if diff > 0.0:
            sum_up += diff
        else:
            sum_down += -diff
    if sum_up + sum_down == 0.0:
        cmo = 0.0
    else:
        cmo = (sum_up - sum_down) / (sum_up + sum_down) * 100.0
    if cmo > 50.0:
        signal = "overbought"
    elif cmo < -50.0:
        signal = "oversold"
    else:
        signal = "neutral"
    return CmoResult(cmo=cmo, signal=signal)


def compute_elder_ray(candles: List[Candle]) -> Optional[ElderRayResult]:
    """Elder Ray (Bull/Bear Power, EMA period=13)."""
    period = 13
    if len(candles) < period:
        return None
    p = closes(candles)
    hs = highs(candles)
    ls = lows(candles)
    e = compute_ema_values(p, period)
    if not e:
        return None
    ema = e[-1]
    bp = hs[-1] - ema
    be = ls[-1] - ema
    if bp > 0.0 and be > 0.0:
        signal = "bullish"
    elif bp < 0.0 and be < 0.0:
        signal = "bearish"
    else:
        signal = "mixed"
    return ElderRayResult(bull_power=bp, bear_power=be, signal=signal)


def compute_dpo(candles: List[Candle]) -> Optional[DpoResult]:
    """Detrended Price Oscillator (period=20)."""
    period = 20
    p = closes(candles)
    ps = period // 2 + 1
    if len(p) < period + ps:
        return None
    sma = sum(p[len(p) - period - ps:len(p) - ps]) / period
    dpo = p[-1] - sma
    if dpo > 0.0:
        signal = "bullish"
    elif dpo < 0.0:
        signal = "bearish"
    else:
        signal = "neutral"
    return DpoResult(dpo=dpo, signal=signal)
