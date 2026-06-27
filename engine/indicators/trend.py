"""Trend indicators.
Ported from: src/indicators/trend.rs
"""
from __future__ import annotations

import math
from typing import List, Optional

from engine.candle import (
    Candle,
    LinearRegressionResult,
    FibonacciResult,
    EmaResult,
    PivotPointsResult,
    IchimokuResult,
    WmaResult,
    MacdResult,
    ParabolicSarResult,
    DonchianResult,
    SuperTrendResult,
    AdxResult,
    KstResult,
    DemaResult,
    AroonResult,
    FisherResult,
    TsiResult,
    KamaResult,
)
from engine.math_utils import (
    closes,
    highs,
    lows,
    mean,
    compute_ema_values,
    highest,
    lowest,
)


def compute_linear_regression(prices: List[float]) -> Optional[LinearRegressionResult]:
    n = len(prices)
    if n < 5:
        return None
    x_mean = (n - 1) / 2.0
    y_mean = mean(prices)
    num = 0.0
    den = 0.0
    for i, y in enumerate(prices):
        x = float(i)
        num += (x - x_mean) * (y - y_mean)
        den += (x - x_mean) ** 2
    if den == 0.0:
        return None
    slope = num / den
    intercept = y_mean - slope * x_mean
    predicted_close = slope * (n - 1) + intercept
    ss_res = 0.0
    ss_tot = 0.0
    for i, y in enumerate(prices):
        y_hat = slope * i + intercept
        ss_res += (y - y_hat) ** 2
        ss_tot += (y - y_mean) ** 2
    r_squared = 0.0 if ss_tot == 0.0 else 1.0 - ss_res / ss_tot
    if slope > 0.0:
        direction = "uptrend"
    elif slope < 0.0:
        direction = "downtrend"
    else:
        direction = "sideways"
    return LinearRegressionResult(
        predicted_close=predicted_close,
        slope=slope,
        r_squared=r_squared,
        direction=direction,
    )


def compute_fibonacci(candles: List[Candle]) -> Optional[FibonacciResult]:
    if len(candles) < 10:
        return None
    h = -math.inf
    l = math.inf
    for c in candles:
        hi = float(c.high)
        lo = float(c.low)
        if hi > h:
            h = hi
        if lo < l:
            l = lo
    rng = h - l
    if rng <= 0.0:
        return None
    return FibonacciResult(
        high=h,
        low=l,
        retracement_236=h - 0.236 * rng,
        retracement_382=h - 0.382 * rng,
        retracement_500=h - 0.5 * rng,
        retracement_618=h - 0.618 * rng,
        retracement_786=h - 0.786 * rng,
        extension_1272=h + 1.272 * rng,
        extension_1618=h + 1.618 * rng,
        extension_2618=h + 2.618 * rng,
    )


def compute_ema_result(candles: List[Candle]) -> Optional[EmaResult]:
    p = closes(candles)
    e9 = compute_ema_values(p, 9)
    e21 = compute_ema_values(p, 21)
    if not e9 or not e21:
        return None
    l9 = e9[-1]
    l21 = e21[-1]
    p9 = e9[-2] if len(e9) > 1 else l9
    p21 = e21[-2] if len(e21) > 1 else l21
    if p9 <= p21 and l9 > l21:
        crossover = "bullish_cross"
    elif p9 >= p21 and l9 < l21:
        crossover = "bearish_cross"
    else:
        crossover = "no_cross"
    trend = "bullish" if l9 > l21 else "bearish"
    return EmaResult(
        ema9=l9,
        ema21=l21,
        crossover=crossover,
        trend=trend,
    )


def compute_pivot_points(candles: List[Candle]) -> Optional[PivotPointsResult]:
    if not candles:
        return None
    c = candles[-1]
    h = float(c.high)
    l = float(c.low)
    cl = float(c.close)
    pp = (h + l + cl) / 3.0
    return PivotPointsResult(
        pp=pp,
        r1=2.0 * pp - l,
        r2=pp + (h - l),
        r3=h + 2.0 * (pp - l),
        s1=2.0 * pp - h,
        s2=pp - (h - l),
        s3=l - 2.0 * (h - pp),
    )


def compute_ichimoku(candles: List[Candle]) -> Optional[IchimokuResult]:
    if len(candles) < 9:
        return None
    hs = highs(candles)
    ls = lows(candles)
    ps = closes(candles)
    tenkan = (highest(hs[len(hs) - 9:]) + lowest(ls[len(ls) - 9:])) / 2.0
    kijun: Optional[float] = None
    if len(hs) >= 26:
        kijun = (highest(hs[len(hs) - 26:]) + lowest(ls[len(ls) - 26:])) / 2.0
    sa: Optional[float] = None
    if tenkan is not None and kijun is not None:
        sa = (tenkan + kijun) / 2.0
    sb: Optional[float] = None
    if len(hs) >= 52:
        sb = (highest(hs[len(hs) - 52:]) + lowest(ls[len(ls) - 52:])) / 2.0
    ch: Optional[float] = None
    if len(ps) >= 26:
        ch = ps[len(ps) - 26]
    return IchimokuResult(
        tenkan_sen=tenkan,
        kijun_sen=kijun,
        senkou_span_a=sa,
        senkou_span_b=sb,
        chikou_span=ch,
    )


def compute_wma_result(candles: List[Candle]) -> Optional[WmaResult]:
    p = closes(candles)

    # WMA-10
    w10: Optional[float] = None
    if len(p) >= 10:
        w = p[len(p) - 10:]
        total = 0.0
        for i, v in enumerate(w):
            total += v * (i + 1)
        w10 = total / 55.0

    # Hull MA 9
    h9: Optional[float] = None
    if len(p) >= 16:
        period = 9
        half = period // 2  # 4
        sqrtp = int(math.sqrt(period))  # 3

        raw_vals: List[float] = []
        for i in range(half, len(p)):
            # Half WMA: window is p[i-half..i]
            wh_num = 0.0
            for j, v in enumerate(p[i - half:i]):
                wh_num += v * (j + 1)
            wh = wh_num / ((half * (half + 1)) / 2.0)

            # Full WMA: window is p[start..i]
            start = i - period if i >= period else 0
            full_len = i - start
            wf_num = 0.0
            for j, v in enumerate(p[start:i]):
                wf_num += v * (j + 1)
            wf = wf_num / ((full_len * (full_len + 1)) / 2.0)

            raw_vals.append(2.0 * wh - wf)

        if len(raw_vals) >= sqrtp:
            final_slice = raw_vals[len(raw_vals) - sqrtp:]
            h9_num = 0.0
            for j, v in enumerate(final_slice):
                h9_num += v * (j + 1)
            h9 = h9_num / ((sqrtp * (sqrtp + 1)) / 2.0)

    return WmaResult(wma_10=w10, hull_ma_9=h9)


def compute_macd(candles: List[Candle]) -> Optional[MacdResult]:
    p = closes(candles)
    if len(p) < 35:
        return None
    e12 = compute_ema_values(p, 12)
    e26 = compute_ema_values(p, 26)
    if not e12 or not e26:
        return None
    macd_line = e12[-1] - e26[-1]
    # macd_vals: zip e12 and e26 (they have same length from same input)
    macd_vals = [a - b for a, b in zip(e12, e26)]
    sig = compute_ema_values(macd_vals, 9)
    signal_line = macd_line if not sig else sig[-1]
    histogram = macd_line - signal_line

    # Crossover detection
    if (
        histogram > 0.0
        and len(macd_vals) >= 2
        and (macd_vals[-2] - (sig[-2] if len(sig) >= 2 else signal_line)) <= 0.0
    ):
        crossover = "bullish"
    elif (
        histogram < 0.0
        and len(macd_vals) >= 2
        and (macd_vals[-2] - (sig[-2] if len(sig) >= 2 else signal_line)) >= 0.0
    ):
        crossover = "bearish"
    else:
        crossover = "neutral"

    return MacdResult(
        macd_line=macd_line,
        signal_line=signal_line,
        histogram=histogram,
        crossover=crossover,
    )


def compute_parabolic_sar(candles: List[Candle]) -> Optional[ParabolicSarResult]:
    if len(candles) < 3:
        return None
    hs = highs(candles)
    ls = lows(candles)
    af = 0.02
    trend = "up" if float(candles[0].close) < float(candles[1].close) else "down"
    ep = hs[1] if trend == "up" else ls[1]
    sar = ls[0] if trend == "up" else hs[0]

    for i in range(2, len(candles)):
        if trend == "up":
            if ls[i] < sar:
                trend = "down"
                sar = ep
                af = 0.02
                ep = ls[i]
                continue
            if hs[i] > ep:
                ep = hs[i]
                af = min(af + 0.02, 0.2)
            sar = sar + af * (ep - sar)
            if sar > ls[i]:
                sar = ls[i]
            if sar > ls[i - 1]:
                sar = ls[i - 1]
        else:
            if hs[i] > sar:
                trend = "up"
                sar = ep
                af = 0.02
                ep = hs[i]
                continue
            if ls[i] < ep:
                ep = ls[i]
                af = min(af + 0.02, 0.2)
            sar = sar + af * (ep - sar)
            if sar < hs[i]:
                sar = hs[i]
            if sar < hs[i - 1]:
                sar = hs[i - 1]

    return ParabolicSarResult(sar=sar, trend=trend)


def compute_donchian(candles: List[Candle]) -> Optional[DonchianResult]:
    period = 20
    if len(candles) < period:
        return None
    hs = highs(candles)
    ls = lows(candles)
    n = len(hs)
    upper = highest(hs[n - period:])
    lower = lowest(ls[n - period:])
    return DonchianResult(
        upper=upper,
        lower=lower,
        width=upper - lower,
    )


def compute_supertrend(candles: List[Candle]) -> Optional[SuperTrendResult]:
    period = 10
    mult = 3.0
    if len(candles) < period + 1:
        return None
    hs = highs(candles)
    ls = lows(candles)
    cs = closes(candles)
    n = len(hs)

    # True range series
    trs: List[float] = [hs[0] - ls[0]]
    for i in range(1, n):
        tr = max(
            hs[i] - ls[i],
            abs(hs[i] - cs[i - 1]),
            abs(ls[i] - cs[i - 1]),
        )
        trs.append(tr)

    # ATR (Wilder's smoothing)
    atr = sum(trs[:period]) / period
    atr_vals: List[float] = [atr]
    for i in range(period, n):
        atr = (atr * (period - 1) + trs[i]) / period
        atr_vals.append(atr)

    supertrend = 0.0
    trend_up = True
    for i in range(period, n):
        hl2 = (hs[i] + ls[i]) / 2.0
        upper = hl2 + mult * atr_vals[i - period]
        lower = hl2 - mult * atr_vals[i - period]
        if trend_up:
            if cs[i] > lower:
                supertrend = lower
            else:
                trend_up = False
                supertrend = upper
        else:
            if cs[i] < upper:
                supertrend = upper
            else:
                trend_up = True
                supertrend = lower

    trend = "bullish" if trend_up else "bearish"
    direction = "up" if trend_up else "down"
    return SuperTrendResult(value=supertrend, trend=trend, direction=direction)


def compute_adx(candles: List[Candle]) -> Optional[AdxResult]:
    period = 14
    if len(candles) < period * 2:
        return None
    hs = highs(candles)
    ls = lows(candles)
    cs = closes(candles)
    n = len(hs)

    plus_dm: List[float] = []
    minus_dm: List[float] = []
    trs: List[float] = []
    for i in range(1, n):
        h = hs[i]
        h1 = hs[i - 1]
        l = ls[i]
        l1 = ls[i - 1]
        up = h - h1
        down = l1 - l
        plus_dm.append(up if up > down and up > 0.0 else 0.0)
        minus_dm.append(down if down > up and down > 0.0 else 0.0)
        tr = max(h - l, abs(h - cs[i - 1]), abs(l - cs[i - 1]))
        trs.append(tr)

    m = len(trs)
    if m < period:
        return None

    atr = sum(trs[:period]) / period
    s_plus = sum(plus_dm[:period]) / period
    s_minus = sum(minus_dm[:period]) / period

    dx_values: List[float] = []
    pdi_init = (s_plus / atr * 100.0) if atr > 0.0 else 0.0
    ndi_init = (s_minus / atr * 100.0) if atr > 0.0 else 0.0
    dx_init = (
        0.0
        if (pdi_init + ndi_init) == 0.0
        else abs(pdi_init - ndi_init) / (pdi_init + ndi_init) * 100.0
    )
    dx_values.append(dx_init)

    for i in range(period, m):
        atr = (atr * (period - 1) + trs[i]) / period
        s_plus = (s_plus * (period - 1) + plus_dm[i]) / period
        s_minus = (s_minus * (period - 1) + minus_dm[i]) / period
        pdi = (s_plus / atr * 100.0) if atr > 0.0 else 0.0
        ndi = (s_minus / atr * 100.0) if atr > 0.0 else 0.0
        dx = (
            0.0
            if (pdi + ndi) == 0.0
            else abs(pdi - ndi) / (pdi + ndi) * 100.0
        )
        dx_values.append(dx)

    adx = sum(dx_values[:period]) / period
    for i in range(period, len(dx_values)):
        adx = (adx * (period - 1) + dx_values[i]) / period

    pdi = (s_plus / atr * 100.0) if atr > 0.0 else 0.0
    ndi = (s_minus / atr * 100.0) if atr > 0.0 else 0.0

    if adx > 25.0:
        strength = "strong"
    elif adx > 20.0:
        strength = "moderate"
    else:
        strength = "weak"

    return AdxResult(adx=adx, pdi=pdi, ndi=ndi, trend_strength=strength)


def compute_kst(candles: List[Candle]) -> Optional[KstResult]:
    p = closes(candles)
    # Need ROC(30) + SMA window of 15 = 46 minimum data points
    if len(p) < 46:
        return None
    n = len(p)

    def roc_series(per: int) -> List[float]:
        return [(p[i] - p[i - per]) / p[i - per] * 100.0 for i in range(per, n)]

    def sma_last(series: List[float], sma_len: int) -> float:
        start = max(0, len(series) - sma_len)
        s = series[start:]
        return sum(s) / sma_len

    roc10 = roc_series(10)
    roc15 = roc_series(15)
    roc20 = roc_series(20)
    roc30 = roc_series(30)

    rcma1 = sma_last(roc10, 10)
    rcma2 = sma_last(roc15, 10)
    rcma3 = sma_last(roc20, 10)
    rcma4 = sma_last(roc30, 15)

    kst = rcma1 + 2.0 * rcma2 + 3.0 * rcma3 + 4.0 * rcma4
    signal = "bullish" if kst > 0.0 else "bearish"
    return KstResult(kst=kst, signal=signal)


def compute_dema(candles: List[Candle]) -> Optional[DemaResult]:
    period = 14
    p = closes(candles)
    if len(p) < period * 2 + 1:
        return None
    e1 = compute_ema_values(p, period)
    if not e1:
        return None
    e2 = compute_ema_values(e1, period)
    if not e2:
        return None
    dema = 2.0 * e1[-1] - e2[-1]
    return DemaResult(dema=dema)


def compute_aroon(candles: List[Candle]) -> Optional[AroonResult]:
    period = 25
    if len(candles) < period:
        return None
    hs = highs(candles)
    ls = lows(candles)
    n = len(hs)
    hi_idx = n - 1
    lo_idx = n - 1
    for i in range(n - period, n):
        if hs[i] > hs[hi_idx]:
            hi_idx = i
        if ls[i] < ls[lo_idx]:
            lo_idx = i
    bars_since_high = float(n - 1 - hi_idx)
    bars_since_low = float(n - 1 - lo_idx)
    aroon_up = 100.0 * (period - bars_since_high) / period
    aroon_down = 100.0 * (period - bars_since_low) / period
    aroon_osc = aroon_up - aroon_down
    if aroon_up > 70.0 and aroon_down < 30.0:
        signal = "uptrend"
    elif aroon_down > 70.0 and aroon_up < 30.0:
        signal = "downtrend"
    else:
        signal = "ranging"
    return AroonResult(
        aroon_up=aroon_up,
        aroon_down=aroon_down,
        aroon_osc=aroon_osc,
        signal=signal,
    )


def compute_fisher(candles: List[Candle]) -> Optional[FisherResult]:
    period = 10
    if len(candles) < period + 1:
        return None
    hs = highs(candles)
    ls = lows(candles)
    n = len(hs)
    fisher = 0.0
    prev_fisher = 0.0
    for i in range(n - period, n):
        hh = max(hs[i - period:i + 1])
        ll = min(ls[i - period:i + 1])
        mid = (hs[i] + ls[i]) / 2.0
        x = 0.0
        if hh != ll:
            x = ((mid - ll) / (hh - ll) - 0.5) * 2.0
        x = max(-0.999, min(0.999, x))
        prev_fisher = fisher
        fisher = 0.5 * math.log((1.0 + x) / (1.0 - x)) + 0.5 * prev_fisher
    signal = "bullish" if fisher > prev_fisher else "bearish"
    return FisherResult(fisher=fisher, trigger=prev_fisher, signal=signal)


def compute_tsi(candles: List[Candle]) -> Optional[TsiResult]:
    p = closes(candles)
    if len(p) < 50:
        return None
    momentum = [p[i] - p[i - 1] for i in range(1, len(p))]
    abs_mom = [abs(v) for v in momentum]
    ema1 = compute_ema_values(momentum, 25)
    ema2 = compute_ema_values(abs_mom, 25)
    if not ema1 or not ema2:
        return None
    ema3 = compute_ema_values(ema1, 13)
    ema4 = compute_ema_values(ema2, 13)
    if not ema3 or not ema4:
        return None
    if abs(ema4[-1]) < 1e-12:
        tsi = 0.0
    else:
        tsi = 100.0 * ema3[-1] / ema4[-1]
    signal = "bullish" if tsi > 0.0 else "bearish"
    return TsiResult(tsi=tsi, signal=signal)


def compute_kama(candles: List[Candle]) -> Optional[KamaResult]:
    period = 10
    fast = 2.0 / (2.0 + 1.0)
    slow = 2.0 / (30.0 + 1.0)
    p = closes(candles)
    if len(p) < period + 1:
        return None
    kama = p[period - 1]  # Initialize with the first price after warmup
    last_er = 0.0
    for i in range(period, len(p)):
        direction = abs(p[i] - p[i - period])
        # Volatility: sum of abs diffs in window p[i-period..=i]
        volatility = 0.0
        for j in range(i - period, i):
            volatility += abs(p[j + 1] - p[j])
        er = 0.0 if volatility == 0.0 else direction / volatility
        last_er = er
        sc = (er * (fast - slow) + slow) ** 2
        kama = kama + sc * (p[i] - kama)
    return KamaResult(kama=kama, efficiency_ratio=last_er)
