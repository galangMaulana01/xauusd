"""Trend momentum indicators (new set).
Ports: src/indicators/trend_momentum_new.rs
"""
import math
from typing import List, Optional
from engine.candle import (
    Candle, StochRsiResult, UltimateOscillatorResult, PpoResult,
    TrixResult, BalanceOfPowerResult, RviResult, SchaffTrendCycleResult,
    ZlemaResult, AlmaResult, T3Result, McginleyDynamicResult,
    ConnorsRsiResult, MassIndexResult,
)
from engine.math_utils import (
    closes, highs, lows, opens, compute_ema_values, sma, highest, lowest,
)


# ─── Internal helpers ────────────────────────────────────────────────────────

def _compute_rsi_values(prices: List[float], period: int) -> List[float]:
    """Return RSI series (one value per bar after the first `period` bars)."""
    if len(prices) < period + 1:
        return []
    gains: List[float] = []
    losses: List[float] = []
    for i in range(1, len(prices)):
        d = prices[i] - prices[i - 1]
        gains.append(d if d > 0.0 else 0.0)
        losses.append(-d if d < 0.0 else 0.0)
    ag = sum(gains[:period]) / period
    al = sum(losses[:period]) / period
    rsi_vals: List[float] = []
    rs = 100.0 if al == 0.0 else ag / al
    rsi_vals.append(100.0 - 100.0 / (1.0 + rs))
    for i in range(period, len(gains)):
        ag = (ag * (period - 1) + gains[i]) / period
        al = (al * (period - 1) + losses[i]) / period
        rs = 100.0 if al == 0.0 else ag / al
        rsi_vals.append(100.0 - 100.0 / (1.0 + rs))
    return rsi_vals


def _sma(data: List[float], period: int) -> List[float]:
    """Simple moving average (Rust-style: starts at index period-1)."""
    if len(data) < period:
        return []
    result: List[float] = []
    for i in range(period - 1, len(data)):
        result.append(sum(data[i + 1 - period:i + 1]) / period)
    return result


def _rolling_min(data: List[float], period: int) -> List[float]:
    if len(data) < period:
        return []
    result: List[float] = []
    for i in range(period - 1, len(data)):
        result.append(lowest(data[i + 1 - period:i + 1]))
    return result


def _rolling_max(data: List[float], period: int) -> List[float]:
    if len(data) < period:
        return []
    result: List[float] = []
    for i in range(period - 1, len(data)):
        result.append(highest(data[i + 1 - period:i + 1]))
    return result


# ─── 1. Stochastic RSI ───────────────────────────────────────────────────────

def compute_stoch_rsi(candles: List[Candle]) -> Optional[StochRsiResult]:
    """Stochastic RSI: applies the Stochastic formula to RSI values.
    StochRSI = (RSI - min(RSI,period)) / (max(RSI,period) - min(RSI,period))
    K = SMA(StochRSI, 3), D = SMA(K, 3)
    """
    period = 14
    prices = closes(candles)
    if len(prices) < period * 2:
        return None
    rsi_vals = _compute_rsi_values(prices, period)
    if len(rsi_vals) < period:
        return None
    # Compute StochRSI over last `period` RSI values
    recent_rsi = rsi_vals[len(rsi_vals) - period:]
    min_rsi = lowest(recent_rsi)
    max_rsi = highest(recent_rsi)
    rng = max_rsi - min_rsi
    if rng < 1e-12:
        stoch_rsi = 50.0
    else:
        stoch_rsi = (rsi_vals[-1] - min_rsi) / rng * 100.0
    # Build StochRSI series for SMA(K) and SMA(D)
    stoch_rsi_series: List[float] = []
    for i in range(period - 1, len(rsi_vals)):
        window = rsi_vals[i + 1 - period:i + 1]
        lo = lowest(window)
        hi = highest(window)
        r = hi - lo
        if r < 1e-12:
            stoch_rsi_series.append(50.0)
        else:
            stoch_rsi_series.append((rsi_vals[i] - lo) / r * 100.0)
    k_series = _sma(stoch_rsi_series, 3)
    d_series = _sma(k_series, 3)
    k = k_series[-1] if k_series else stoch_rsi
    d = d_series[-1] if d_series else k
    if k > 80.0:
        signal = "overbought"
    elif k < 20.0:
        signal = "oversold"
    else:
        signal = "neutral"
    return StochRsiResult(stoch_rsi=stoch_rsi, k=k, d=d, signal=signal)


# ─── 2. Ultimate Oscillator ──────────────────────────────────────────────────

def compute_ultimate_oscillator(candles: List[Candle]) -> Optional[UltimateOscillatorResult]:
    """Ultimate Oscillator (Larry Williams):
    BP = Close - min(Low, PrevClose), TR = max(High, PrevClose) - min(Low, PrevClose)
    Avg7/14/28 = sum(BP,n)/sum(TR,n)
    UO = 100 * (4*Avg7 + 2*Avg14 + Avg28) / 7
    """
    if len(candles) < 29:
        return None
    cs = closes(candles)
    hs = highs(candles)
    ls = lows(candles)
    n = len(cs)
    # Build BP and TR series (starting from index 1)
    bp: List[float] = []
    tr: List[float] = []
    for i in range(1, n):
        prev_close = cs[i - 1]
        true_low = min(ls[i], prev_close)
        true_high = max(hs[i], prev_close)
        bp.append(cs[i] - true_low)
        tr.append(true_high - true_low)
    m = len(bp)
    if m < 28:
        return None
    bp7 = sum(bp[m - 7:])
    tr7 = sum(tr[m - 7:])
    bp14 = sum(bp[m - 14:])
    tr14 = sum(tr[m - 14:])
    bp28 = sum(bp[m - 28:])
    tr28 = sum(tr[m - 28:])
    avg7 = 0.0 if tr7 < 1e-12 else bp7 / tr7
    avg14 = 0.0 if tr14 < 1e-12 else bp14 / tr14
    avg28 = 0.0 if tr28 < 1e-12 else bp28 / tr28
    uo = 100.0 * (4.0 * avg7 + 2.0 * avg14 + avg28) / 7.0
    if uo > 70.0:
        signal = "overbought"
    elif uo < 30.0:
        signal = "oversold"
    else:
        signal = "neutral"
    return UltimateOscillatorResult(uo=uo, signal=signal)


# ─── 3. Percentage Price Oscillator (PPO) ────────────────────────────────────

def compute_ppo(candles: List[Candle]) -> Optional[PpoResult]:
    """PPO = (EMA12 - EMA26) / EMA26 * 100
    Signal = EMA9(PPO line series)
    Histogram = PPO - Signal
    """
    prices = closes(candles)
    if len(prices) < 35:
        return None
    ema12 = compute_ema_values(prices, 12)
    ema26 = compute_ema_values(prices, 26)
    if not ema12 or not ema26:
        return None
    # ema12 starts at index 11, ema26 starts at index 25
    offset = 25 - 11  # ema12 is `offset` elements ahead
    length = len(ema26)
    if length == 0:
        return None
    ppo_line: List[float] = []
    for i in range(length):
        e12_val = ema12[offset + i]
        e26_val = ema26[i]
        if abs(e26_val) < 1e-12:
            ppo_line.append(0.0)
        else:
            ppo_line.append((e12_val - e26_val) / e26_val * 100.0)
    if not ppo_line:
        return None
    ppo = ppo_line[-1]
    signal_series = compute_ema_values(ppo_line, 9)
    signal_line = signal_series[-1] if signal_series else ppo
    histogram = ppo - signal_line
    if ppo > signal_line:
        signal = "bullish"
    elif ppo < signal_line:
        signal = "bearish"
    else:
        signal = "neutral"
    return PpoResult(ppo=ppo, signal_line=signal_line, histogram=histogram, signal=signal)


# ─── 4. TRIX ─────────────────────────────────────────────────────────────────

def compute_trix(candles: List[Candle]) -> Optional[TrixResult]:
    """TRIX: Triple exponential smoothed rate of change.
    EMA1 = EMA(Close, 15), EMA2 = EMA(EMA1, 15), EMA3 = EMA(EMA2, 15)
    TRIX = (EMA3[i] - EMA3[i-1]) / EMA3[i-1] * 100
    """
    period = 15
    prices = closes(candles)
    if len(prices) < period * 3:
        return None
    ema1 = compute_ema_values(prices, period)
    if len(ema1) < period:
        return None
    ema2 = compute_ema_values(ema1, period)
    if len(ema2) < period:
        return None
    ema3 = compute_ema_values(ema2, period)
    if len(ema3) < 2:
        return None
    n = len(ema3)
    if abs(ema3[n - 2]) < 1e-12:
        trix = 0.0
    else:
        trix = (ema3[n - 1] - ema3[n - 2]) / ema3[n - 2] * 100.0
    if trix > 0.0:
        signal = "bullish"
    elif trix < 0.0:
        signal = "bearish"
    else:
        signal = "neutral"
    return TrixResult(trix=trix, signal=signal)


# ─── 5. Balance of Power ─────────────────────────────────────────────────────

def compute_balance_of_power(candles: List[Candle]) -> Optional[BalanceOfPowerResult]:
    """BOP = (Close - Open) / (High - Low), smoothed with SMA(14)."""
    period = 14
    if len(candles) < period:
        return None
    cs = closes(candles)
    os_ = opens(candles)
    hs = highs(candles)
    ls = lows(candles)
    n = len(cs)
    bop_vals: List[float] = []
    for i in range(n):
        rng = hs[i] - ls[i]
        if abs(rng) < 1e-12:
            bop_vals.append(0.0)
        else:
            bop_vals.append((cs[i] - os_[i]) / rng)
    if len(bop_vals) < period:
        return None
    smoothed = sum(bop_vals[n - period:]) / period
    bop = bop_vals[-1]
    if smoothed > 0.25:
        signal = "strong_bullish"
    elif smoothed > 0.0:
        signal = "bullish"
    elif smoothed < -0.25:
        signal = "strong_bearish"
    elif smoothed < 0.0:
        signal = "bearish"
    else:
        signal = "neutral"
    return BalanceOfPowerResult(bop=bop, smoothed=smoothed, signal=signal)


# ─── 6. Relative Vigor Index (RVI) ──────────────────────────────────────────

def compute_rvi(candles: List[Candle]) -> Optional[RviResult]:
    """RVI: Measures conviction of a recent price move.
    NUM = weighted average of (C-O) over 4 bars, averaged over 10 periods
    DEN = weighted average of (H-L) over 4 bars, averaged over 10 periods
    RVI = SMA(NUM,10) / SMA(DEN,10)
    Signal = (RVI + 2*RVI1 + 2*RVI2 + RVI3) / 6
    """
    period = 10
    if len(candles) < period + 3:
        return None
    cs = closes(candles)
    os_ = opens(candles)
    hs = highs(candles)
    ls = lows(candles)
    n = len(cs)
    # Compute NUM and DEN for each bar using weighted average of 4 bars
    num_vals: List[float] = []
    den_vals: List[float] = []
    for i in range(3, n):
        co0 = cs[i] - os_[i]
        co1 = cs[i - 1] - os_[i - 1]
        co2 = cs[i - 2] - os_[i - 2]
        co3 = cs[i - 3] - os_[i - 3]
        num_vals.append((co0 + 2.0 * co1 + 2.0 * co2 + co3) / 6.0)

        hl0 = hs[i] - ls[i]
        hl1 = hs[i - 1] - ls[i - 1]
        hl2 = hs[i - 2] - ls[i - 2]
        hl3 = hs[i - 3] - ls[i - 3]
        den_vals.append((hl0 + 2.0 * hl1 + 2.0 * hl2 + hl3) / 6.0)
    if len(num_vals) < period:
        return None
    num_sma = _sma(num_vals, period)
    den_sma = _sma(den_vals, period)
    if not num_sma or not den_sma:
        return None
    m = len(num_sma)
    # Build RVI series
    rvi_series: List[float] = []
    for i in range(m):
        if abs(den_sma[i]) < 1e-12:
            rvi_series.append(0.0)
        else:
            rvi_series.append(num_sma[i] / den_sma[i])
    if not rvi_series:
        return None
    rvi = rvi_series[-1]
    # Signal = weighted avg of last 4 RVI values
    s = len(rvi_series)
    if s >= 4:
        signal_line = (rvi_series[s - 1]
                       + 2.0 * rvi_series[s - 2]
                       + 2.0 * rvi_series[s - 3]
                       + rvi_series[s - 4]) / 6.0
    else:
        signal_line = rvi
    if rvi > signal_line:
        signal = "bullish"
    elif rvi < signal_line:
        signal = "bearish"
    else:
        signal = "neutral"
    return RviResult(rvi=rvi, signal_line=signal_line, signal=signal)


# ─── 7. Schaff Trend Cycle ───────────────────────────────────────────────────

def compute_schaff_trend_cycle(candles: List[Candle]) -> Optional[SchaffTrendCycleResult]:
    """STC: MACD-based with double-smoothed stochastic.
    MACD = EMA12 - EMA26
    Stochastic of MACD, then double-smooth with EMA3.
    """
    prices = closes(candles)
    if len(prices) < 35:
        return None
    ema12 = compute_ema_values(prices, 12)
    ema26 = compute_ema_values(prices, 26)
    if not ema12 or not ema26:
        return None
    offset = 25 - 11
    length = len(ema26)
    if length < 10:
        return None
    macd_line: List[float] = []
    for i in range(length):
        macd_line.append(ema12[offset + i] - ema26[i])
    # First stochastic application on MACD
    stoch_period = 10
    if len(macd_line) < stoch_period:
        return None
    stoch1: List[float] = []
    for i in range(stoch_period - 1, len(macd_line)):
        window = macd_line[i + 1 - stoch_period:i + 1]
        lo = lowest(window)
        hi = highest(window)
        rng = hi - lo
        if abs(rng) < 1e-12:
            stoch1.append(50.0)
        else:
            stoch1.append((macd_line[i] - lo) / rng * 100.0)
    if not stoch1:
        return None
    # Double smooth with EMA3
    ema_st1 = compute_ema_values(stoch1, 3)
    if not ema_st1:
        return None
    ema_st2 = compute_ema_values(ema_st1, 3)
    if not ema_st2:
        return None
    # Second stochastic application on double-smoothed series
    stc_raw = ema_st2[-1]
    if len(ema_st2) >= stoch_period:
        window = ema_st2[len(ema_st2) - stoch_period:]
        lo = lowest(window)
        hi = highest(window)
        rng = hi - lo
        if abs(rng) < 1e-12:
            stc = 50.0
        else:
            stc = (stc_raw - lo) / rng * 100.0
    else:
        stc = stc_raw
    if stc > 80.0:
        signal = "overbought"
    elif stc < 20.0:
        signal = "oversold"
    else:
        signal = "neutral"
    return SchaffTrendCycleResult(stc=stc, signal=signal)


# ─── 8. ZLEMA - Zero Lag EMA ────────────────────────────────────────────────

def compute_zlema(candles: List[Candle]) -> Optional[ZlemaResult]:
    """ZLEMA: lag = (period-1)/2; ZLEMA = EMA(2*Close - Close[lag], period)."""
    period = 21
    lag = (period - 1) // 2
    prices = closes(candles)
    if len(prices) < period + lag:
        return None
    # Build adjusted series: 2*Close[i] - Close[i-lag]
    adjusted: List[float] = []
    for i in range(lag, len(prices)):
        adjusted.append(2.0 * prices[i] - prices[i - lag])
    if len(adjusted) < period:
        return None
    zlema_vals = compute_ema_values(adjusted, period)
    if not zlema_vals:
        return None
    zlema = zlema_vals[-1]
    price = prices[-1]
    if price > zlema:
        signal = "bullish"
    elif price < zlema:
        signal = "bearish"
    else:
        signal = "neutral"
    return ZlemaResult(zlema=zlema, signal=signal)


# ─── 9. ALMA - Arnaud Legoux Moving Average ──────────────────────────────────

def compute_alma(candles: List[Candle]) -> Optional[AlmaResult]:
    """ALMA: Gaussian-weighted moving average.
    w[i] = exp(-((i-m)^2) / (2*s^2))
    m = offset*(window-1), s = window/sigma
    """
    window = 20
    offset = 0.85
    sigma = 6.0
    prices = closes(candles)
    if len(prices) < window:
        return None
    m = offset * (window - 1.0)
    s = window / sigma
    s2 = s * s
    recent = prices[len(prices) - window:]
    # Pre-compute weights
    weights: List[float] = []
    for i in range(window):
        diff = i - m
        weights.append(math.exp(-diff * diff / (2.0 * s2)))
    w_sum = sum(weights)
    if abs(w_sum) < 1e-15:
        return None
    alma = sum(w * p for w, p in zip(weights, recent)) / w_sum
    price = prices[-1]
    if price > alma:
        signal = "bullish"
    elif price < alma:
        signal = "bearish"
    else:
        signal = "neutral"
    return AlmaResult(alma=alma, signal=signal)


# ─── 10. T3 Moving Average ───────────────────────────────────────────────────

def compute_t3(candles: List[Candle]) -> Optional[T3Result]:
    """T3: Triple-smoothed EMA with volume factor v=0.7.
    Uses 6-term polynomial of nested EMAs (Tillson method).
    """
    period = 5
    v = 0.7
    prices = closes(candles)
    if len(prices) < period * 6:
        return None
    e1 = compute_ema_values(prices, period)
    if len(e1) < period * 5:
        return None
    e2 = compute_ema_values(e1, period)
    if len(e2) < period * 4:
        return None
    e3 = compute_ema_values(e2, period)
    if len(e3) < period * 3:
        return None
    e4 = compute_ema_values(e3, period)
    if len(e4) < period * 2:
        return None
    e5 = compute_ema_values(e4, period)
    if len(e5) < period:
        return None
    e6 = compute_ema_values(e5, period)
    if not e6:
        return None
    # T3 coefficients
    v2 = v * v
    v3 = v2 * v
    c1 = -v3
    c2 = 3.0 * v2 + 3.0 * v3
    c3 = -6.0 * v2 - 3.0 * v - 3.0 * v3
    c4 = 1.0 + 3.0 * v + v3 + 3.0 * v2
    idx6 = len(e6) - 1
    idx5 = len(e5) - 1
    idx4 = len(e4) - 1
    idx3 = len(e3) - 1
    t3_final = c1 * e6[idx6] + c2 * e5[idx5] + c3 * e4[idx4] + c4 * e3[idx3]
    price = prices[-1]
    if price > t3_final:
        signal = "bullish"
    elif price < t3_final:
        signal = "bearish"
    else:
        signal = "neutral"
    return T3Result(t3=t3_final, signal=signal)


# ─── 11. McGinley Dynamic ────────────────────────────────────────────────────

def compute_mcginley_dynamic(candles: List[Candle]) -> Optional[McginleyDynamicResult]:
    """MD = MD_prev + (Price - MD_prev) / (N * (Price/MD_prev)^4)"""
    n_period = 14
    prices = closes(candles)
    if len(prices) < n_period:
        return None
    # Initialize with SMA of first n_period values
    md = sum(prices[:n_period]) / n_period
    for i in range(n_period, len(prices)):
        p = prices[i]
        if abs(md) < 1e-12:
            md = p
        else:
            ratio = p / md
            ratio4 = ratio ** 4
            denom = n_period * ratio4
            if abs(denom) < 1e-12:
                md = p
            else:
                md += (p - md) / denom
    price = prices[-1]
    if price > md:
        signal = "bullish"
    elif price < md:
        signal = "bearish"
    else:
        signal = "neutral"
    return McginleyDynamicResult(mcginley=md, signal=signal)


# ─── 12. Connors RSI ─────────────────────────────────────────────────────────

def compute_connors_rsi(candles: List[Candle]) -> Optional[ConnorsRsiResult]:
    """CRSI = (RSI(close,3) + RSI(streak,2) + ROC_rank(percentChange,100)) / 3
    streak = consecutive up/down days count
    ROC_rank = percentile rank of 1-period % change over lookback
    """
    prices = closes(candles)
    if len(prices) < 110:
        return None
    # 1. RSI of close prices with period 3
    rsi_close_vals = _compute_rsi_values(prices, 3)
    if not rsi_close_vals:
        return None
    rsi_close = rsi_close_vals[-1]
    # 2. Compute streaks
    streaks: List[float] = []
    current_streak = 0.0
    for i in range(1, len(prices)):
        if prices[i] > prices[i - 1]:
            if current_streak >= 0.0:
                current_streak += 1.0
            else:
                current_streak = 1.0
        elif prices[i] < prices[i - 1]:
            if current_streak <= 0.0:
                current_streak -= 1.0
            else:
                current_streak = -1.0
        else:
            current_streak = 0.0
        streaks.append(current_streak)
    rsi_streak_vals = _compute_rsi_values(streaks, 2)
    rsi_streak = rsi_streak_vals[-1] if rsi_streak_vals else 50.0
    # 3. ROC rank (percentile rank of 1-period % change)
    pct_changes: List[float] = []
    for i in range(1, len(prices)):
        if abs(prices[i - 1]) < 1e-12:
            pct_changes.append(0.0)
        else:
            pct_changes.append((prices[i] - prices[i - 1]) / prices[i - 1] * 100.0)
    lookback = 100
    if len(pct_changes) < lookback:
        return None
    current_pct = pct_changes[-1]
    recent = pct_changes[len(pct_changes) - lookback:]
    rank_count = sum(1 for v in recent if v < current_pct)
    roc_rank = rank_count / lookback * 100.0
    crsi = (rsi_close + rsi_streak + roc_rank) / 3.0
    if crsi > 80.0:
        signal = "overbought"
    elif crsi < 20.0:
        signal = "oversold"
    else:
        signal = "neutral"
    return ConnorsRsiResult(
        crsi=crsi, rsi_close=rsi_close, rsi_streak=rsi_streak,
        roc_rank=roc_rank, signal=signal,
    )


# ─── 13. Mass Index ──────────────────────────────────────────────────────────

def compute_mass_index(candles: List[Candle]) -> Optional[MassIndexResult]:
    """Mass Index: Detects trend reversals via range expansion.
    SingleEMA = EMA(High-Low, 9)
    DoubleEMA = EMA(SingleEMA, 9)
    Ratio = SingleEMA / DoubleEMA
    MassIndex = sum(Ratio, 25)
    """
    hs = highs(candles)
    ls = lows(candles)
    n = len(hs)
    if n < 43:
        # Need at least 9 + 9 + 25 = 43 for full computation
        return None
    # High-Low range
    rng = [h - l for h, l in zip(hs, ls)]
    # Single EMA of range
    single_ema = compute_ema_values(rng, 9)
    if len(single_ema) < 25:
        return None
    # Double EMA of single EMA
    double_ema = compute_ema_values(single_ema, 9)
    if len(double_ema) < 25:
        return None
    # Align: single_ema starts at index 8, double_ema starts at index 16
    # So double_ema[j] corresponds to single_ema[j + 8]
    offset = 8
    length = len(double_ema)
    ratio: List[float] = []
    for i in range(length):
        se = single_ema[offset + i]
        de = double_ema[i]
        if abs(de) < 1e-12:
            ratio.append(1.0)
        else:
            ratio.append(se / de)
    if len(ratio) < 25:
        return None
    # Mass Index = sum of last 25 ratios
    mass_index = sum(ratio[len(ratio) - 25:])
    # Also check previous window for reversal signal
    if len(ratio) >= 26:
        prev_mass_index = sum(ratio[len(ratio) - 26:len(ratio) - 1])
    else:
        prev_mass_index = mass_index
    reversal = prev_mass_index > 27.0 and mass_index < 26.5
    if reversal:
        signal = "reversal_signal"
    elif mass_index > 27.0:
        signal = "high_expansion"
    else:
        signal = "normal"
    return MassIndexResult(mass_index=mass_index, reversal=reversal, signal=signal)
