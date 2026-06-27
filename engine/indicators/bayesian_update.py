"""Bayesian update indicators.
Ported from: src/indicators/bayesian_update.rs
"""
import math
from dataclasses import dataclass, field
from typing import List, Optional, Callable

from engine.candle import Candle
from engine.math_utils import (
    closes, highs, lows, typical, mean, std_dev,
    compute_ema_values, highest, lowest, clamp,
)


# ─── Result Structs ──────────────────────────────────────────────────────────

@dataclass
class IndicatorAccuracy:
    name: str = ""
    alpha: float = 0.0
    beta: float = 0.0
    expected_value: float = 0.0
    weight: float = 0.0
    total_predictions: int = 0
    correct_predictions: int = 0


@dataclass
class BayesianWeightsResult:
    indicators: List[IndicatorAccuracy] = field(default_factory=list)
    ensemble_accuracy: float = 0.0
    total_predictions: int = 0
    best_indicator: str = ""
    worst_indicator: str = ""


@dataclass
class PredictionConfidenceResult:
    hit_rate: float = 0.0
    recent_hit_rate: float = 0.0
    regime_change_detected: bool = False
    confidence_adjustment: float = 0.0
    recent_window: int = 0
    overall_window: int = 0


@dataclass
class RegimeStateResult:
    regime_type: str = ""
    hurst_value: float = 0.0
    volatility_level: str = ""
    volatility_value: float = 0.0
    weight_multiplier: float = 0.0
    trend_weight_mult: float = 0.0
    mean_revert_weight_mult: float = 0.0
    momentum_weight_mult: float = 0.0


# ─── Indicator Signal Functions ──────────────────────────────────────────────
# Each returns: 1 = bullish, -1 = bearish, 0 = neutral


def _rsi_signal(candles: List[Candle]) -> int:
    period = 14
    prices = closes(candles)
    if len(prices) < period + 1:
        return 0
    gains = 0.0
    losses = 0.0
    for i in range(1, period + 1):
        d = prices[len(prices) - i] - prices[len(prices) - i - 1]
        if d > 0.0:
            gains += d
        else:
            losses -= d
    ag = gains / period
    al = losses / period
    for i in range(period + 1, len(prices)):
        d = prices[len(prices) - i] - prices[len(prices) - i - 1]
        g = d if d > 0.0 else 0.0
        l = -d if d < 0.0 else 0.0
        ag = (ag * (period - 1.0) + g) / period
        al = (al * (period - 1.0) + l) / period
    rs = 100.0 if al == 0.0 else ag / al
    rsi = 100.0 - 100.0 / (1.0 + rs)
    if rsi < 30.0:
        return 1
    elif rsi > 70.0:
        return -1
    return 0


def _macd_signal(candles: List[Candle]) -> int:
    p = closes(candles)
    if len(p) < 35:
        return 0
    e12 = compute_ema_values(p, 12)
    e26 = compute_ema_values(p, 26)
    if not e12 or not e26:
        return 0
    macd_now = e12[-1] - e26[-1]
    macd_vals = [a - b for a, b in zip(e12, e26)]
    sig = compute_ema_values(macd_vals, 9)
    signal_now = macd_now if not sig else sig[-1]
    histogram = macd_now - signal_now
    if len(macd_vals) >= 2 and len(sig) >= 2:
        prev_macd = macd_vals[-2]
        prev_sig = sig[-2]
        prev_hist = prev_macd - prev_sig
    else:
        prev_hist = histogram
    if histogram > 0.0 and prev_hist <= 0.0:
        return 1
    elif histogram < 0.0 and prev_hist >= 0.0:
        return -1
    elif histogram > 0.0:
        return 1
    elif histogram < 0.0:
        return -1
    return 0


def _stochastic_signal(candles: List[Candle]) -> int:
    period = 14
    if len(candles) < period:
        return 0
    hs = highs(candles)
    ls = lows(candles)
    cs = closes(candles)
    n = len(cs)
    hh = highest(hs[n - period:])
    ll = lowest(ls[n - period:])
    k = 50.0 if hh == ll else (cs[-1] - ll) / (hh - ll) * 100.0
    ks: List[float] = []
    for i in range(period + 1, n + 1):
        hh2 = highest(hs[i - period:i])
        ll2 = lowest(ls[i - period:i])
        ks.append(50.0 if hh2 == ll2 else (cs[i - 1] - ll2) / (hh2 - ll2) * 100.0)
    d = k if len(ks) < 3 else sum(ks[-3:]) / 3.0
    if k < 20.0 and k > d:
        return 1
    elif k > 80.0 and k < d:
        return -1
    elif k < 20.0:
        return 1
    elif k > 80.0:
        return -1
    return 0


def _bollinger_signal(candles: List[Candle]) -> int:
    period = 20
    prices = closes(candles)
    if len(prices) < period:
        return 0
    r = prices[len(prices) - period:]
    m = mean(r)
    sd = std_dev(r)
    if sd == 0.0:
        return 0
    upper = m + 2.0 * sd
    lower = m - 2.0 * sd
    last = prices[-1]
    percent_b = (last - lower) / (upper - lower)
    if percent_b < 0.0:
        return 1
    elif percent_b > 1.0:
        return -1
    elif percent_b < 0.2:
        return 1
    elif percent_b > 0.8:
        return -1
    return 0


def _adx_signal(candles: List[Candle]) -> int:
    period = 14
    if len(candles) < period * 2:
        return 0
    hs = highs(candles)
    ls = lows(candles)
    cs = closes(candles)
    n = len(hs)
    plus_dm: List[float] = []
    minus_dm: List[float] = []
    trs: List[float] = []
    for i in range(1, n):
        h, h1 = hs[i], hs[i - 1]
        l, l1 = ls[i], ls[i - 1]
        up = h - h1
        down = l1 - l
        plus_dm.append(up if up > down and up > 0.0 else 0.0)
        minus_dm.append(down if down > up and down > 0.0 else 0.0)
        tr = max(h - l, abs(h - cs[i - 1]), abs(l - cs[i - 1]))
        trs.append(tr)
    m = len(trs)
    if m < period:
        return 0
    atr = sum(trs[:period]) / period
    s_plus = sum(plus_dm[:period]) / period
    s_minus = sum(minus_dm[:period]) / period
    for i in range(period, m):
        atr = (atr * (period - 1.0) + trs[i]) / period
        s_plus = (s_plus * (period - 1.0) + plus_dm[i]) / period
        s_minus = (s_minus * (period - 1.0) + minus_dm[i]) / period
    pdi = s_plus / atr * 100.0 if atr > 0.0 else 0.0
    ndi = s_minus / atr * 100.0 if atr > 0.0 else 0.0
    dx = abs(pdi - ndi) / (pdi + ndi) * 100.0 if (pdi + ndi) != 0.0 else 0.0
    if dx > 20.0 and pdi > ndi:
        return 1
    elif dx > 20.0 and ndi > pdi:
        return -1
    return 0


def _cci_signal(candles: List[Candle]) -> int:
    period = 20
    if len(candles) < period:
        return 0
    tp = typical(candles)
    recent = tp[len(tp) - period:]
    m = mean(recent)
    mad = sum(abs(v - m) for v in recent) / period
    if mad == 0.0:
        cci = 0.0
    else:
        cci = (tp[-1] - m) / (0.015 * mad)
    if cci < -100.0:
        return 1
    elif cci > 100.0:
        return -1
    return 0


# ─── Hurst Exponent (R/S Analysis) ──────────────────────────────────────────

def _compute_hurst_exponent(candles: List[Candle]) -> Optional[float]:
    p = closes(candles)
    log_ret: List[float] = []
    for i in range(len(p) - 1):
        if abs(p[i]) < 1e-15 or p[i + 1] <= 0.0:
            log_ret.append(0.0)
        else:
            log_ret.append(math.log(p[i + 1] / p[i]))
    total = len(log_ret)
    if total < 20:
        return None
    max_n = max(total // 4, 5)
    rs_pairs: List[tuple] = []
    bs = 5
    while bs <= max_n:
        num_sub = total // bs
        if num_sub >= 2:
            rs_sum = 0.0
            cnt = 0
            for b in range(num_sub):
                sub = log_ret[b * bs:(b + 1) * bs]
                if len(sub) < 2:
                    continue
                m = mean(sub)
                dev = [x - m for x in sub]
                cum = []
                acc = 0.0
                for x in dev:
                    acc += x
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
        result = 0.5 if den == 0.0 else num / den
        return max(0.0, min(1.0, result))
    return None


# ─── Volatility Metric ──────────────────────────────────────────────────────

def _compute_normalized_volatility(candles: List[Candle]) -> float:
    if len(candles) < 14:
        return 0.0
    trs: List[float] = []
    for i in range(1, len(candles)):
        h = float(candles[i].high)
        l = float(candles[i].low)
        pc = float(candles[i - 1].close)
        tr = max(h - l, abs(h - pc), abs(l - pc))
        trs.append(tr)
    period = 14
    if len(trs) < period:
        return 0.0
    atr = sum(trs[:period]) / period
    for i in range(period, len(trs)):
        atr = (atr * (period - 1.0) + trs[i]) / period
    last_close = float(candles[-1].close)
    if last_close == 0.0:
        return 0.0
    return atr / last_close * 100.0


# ─── Public API ──────────────────────────────────────────────────────────────

def compute_bayesian_weights(candles: List[Candle]) -> Optional[BayesianWeightsResult]:
    """Compute Bayesian posterior weights for each indicator using a Beta(1,1)
    prior and updating based on historical prediction accuracy over the last
    200 candles.
    """
    window = 200
    if len(candles) < window + 2:
        return None

    eval_candles = candles[:window + 1]

    signal_fns: List[tuple] = [
        ("RSI", _rsi_signal),
        ("MACD", _macd_signal),
        ("Stochastic", _stochastic_signal),
        ("Bollinger", _bollinger_signal),
        ("ADX", _adx_signal),
        ("CCI", _cci_signal),
    ]

    results: List[IndicatorAccuracy] = []

    for name, signal_fn in signal_fns:
        alpha = 1.0
        beta = 1.0
        total = 0
        correct = 0

        for i in range(20, window):
            sl = eval_candles[:i + 1]
            sig = signal_fn(sl)
            if sig == 0:
                continue
            actual_close = float(eval_candles[i + 1].close)
            current_close = float(eval_candles[i].close)
            if actual_close > current_close:
                actual_direction = 1
            elif actual_close < current_close:
                actual_direction = -1
            else:
                actual_direction = 0
            if actual_direction == 0:
                continue
            total += 1
            if sig == actual_direction:
                correct += 1
                alpha += 1.0
            else:
                beta += 1.0

        expected_value = alpha / (alpha + beta)
        results.append(IndicatorAccuracy(
            name=name,
            alpha=alpha,
            beta=beta,
            expected_value=expected_value,
            weight=0.0,
            total_predictions=total,
            correct_predictions=correct,
        ))

    total_ev = sum(r.expected_value for r in results)
    if total_ev == 0.0:
        return None
    for r in results:
        r.weight = r.expected_value / total_ev

    ensemble_accuracy = 0.0
    for r in results:
        acc = r.correct_predictions / r.total_predictions if r.total_predictions > 0 else 0.5
        ensemble_accuracy += r.weight * acc

    total_predictions = sum(r.total_predictions for r in results)

    best = max(results, key=lambda r: r.expected_value)
    worst = min(results, key=lambda r: r.expected_value)

    return BayesianWeightsResult(
        indicators=results,
        ensemble_accuracy=ensemble_accuracy,
        total_predictions=total_predictions,
        best_indicator=best.name,
        worst_indicator=worst.name,
    )


def compute_prediction_confidence(candles: List[Candle]) -> Optional[PredictionConfidenceResult]:
    """Compute prediction confidence metrics by simulating recent prediction
    outcomes and comparing recent vs overall accuracy.
    """
    min_len = 100
    if len(candles) < min_len:
        return None

    window = min(200, len(candles) - 1)
    recent_window = min(20, window // 2)

    signal_fns: List[Callable] = [
        _rsi_signal,
        _macd_signal,
        _stochastic_signal,
        _bollinger_signal,
        _adx_signal,
        _cci_signal,
    ]

    outcomes: List[tuple] = []

    for i in range(20, window):
        sl = candles[:i + 1]
        actual_close = float(candles[i + 1].close)
        current_close = float(candles[i].close)
        if actual_close > current_close:
            actual_direction = 1
        elif actual_close < current_close:
            actual_direction = -1
        else:
            actual_direction = 0
        if actual_direction == 0:
            continue

        bullish_count = 0
        bearish_count = 0
        total_active = 0

        for fn in signal_fns:
            sig = fn(sl)
            if sig != 0:
                total_active += 1
                if sig == 1:
                    bullish_count += 1
                else:
                    bearish_count += 1

        if total_active == 0:
            continue

        if bullish_count > bearish_count:
            ensemble_signal = 1
        elif bearish_count > bullish_count:
            ensemble_signal = -1
        else:
            ensemble_signal = 0
        if ensemble_signal == 0:
            continue

        if bullish_count > bearish_count:
            confidence = bullish_count / total_active
        else:
            confidence = bearish_count / total_active

        correct = ensemble_signal == actual_direction
        outcomes.append((correct, confidence))

    if not outcomes:
        return None

    total = len(outcomes)
    total_correct = sum(1 for c, _ in outcomes if c)
    hit_rate = total_correct / total

    recent_n = min(recent_window, total)
    recent_outcomes = outcomes[total - recent_n:]
    recent_correct = sum(1 for c, _ in recent_outcomes if c)
    recent_hit_rate = recent_correct / recent_n

    conf_correct = sum(conf for c, conf in outcomes if c) / max(total_correct, 1)
    conf_incorrect = sum(conf for c, conf in outcomes if not c) / max(total - total_correct, 1)

    regime_change = recent_hit_rate < hit_rate - 0.1

    if hit_rate > 0.0:
        raw = recent_hit_rate / hit_rate
        confidence_adjustment = clamp(raw, 0.5, 1.5)
    else:
        confidence_adjustment = 1.0

    if conf_incorrect > 0.0:
        calibration_factor = clamp(conf_correct / conf_incorrect, 0.8, 1.2)
    else:
        calibration_factor = 1.0

    return PredictionConfidenceResult(
        hit_rate=hit_rate,
        recent_hit_rate=recent_hit_rate,
        regime_change_detected=regime_change,
        confidence_adjustment=confidence_adjustment * calibration_factor,
        recent_window=recent_n,
        overall_window=total,
    )


def compute_regime_state(candles: List[Candle]) -> Optional[RegimeStateResult]:
    """Classify the current market regime using Hurst exponent and volatility,
    then compute regime-specific weight multipliers for different signal types.
    """
    if len(candles) < 50:
        return None

    hurst = _compute_hurst_exponent(candles) or 0.5
    vol = _compute_normalized_volatility(candles)

    vol_threshold_high = 1.0
    vol_threshold_low = 0.3
    is_high_vol = vol > vol_threshold_high
    is_low_vol = vol < vol_threshold_low
    vol_level = "high" if is_high_vol else ("low" if is_low_vol else "moderate")

    if hurst > 0.55 and not is_high_vol:
        regime_type = "trending_low_vol"
        trend_mult, mr_mult, mom_mult = 1.3, 0.6, 1.2
    elif hurst > 0.55 and is_high_vol:
        regime_type = "trending_high_vol"
        trend_mult, mr_mult, mom_mult = 1.1, 0.5, 1.0
    elif hurst < 0.45 and not is_high_vol:
        regime_type = "mean_reverting_low_vol"
        trend_mult, mr_mult, mom_mult = 0.7, 1.4, 0.8
    elif hurst < 0.45 and is_high_vol:
        regime_type = "mean_reverting_high_vol"
        trend_mult, mr_mult, mom_mult = 0.5, 1.0, 0.5
    else:
        regime_type = "random_walk"
        trend_mult, mr_mult, mom_mult = 1.0, 1.0, 1.0

    product = trend_mult * mr_mult * mom_mult
    overall_mult = product ** (1.0 / 3.0)

    return RegimeStateResult(
        regime_type=regime_type,
        hurst_value=hurst,
        volatility_level=vol_level,
        volatility_value=vol,
        weight_multiplier=overall_mult,
        trend_weight_mult=trend_mult,
        mean_revert_weight_mult=mr_mult,
        momentum_weight_mult=mom_mult,
    )
