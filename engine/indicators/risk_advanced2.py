"""Risk Advanced 2 indicators.
Replaces: src/indicators/risk_advanced2.rs
"""
import math
from dataclasses import dataclass
from typing import List, Optional

from engine.candle import Candle
from engine.math_utils import closes, highs, lows, mean


# ─── Result Structs ──────────────────────────────────────────────────────────

@dataclass
class MaxAdverseExcursionResult:
    mae_pct: float = 0.0
    worst_case_direction: str = ""

@dataclass
class MaxFavorableExcursionResult:
    mfe_pct: float = 0.0
    efficiency_ratio: float = 0.0

@dataclass
class OmegaThresholdResult:
    omega_neg1: float = 0.0
    omega_0: float = 0.0
    omega_half: float = 0.0
    omega_1: float = 0.0

@dataclass
class GainToPainResult:
    gpr: float = 0.0

@dataclass
class TailRatioResult:
    tail_ratio: float = 0.0

@dataclass
class ProfitFactorResult:
    profit_factor: float = 0.0

@dataclass
class CalmarRatioResult:
    calmar_ratio: float = 0.0

@dataclass
class SterlingRatioResult:
    sterling_ratio: float = 0.0


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _compute_returns(candles: List[Candle]) -> List[float]:
    c = closes(candles)
    if len(c) < 2:
        return []
    return [(c[i+1] - c[i]) / c[i] for i in range(len(c)-1) if c[i] != 0.0]


def _percentile(sorted_data: List[float], p: float) -> float:
    if not sorted_data:
        return 0.0
    idx = p * (len(sorted_data) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return sorted_data[lo]
    return sorted_data[lo] + (sorted_data[hi] - sorted_data[lo]) * (idx - lo)


def _max_drawdown_from_prices(prices: List[float]) -> float:
    if not prices:
        return 0.0
    peak = prices[0]
    max_dd = 0.0
    for price in prices[1:]:
        if price > peak:
            peak = price
        dd = (peak - price) / peak if peak > 0.0 else 0.0
        if dd > max_dd:
            max_dd = dd
    return max_dd


def _all_drawdown_periods(prices: List[float]) -> List[float]:
    if not prices:
        return []
    drawdowns = []
    peak = prices[0]
    in_drawdown = False
    current_dd = 0.0
    for price in prices[1:]:
        if price > peak:
            if in_drawdown:
                drawdowns.append(current_dd)
                in_drawdown = False
                current_dd = 0.0
            peak = price
        else:
            dd = (peak - price) / peak if peak > 0.0 else 0.0
            if dd > 0.0:
                in_drawdown = True
                current_dd = dd
    if in_drawdown and current_dd > 0.0:
        drawdowns.append(current_dd)
    return drawdowns


# ─── Indicators ──────────────────────────────────────────────────────────────

def maximum_adverse_excursion(candles: List[Candle]) -> Optional[MaxAdverseExcursionResult]:
    if len(candles) < 2:
        return None
    window = candles[-20:] if len(candles) > 20 else candles
    entry_price = float(window[0].close)
    if entry_price == 0.0:
        return None
    lowest = min(float(c.low) for c in window)
    mae = entry_price - lowest
    mae_pct = (mae / entry_price) * 100.0
    exit_price = float(window[-1].close)
    direction = "adverse_long" if exit_price < entry_price else "favorable_long"
    return MaxAdverseExcursionResult(mae_pct=mae_pct, worst_case_direction=direction)


def maximum_favorable_excursion(candles: List[Candle]) -> Optional[MaxFavorableExcursionResult]:
    if len(candles) < 2:
        return None
    window = candles[-20:] if len(candles) > 20 else candles
    entry_price = float(window[0].close)
    if entry_price == 0.0:
        return None
    highest = max(float(c.high) for c in window)
    mfe = highest - entry_price
    mfe_pct = (mfe / entry_price) * 100.0
    exit_price = float(window[-1].close)
    actual_profit = exit_price - entry_price
    efficiency_ratio = actual_profit / mfe if mfe > 0 else 0.0
    return MaxFavorableExcursionResult(mfe_pct=mfe_pct, efficiency_ratio=efficiency_ratio)


def omega_ratio_thresholds(candles: List[Candle]) -> Optional[OmegaThresholdResult]:
    rets = _compute_returns(candles)
    if not rets:
        return None
    thresholds = [-0.01, 0.0, 0.005, 0.01]
    def compute_omega(threshold):
        gains = sum(max(r - threshold, 0) for r in rets)
        losses = sum(abs(r - threshold) for r in rets if r - threshold < 0)
        if losses == 0:
            return 9999.0 if gains > 0 else 1.0
        result = gains / losses
        # Cap infinity for JSON serialization
        return min(result, 9999.0) if math.isfinite(result) else 9999.0
    return OmegaThresholdResult(
        omega_neg1=compute_omega(thresholds[0]),
        omega_0=compute_omega(thresholds[1]),
        omega_half=compute_omega(thresholds[2]),
        omega_1=compute_omega(thresholds[3]),
    )


def gain_to_pain_ratio(candles: List[Candle]) -> Optional[GainToPainResult]:
    rets = _compute_returns(candles)
    if not rets:
        return None
    sum_returns = sum(rets)
    sum_abs_negative = sum(abs(r) for r in rets if r < 0)
    if sum_abs_negative == 0:
        return GainToPainResult(gpr=9999.0 if sum_returns > 0 else 0.0)
    return GainToPainResult(gpr=sum_returns / sum_abs_negative)


def tail_ratio(candles: List[Candle]) -> Optional[TailRatioResult]:
    rets = sorted(_compute_returns(candles))
    if len(rets) < 10:
        return None
    p95 = _percentile(rets, 0.95)
    p5 = _percentile(rets, 0.05)
    abs_p5 = abs(p5)
    if abs_p5 == 0:
        return TailRatioResult(tail_ratio=9999.0 if p95 > 0 else 0.0)
    return TailRatioResult(tail_ratio=p95 / abs_p5)


def profit_factor(candles: List[Candle]) -> Optional[ProfitFactorResult]:
    rets = _compute_returns(candles)
    if not rets:
        return None
    sum_positive = sum(r for r in rets if r > 0)
    sum_negative = abs(sum(r for r in rets if r < 0))
    if sum_negative == 0:
        return ProfitFactorResult(profit_factor=9999.0 if sum_positive > 0 else 0.0)
    return ProfitFactorResult(profit_factor=sum_positive / sum_negative)


def calmar_ratio(candles: List[Candle]) -> Optional[CalmarRatioResult]:
    rets = _compute_returns(candles)
    if len(rets) < 2:
        return None
    mr = mean(rets)
    annualized_return = mr * 252.0
    prices = closes(candles)
    max_dd = _max_drawdown_from_prices(prices)
    if max_dd == 0:
        return CalmarRatioResult(calmar_ratio=9999.0 if annualized_return > 0 else 0.0)
    return CalmarRatioResult(calmar_ratio=annualized_return / max_dd)


def sterling_ratio(candles: List[Candle]) -> Optional[SterlingRatioResult]:
    rets = _compute_returns(candles)
    if len(rets) < 2:
        return None
    mr = mean(rets)
    annualized_return = mr * 252.0
    prices = closes(candles)
    drawdowns = _all_drawdown_periods(prices)
    if not drawdowns:
        return SterlingRatioResult(sterling_ratio=9999.0 if annualized_return > 0 else 0.0)
    avg_dd = mean(drawdowns)
    denominator = avg_dd + 0.10
    if denominator == 0:
        return SterlingRatioResult(sterling_ratio=9999.0 if annualized_return > 0 else 0.0)
    return SterlingRatioResult(sterling_ratio=annualized_return / denominator)
