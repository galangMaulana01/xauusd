"""Dynamic Time Warping indicators.
Ported from: src/indicators/dtw.rs
"""
import math
from dataclasses import dataclass, field
from typing import List, Optional

from engine.candle import Candle
from engine.math_utils import closes, mean, lowest, highest


# ─── Result Structs ──────────────────────────────────────────────────────────

@dataclass
class DtwResult:
    distance: float = 0.0
    correlation: float = 0.0
    similar_pattern_found: bool = False
    signal: str = ""
    match_start_idx: int = 0


@dataclass
class MultiScaleDtwResult:
    short_distance: float = 0.0
    short_correlation: float = 0.0
    short_signal: str = ""
    medium_distance: float = 0.0
    medium_correlation: float = 0.0
    medium_signal: str = ""
    long_distance: float = 0.0
    long_correlation: float = 0.0
    long_signal: str = ""
    overall_signal: str = ""


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _normalize(series: List[float]) -> Optional[List[float]]:
    """Min-max normalize a slice to [0, 1]. Returns None when all values are equal."""
    if not series:
        return None
    lo = lowest(series)
    hi = highest(series)
    rng = hi - lo
    if rng == 0.0:
        return [0.5] * len(series)
    return [(v - lo) / rng for v in series]


def _pearson(x: List[float], y: List[float]) -> float:
    """Pearson correlation coefficient between two equal-length slices."""
    n = len(x)
    if n < 2 or n != len(y):
        return 0.0
    mx = mean(x)
    my = mean(y)
    num = 0.0
    dx2 = 0.0
    dy2 = 0.0
    for i in range(n):
        dx = x[i] - mx
        dy = y[i] - my
        num += dx * dy
        dx2 += dx * dx
        dy2 += dy * dy
    denom = math.sqrt(dx2 * dy2)
    if denom == 0.0:
        return 0.0
    return num / denom


def _dtw_distance(x: List[float], y: List[float]) -> float:
    """Core DTW: returns the normalized distance sqrt(dtw[n][m] / (n + m))."""
    n = len(x)
    m = len(y)
    if n == 0 or m == 0:
        return float('inf')

    INF = float('inf')
    prev = [INF] * (m + 1)
    curr = [INF] * (m + 1)
    prev[0] = 0.0

    for i in range(1, n + 1):
        curr[0] = INF
        for j in range(1, m + 1):
            cost = (x[i - 1] - y[j - 1]) ** 2
            curr[j] = cost + min(prev[j], curr[j - 1], prev[j - 1])
        prev, curr = curr, prev

    return math.sqrt(prev[m] / (n + m))


# ─── Public API ──────────────────────────────────────────────────────────────

def compute_dtw(candles: List[Candle]) -> Optional[DtwResult]:
    """Single-scale DTW on the last 100 candles (50 reference + 50 current)."""
    WINDOW = 50
    MIN_CANDLES = WINDOW * 2

    if len(candles) < MIN_CANDLES:
        return None

    all_closes = closes(candles)
    ref_slice = all_closes[len(candles) - MIN_CANDLES:len(candles) - WINDOW]
    cur_slice = all_closes[len(candles) - WINDOW:]

    ref_norm = _normalize(ref_slice)
    cur_norm = _normalize(cur_slice)
    if ref_norm is None or cur_norm is None:
        return None

    distance = _dtw_distance(ref_norm, cur_norm)
    correlation = _pearson(ref_norm, cur_norm)

    similar_pattern_found = distance < 0.15 and correlation > 0.7

    if similar_pattern_found:
        ref_last = ref_slice[-1] if ref_slice else None
        cur_first = cur_slice[0] if cur_slice else None
        if ref_last is None or cur_first is None:
            signal = "neutral"
        elif cur_first > ref_last:
            signal = "bullish"
        elif cur_first < ref_last:
            signal = "bearish"
        else:
            signal = "neutral"
    else:
        signal = "neutral"

    match_start_idx = len(candles) - MIN_CANDLES

    return DtwResult(
        distance=distance,
        correlation=correlation,
        similar_pattern_found=similar_pattern_found,
        signal=signal,
        match_start_idx=match_start_idx,
    )


def compute_multi_scale_dtw(candles: List[Candle]) -> Optional[MultiScaleDtwResult]:
    """Multi-scale DTW: runs the algorithm at window sizes 20, 50, 100."""

    def _run_scale(candles: List[Candle], window: int) -> Optional[DtwResult]:
        min_candles = window * 2
        if len(candles) < min_candles:
            return None
        all_closes = closes(candles)
        ref_slice = all_closes[len(candles) - min_candles:len(candles) - window]
        cur_slice = all_closes[len(candles) - window:]
        ref_norm = _normalize(ref_slice)
        cur_norm = _normalize(cur_slice)
        if ref_norm is None or cur_norm is None:
            return None
        distance = _dtw_distance(ref_norm, cur_norm)
        correlation = _pearson(ref_norm, cur_norm)
        similar_pattern_found = distance < 0.15 and correlation > 0.7
        if similar_pattern_found:
            ref_last = ref_slice[-1] if ref_slice else None
            cur_first = cur_slice[0] if cur_slice else None
            if ref_last is None or cur_first is None:
                signal = "neutral"
            elif cur_first > ref_last:
                signal = "bullish"
            elif cur_first < ref_last:
                signal = "bearish"
            else:
                signal = "neutral"
        else:
            signal = "neutral"
        return DtwResult(
            distance=distance,
            correlation=correlation,
            similar_pattern_found=similar_pattern_found,
            signal=signal,
            match_start_idx=len(candles) - min_candles,
        )

    short = _run_scale(candles, 20)
    medium = _run_scale(candles, 50)
    long_ = _run_scale(candles, 100)

    if short is None:
        return None

    medium_signal = medium.signal if medium is not None else "neutral"
    long_signal = long_.signal if long_ is not None else "neutral"

    bullish = 0
    bearish = 0
    for sig in [short.signal, medium_signal, long_signal]:
        if sig == "bullish":
            bullish += 1
        elif sig == "bearish":
            bearish += 1

    if bullish > bearish:
        overall_signal = "bullish"
    elif bearish > bullish:
        overall_signal = "bearish"
    else:
        overall_signal = "neutral"

    return MultiScaleDtwResult(
        short_distance=short.distance,
        short_correlation=short.correlation,
        short_signal=short.signal,
        medium_distance=medium.distance if medium is not None else 0.0,
        medium_correlation=medium.correlation if medium is not None else 0.0,
        medium_signal=medium_signal,
        long_distance=long_.distance if long_ is not None else 0.0,
        long_correlation=long_.correlation if long_ is not None else 0.0,
        long_signal=long_signal,
        overall_signal=overall_signal,
    )
