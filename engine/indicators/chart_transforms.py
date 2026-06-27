"""Chart transforms: Heikin-Ashi, Renko, Point & Figure, Support/Resistance,
Linear Regression Channel, Ehlers Stochastic RSI.
Replaces: src/indicators/chart_transforms.rs
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from engine.candle import Candle
from engine.math_utils import closes, highs, lows, typical, highest, lowest

# ─── Internal helpers ─────────────────────────────────────────────────────────

def _atr_14(candles: List[Candle]) -> Optional[float]:
    """Internal ATR-14 helper."""
    period = 14
    if len(candles) < period + 1:
        return None
    trs: List[float] = []
    for i in range(1, len(candles)):
        h = float(candles[i].high)
        l = float(candles[i].low)
        pc = float(candles[i - 1].close)
        trs.append(max(h - l, abs(h - pc), abs(l - pc)))
    if len(trs) < period:
        return None
    atr = sum(trs[:period]) / period
    for i in range(period, len(trs)):
        atr = (atr * (period - 1.0) + trs[i]) / period
    return atr


def _rsi_series(candles: List[Candle]) -> List[float]:
    """Full RSI series helper."""
    period = 14
    prices = closes(candles)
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
    # First RSI value
    if al == 0.0:
        rsi_vals.append(100.0)
    else:
        rs = ag / al
        rsi_vals.append(100.0 - 100.0 / (1.0 + rs))
    for i in range(period, len(gains)):
        ag = (ag * (period - 1.0) + gains[i]) / period
        al = (al * (period - 1.0) + losses[i]) / period
        if al == 0.0:
            rsi_vals.append(100.0)
        else:
            rs = ag / al
            rsi_vals.append(100.0 - 100.0 / (1.0 + rs))
    return rsi_vals


# ═══════════════════════════════════════════════════════════════════════════
#  1. Heikin-Ashi Candles
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class HeikinAshiCandle:
    timestamp: int = 0
    open: float = 0.0
    high: float = 0.0
    low: float = 0.0
    close: float = 0.0


@dataclass
class HeikinAshiResult:
    candles: List[HeikinAshiCandle] = field(default_factory=list)
    trend: str = ""
    consecutive_count: int = 0
    strong_trend: bool = False


def compute_heikin_ashi(candles: List[Candle]) -> Optional[HeikinAshiResult]:
    if not candles:
        return None

    ha_candles: List[HeikinAshiCandle] = []

    for i, c in enumerate(candles):
        o = float(c.open)
        h = float(c.high)
        l = float(c.low)
        cl = float(c.close)

        ha_close = (o + h + l + cl) / 4.0

        if i == 0:
            ha_open = (o + cl) / 2.0
        else:
            prev = ha_candles[i - 1]
            ha_open = (prev.open + prev.close) / 2.0

        ha_high = max(h, ha_open, ha_close)
        ha_low = min(l, ha_open, ha_close)

        ha_candles.append(HeikinAshiCandle(
            timestamp=c.timestamp,
            open=ha_open,
            high=ha_high,
            low=ha_low,
            close=ha_close,
        ))

    # Trend detection: count consecutive same-color candles from the end
    n = len(ha_candles)
    if n < 2:
        return HeikinAshiResult(
            candles=ha_candles,
            trend="neutral",
            consecutive_count=0,
            strong_trend=False,
        )

    last_bullish = ha_candles[n - 1].close >= ha_candles[n - 1].open
    consecutive = 1
    for i in range(n - 2, -1, -1):
        bullish = ha_candles[i].close >= ha_candles[i].open
        if bullish == last_bullish:
            consecutive += 1
        else:
            break

    trend = "bullish" if last_bullish else "bearish"

    return HeikinAshiResult(
        candles=ha_candles,
        trend=trend,
        consecutive_count=consecutive,
        strong_trend=consecutive >= 5,
    )


# ═══════════════════════════════════════════════════════════════════════════
#  2. Renko Chart
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class RenkoBrick:
    direction: str = ""
    price: float = 0.0


@dataclass
class RenkoResult:
    bricks: List[RenkoBrick] = field(default_factory=list)
    brick_size: float = 0.0
    last_direction: str = ""
    num_bricks: int = 0
    trend: str = ""


def compute_renko(candles: List[Candle]) -> Optional[RenkoResult]:
    if len(candles) < 15:
        return None

    atr = _atr_14(candles)
    if atr is None:
        return None
    brick_size = atr * 0.5
    if brick_size <= 0.0:
        return None

    prices = closes(candles)
    bricks: List[RenkoBrick] = []

    # Initialize with first price rounded to brick_size
    last_brick = math.floor(prices[0] / brick_size) * brick_size

    for price in prices[1:]:
        while price >= last_brick + brick_size:
            last_brick += brick_size
            bricks.append(RenkoBrick(direction="up", price=last_brick))
        while price <= last_brick - brick_size:
            last_brick -= brick_size
            bricks.append(RenkoBrick(direction="down", price=last_brick))

    last_direction = bricks[-1].direction if bricks else "neutral"

    # Trend based on recent bricks
    recent = min(5, len(bricks))
    if recent == 0:
        return RenkoResult(
            bricks=bricks,
            brick_size=brick_size,
            last_direction="neutral",
            num_bricks=0,
            trend="neutral",
        )

    recent_bricks = bricks[len(bricks) - recent:]
    up_count = sum(1 for b in recent_bricks if b.direction == "up")
    down_count = recent - up_count

    if up_count > down_count + 1:
        trend = "strong_bullish"
    elif up_count > down_count:
        trend = "bullish"
    elif down_count > up_count + 1:
        trend = "strong_bearish"
    elif down_count > up_count:
        trend = "bearish"
    else:
        trend = "neutral"

    return RenkoResult(
        bricks=bricks,
        brick_size=brick_size,
        last_direction=last_direction,
        num_bricks=len(bricks),
        trend=trend,
    )


# ═══════════════════════════════════════════════════════════════════════════
#  3. Point & Figure Chart
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class PnfColumn:
    column_type: str = ""
    boxes: List[float] = field(default_factory=list)


@dataclass
class PointFigureResult:
    columns: List[PnfColumn] = field(default_factory=list)
    current_column_type: str = ""
    boxes_in_current: int = 0
    box_size: float = 0.0
    reversal_boxes: int = 0
    trend: str = ""


def compute_point_figure(candles: List[Candle]) -> Optional[PointFigureResult]:
    if len(candles) < 15:
        return None

    atr = _atr_14(candles)
    if atr is None:
        return None
    box_size = atr * 0.3
    if box_size <= 0.0:
        return None
    reversal = 3  # 3 boxes to reverse

    prices = closes(candles)

    # Initialize: first price determines initial column
    columns: List[PnfColumn] = []
    current_type = "X"  # start as rising
    current_boxes: List[float] = []
    last_top = math.floor(prices[0] / box_size) * box_size
    last_bottom = last_top

    current_boxes.append(last_top)

    for price in prices[1:]:
        rounded = math.floor(price / box_size) * box_size

        if current_type == "X":
            # Rising column
            if rounded >= last_top + box_size:
                # Add boxes upward
                level = last_top + box_size
                while level <= rounded:
                    current_boxes.append(level)
                    level += box_size
                last_top = current_boxes[-1]
            elif rounded <= last_top - box_size * reversal:
                # Reversal to O column
                columns.append(PnfColumn(column_type="X", boxes=list(current_boxes)))
                current_type = "O"
                current_boxes.clear()
                # Fill O boxes from last_top down to current price
                level = last_top - box_size
                last_bottom = rounded
                while level >= last_bottom:
                    current_boxes.append(level)
                    level -= box_size
        else:
            # Falling column
            if rounded <= last_bottom - box_size:
                level = last_bottom - box_size
                while level >= rounded:
                    current_boxes.append(level)
                    level -= box_size
                last_bottom = current_boxes[-1]
            elif rounded >= last_bottom + box_size * reversal:
                # Reversal to X column
                columns.append(PnfColumn(column_type="O", boxes=list(current_boxes)))
                current_type = "X"
                current_boxes.clear()
                level = last_bottom + box_size
                last_top = rounded
                while level <= last_top:
                    current_boxes.append(level)
                    level += box_size

    # Push the current column
    columns.append(PnfColumn(column_type=current_type, boxes=list(current_boxes)))

    boxes_in_current = len(current_boxes)

    # Trend: based on last few columns
    if current_type == "X" and boxes_in_current >= 3:
        trend = "bullish"
    elif current_type == "O" and boxes_in_current >= 3:
        trend = "bearish"
    else:
        trend = "neutral"

    return PointFigureResult(
        columns=columns,
        current_column_type=current_type,
        boxes_in_current=boxes_in_current,
        box_size=box_size,
        reversal_boxes=reversal,
        trend=trend,
    )


# ═══════════════════════════════════════════════════════════════════════════
#  4. Support/Resistance Detection
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class SRLevel:
    price: float = 0.0
    touches: int = 0
    level_type: str = ""
    strength: float = 0.0


@dataclass
class SupportResistanceResult:
    support_levels: List[SRLevel] = field(default_factory=list)
    resistance_levels: List[SRLevel] = field(default_factory=list)


def _find_local_extrema(prices: List[float], window: int) -> List[Tuple[float, bool]]:
    """Returns list of (price, is_high)."""
    extrema: List[Tuple[float, bool]] = []
    n = len(prices)
    if n < 2 * window + 1:
        return extrema
    for i in range(window, n - window):
        slc = prices[i - window: i + window + 1]
        local_high = max(slc)
        local_low = min(slc)
        if prices[i] == local_high:
            extrema.append((prices[i], True))
        elif prices[i] == local_low:
            extrema.append((prices[i], False))
    return extrema


def _cluster_levels(levels: List[Tuple[float, bool]], tolerance_pct: float) -> List[Tuple[float, int, bool]]:
    """Cluster nearby levels and count touches; returns (avg_price, touches, is_resistance)."""
    clusters: List[Tuple[List[float], bool]] = []
    sorted_levels = sorted(levels, key=lambda x: x[0])

    for price, is_high in sorted_levels:
        tol = price * tolerance_pct / 100.0
        merged = False
        for idx, (cluster_prices, cluster_is_high) in enumerate(clusters):
            avg = sum(cluster_prices) / len(cluster_prices)
            if abs(price - avg) <= tol:
                cluster_prices.append(price)
                clusters[idx] = (cluster_prices, cluster_is_high)
                merged = True
                break
        if not merged:
            clusters.append(([price], is_high))

    result: List[Tuple[float, int, bool]] = []
    for cluster_prices, is_high in clusters:
        avg = sum(cluster_prices) / len(cluster_prices)
        result.append((avg, len(cluster_prices), is_high))
    return result


def compute_support_resistance(candles: List[Candle]) -> Optional[SupportResistanceResult]:
    if len(candles) < 11:
        return None

    prices = closes(candles)
    window = 5
    extrema = _find_local_extrema(prices, window)
    if not extrema:
        return None

    clustered = _cluster_levels(extrema, 0.5)

    last_price = prices[-1]

    supports: List[SRLevel] = []
    resistances: List[SRLevel] = []

    for price, touches, is_high in clustered:
        recency_factor = 1.0
        strength = float(touches) * recency_factor

        level = SRLevel(
            price=price,
            touches=touches,
            level_type="resistance" if is_high else "support",
            strength=strength,
        )

        if price < last_price:
            supports.append(level)
        else:
            resistances.append(level)

    # Sort supports descending (closest below), resistances ascending (closest above)
    supports.sort(key=lambda x: x.price, reverse=True)
    resistances.sort(key=lambda x: x.price)

    # Top 3 each
    supports = supports[:3]
    resistances = resistances[:3]

    return SupportResistanceResult(
        support_levels=supports,
        resistance_levels=resistances,
    )


# ═══════════════════════════════════════════════════════════════════════════
#  5. Linear Regression Channel
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class LinearRegressionChannelResult:
    regression_line_current: float = 0.0
    upper_band: float = 0.0
    lower_band: float = 0.0
    r_squared: float = 0.0
    channel_position: float = 0.0
    channel_width_pct: float = 0.0
    slope: float = 0.0
    direction: str = ""


def compute_linear_regression_channel(candles: List[Candle]) -> Optional[LinearRegressionChannelResult]:
    n = len(candles)
    if n < 5:
        return None

    prices = closes(candles)
    nf = float(n)

    # Compute linear regression: y = a + b*x
    x_mean = (nf - 1.0) / 2.0
    y_mean = sum(prices) / nf

    ss_xy = 0.0
    ss_xx = 0.0
    for i, y in enumerate(prices):
        xi = float(i)
        ss_xy += (xi - x_mean) * (y - y_mean)
        ss_xx += (xi - x_mean) ** 2

    slope = ss_xy / ss_xx if ss_xx != 0.0 else 0.0
    intercept = y_mean - slope * x_mean

    # Regression values at each point
    reg_values = [intercept + slope * float(i) for i in range(n)]

    # Residuals and R-squared
    ss_res = 0.0
    ss_tot = 0.0
    for i, y in enumerate(prices):
        ss_res += (y - reg_values[i]) ** 2
        ss_tot += (y - y_mean) ** 2

    r_squared = 1.0 if ss_tot == 0.0 else 1.0 - ss_res / ss_tot

    residual_std = math.sqrt(ss_res / nf)
    upper = reg_values[-1] + 2.0 * residual_std
    lower = reg_values[-1] - 2.0 * residual_std
    current_reg = reg_values[-1]
    last_price = prices[-1]

    channel_width = upper - lower
    channel_position = 0.5 if channel_width == 0.0 else (last_price - lower) / channel_width
    channel_width_pct = 0.0 if current_reg == 0.0 else channel_width / current_reg * 100.0

    if slope > 0.0:
        direction = "bullish"
    elif slope < 0.0:
        direction = "bearish"
    else:
        direction = "flat"

    return LinearRegressionChannelResult(
        regression_line_current=current_reg,
        upper_band=upper,
        lower_band=lower,
        r_squared=r_squared,
        channel_position=channel_position,
        channel_width_pct=channel_width_pct,
        slope=slope,
        direction=direction,
    )


# ═══════════════════════════════════════════════════════════════════════════
#  6. Ehlers Stochastic RSI
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class EhlersStochasticRsiResult:
    smoothed_value: float = 0.0
    raw_rsi: float = 0.0
    cycle_period: float = 0.0
    signal: str = ""


def compute_ehlers_stochastic_rsi(candles: List[Candle]) -> Optional[EhlersStochasticRsiResult]:
    rsi_vals = _rsi_series(candles)
    if len(rsi_vals) < 10:
        return None

    # 1) Ehlers-smooth the RSI: (rsi[i] + 2*rsi[i-1] + 2*rsi[i-2] + rsi[i-3]) / 6
    smooth_rsi: List[float] = []
    for i in range(len(rsi_vals)):
        if i < 3:
            smooth_rsi.append(rsi_vals[i])
        else:
            s = (rsi_vals[i] + 2.0 * rsi_vals[i - 1]
                 + 2.0 * rsi_vals[i - 2] + rsi_vals[i - 3])
            smooth_rsi.append(s / 6.0)

    # 2) Ehlers cycle measurement using homodyne discriminator
    n = len(smooth_rsi)
    min_period = 6
    max_period = min(50, n // 2)

    best_period = 10.0
    best_corr = -1.0

    for period in range(min_period, max_period + 1):
        # Compute autocorrelation at this lag
        sum_prod = 0.0
        sum_sq1 = 0.0
        sum_sq2 = 0.0
        count = 0
        p = n - period
        if p < 2:
            continue
        for i in range(p):
            v1 = smooth_rsi[i]
            v2 = smooth_rsi[i + period]
            sum_prod += v1 * v2
            sum_sq1 += v1 * v1
            sum_sq2 += v2 * v2
            count += 1
        if count == 0:
            continue
        denom = math.sqrt(sum_sq1 * sum_sq2)
        corr = 0.0 if denom == 0.0 else sum_prod / denom
        if corr > best_corr:
            best_corr = corr
            best_period = float(period)

    # 3) Apply Ehlers stochastic-like transformation on smoothed RSI
    cp = int(best_period)
    stochastic_len = min(cp, n)
    recent = smooth_rsi[n - stochastic_len:]
    min_val = min(recent)
    max_val = max(recent)
    last_smooth = smooth_rsi[-1]

    if max_val == min_val:
        stochastic_value = 50.0
    else:
        stochastic_value = (last_smooth - min_val) / (max_val - min_val) * 100.0

    raw_rsi = rsi_vals[-1]

    if stochastic_value > 80.0:
        signal = "overbought"
    elif stochastic_value < 20.0:
        signal = "oversold"
    elif stochastic_value > 50.0:
        signal = "bullish"
    else:
        signal = "bearish"

    return EhlersStochasticRsiResult(
        smoothed_value=stochastic_value,
        raw_rsi=raw_rsi,
        cycle_period=best_period,
        signal=signal,
    )
