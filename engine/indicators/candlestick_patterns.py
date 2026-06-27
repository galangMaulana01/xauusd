"""Candlestick pattern detection.
Replaces: src/indicators/candlestick_patterns.rs
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from engine.candle import Candle

# ─── Signal & Direction Enums ─────────────────────────────────────────────────

PATTERN_SIGNAL_BULLISH = "Bullish"
PATTERN_SIGNAL_BEARISH = "Bearish"
PATTERN_SIGNAL_NEUTRAL = "Neutral"


# ─── Individual Pattern Results ────────────────────────────────────────────────

@dataclass
class DojiResult:
    detected: bool = False
    variant: str = "none"  # "standard", "long_legged", "dragonfly", "gravestone", "none"
    signal: str = PATTERN_SIGNAL_NEUTRAL
    strength: float = 0.0


@dataclass
class HammerResult:
    detected: bool = False
    signal: str = PATTERN_SIGNAL_NEUTRAL
    strength: float = 0.0


@dataclass
class InvertedHammerResult:
    detected: bool = False
    signal: str = PATTERN_SIGNAL_NEUTRAL
    strength: float = 0.0


@dataclass
class EngulfingResult:
    detected: bool = False
    direction: str = "none"  # "bullish", "bearish", "none"
    signal: str = PATTERN_SIGNAL_NEUTRAL
    strength: float = 0.0


@dataclass
class MorningStarResult:
    detected: bool = False
    signal: str = PATTERN_SIGNAL_NEUTRAL
    strength: float = 0.0


@dataclass
class EveningStarResult:
    detected: bool = False
    signal: str = PATTERN_SIGNAL_NEUTRAL
    strength: float = 0.0


@dataclass
class ThreeWhiteSoldiersResult:
    detected: bool = False
    signal: str = PATTERN_SIGNAL_NEUTRAL
    strength: float = 0.0


@dataclass
class ThreeBlackCrowsResult:
    detected: bool = False
    signal: str = PATTERN_SIGNAL_NEUTRAL
    strength: float = 0.0


@dataclass
class PiercingLineResult:
    detected: bool = False
    signal: str = PATTERN_SIGNAL_NEUTRAL
    strength: float = 0.0


@dataclass
class DarkCloudCoverResult:
    detected: bool = False
    signal: str = PATTERN_SIGNAL_NEUTRAL
    strength: float = 0.0


@dataclass
class HangingManResult:
    detected: bool = False
    signal: str = PATTERN_SIGNAL_NEUTRAL
    strength: float = 0.0


@dataclass
class ShootingStarResult:
    detected: bool = False
    signal: str = PATTERN_SIGNAL_NEUTRAL
    strength: float = 0.0


@dataclass
class SpinningTopResult:
    detected: bool = False
    signal: str = PATTERN_SIGNAL_NEUTRAL
    strength: float = 0.0


@dataclass
class MarubozuResult:
    detected: bool = False
    variant: str = "none"  # "bullish", "bearish", "none"
    signal: str = PATTERN_SIGNAL_NEUTRAL
    strength: float = 0.0


# ─── Aggregated Candlestick Result ────────────────────────────────────────────

@dataclass
class CandlestickResult:
    doji: DojiResult = field(default_factory=DojiResult)
    hammer: HammerResult = field(default_factory=HammerResult)
    inverted_hammer: InvertedHammerResult = field(default_factory=InvertedHammerResult)
    engulfing: EngulfingResult = field(default_factory=EngulfingResult)
    morning_star: MorningStarResult = field(default_factory=MorningStarResult)
    evening_star: EveningStarResult = field(default_factory=EveningStarResult)
    three_white_soldiers: ThreeWhiteSoldiersResult = field(default_factory=ThreeWhiteSoldiersResult)
    three_black_crows: ThreeBlackCrowsResult = field(default_factory=ThreeBlackCrowsResult)
    piercing_line: PiercingLineResult = field(default_factory=PiercingLineResult)
    dark_cloud_cover: DarkCloudCoverResult = field(default_factory=DarkCloudCoverResult)
    hanging_man: HangingManResult = field(default_factory=HangingManResult)
    shooting_star: ShootingStarResult = field(default_factory=ShootingStarResult)
    spinning_top: SpinningTopResult = field(default_factory=SpinningTopResult)
    marubozu: MarubozuResult = field(default_factory=MarubozuResult)
    overall_signal: str = PATTERN_SIGNAL_NEUTRAL
    bullish_count: int = 0
    bearish_count: int = 0
    patterns_detected: List[str] = field(default_factory=list)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _avg_range(candles: List[Candle], period: int) -> float:
    """Compute average true range (range = high - low) over the last N candles."""
    n = len(candles)
    if n == 0:
        return 0.0
    take = min(period, n)
    total = 0.0
    for i in range(n - take, n):
        total += float(candles[i].high - candles[i].low)
    return total / take


def _is_bearish(c: Candle) -> bool:
    return c.close < c.open


def _is_bullish(c: Candle) -> bool:
    return c.close > c.open


def _body(c: Candle) -> float:
    return abs(float(c.close - c.open))


def _range_hl(c: Candle) -> float:
    return float(c.high - c.low)


def _upper_shadow(c: Candle) -> float:
    return float(c.high) - float(max(c.open, c.close))


def _lower_shadow(c: Candle) -> float:
    return float(min(c.open, c.close)) - float(c.low)


def _body_midpoint(c: Candle) -> float:
    return float((c.open + c.close) / 2.0)


def _is_downtrend(candles: List[Candle], lookback: int) -> bool:
    n = len(candles)
    if n < lookback + 1:
        return False
    start = n - lookback
    start_price = candles[start].close
    end_price = candles[n - 1].close
    return end_price < start_price


def _is_uptrend(candles: List[Candle], lookback: int) -> bool:
    n = len(candles)
    if n < lookback + 1:
        return False
    start = n - lookback
    start_price = candles[start].close
    end_price = candles[n - 1].close
    return end_price > start_price


# ─── Pattern Detection Functions ──────────────────────────────────────────────

def _detect_doji(c: Candle, avg_rng_20: float) -> DojiResult:
    rng = _range_hl(c)
    body_sz = _body(c)

    if rng <= 0.0:
        return DojiResult()

    # Doji criterion: body <= 10% of range
    is_doji = body_sz <= 0.1 * rng
    if not is_doji:
        return DojiResult()

    min_body = max(body_sz, 1e-10)

    # Check variants
    if avg_rng_20 > 0.0 and rng > 3.0 * avg_rng_20:
        return DojiResult(
            detected=True,
            variant="long_legged",
            signal=PATTERN_SIGNAL_NEUTRAL,
            strength=min(rng / avg_rng_20, 3.0) / 3.0,
        )

    close_f = float(c.close)
    open_f = float(c.open)
    high_f = float(c.high)
    low_f = float(c.low)
    min_oc = min(open_f, close_f)
    max_oc = max(open_f, close_f)

    # Dragonfly: long lower shadow, no upper shadow
    if (min_oc - low_f) > 3.0 * min_body and (high_f - max_oc) < min_body:
        return DojiResult(
            detected=True,
            variant="dragonfly",
            signal=PATTERN_SIGNAL_BULLISH,
            strength=min((min_oc - low_f) / rng, 1.0),
        )

    # Gravestone: long upper shadow, no lower shadow
    if (high_f - max_oc) > 3.0 * min_body and (min_oc - low_f) < min_body:
        return DojiResult(
            detected=True,
            variant="gravestone",
            signal=PATTERN_SIGNAL_BEARISH,
            strength=min((high_f - max_oc) / rng, 1.0),
        )

    # Standard doji
    return DojiResult(
        detected=True,
        variant="standard",
        signal=PATTERN_SIGNAL_NEUTRAL,
        strength=0.5,
    )


def _detect_hammer(c: Candle, prev_candles: List[Candle]) -> HammerResult:
    body_sz = _body(c)
    ls = _lower_shadow(c)
    us = _upper_shadow(c)

    if body_sz <= 0.0:
        return HammerResult()

    # Hammer: long lower shadow (>=2x body), short upper shadow (<=0.3x body)
    is_hammer = ls >= 2.0 * body_sz and us <= 0.3 * body_sz
    if not is_hammer:
        return HammerResult()

    downtrend = _is_downtrend(prev_candles, 5)
    strength = min(ls / body_sz, 5.0) / 5.0

    return HammerResult(
        detected=True,
        signal=PATTERN_SIGNAL_BULLISH if downtrend else PATTERN_SIGNAL_NEUTRAL,
        strength=strength if downtrend else strength * 0.5,
    )


def _detect_inverted_hammer(c: Candle, prev_candles: List[Candle]) -> InvertedHammerResult:
    body_sz = _body(c)
    us = _upper_shadow(c)
    ls = _lower_shadow(c)

    if body_sz <= 0.0:
        return InvertedHammerResult()

    # Inverted hammer: long upper shadow (>=2x body), short lower shadow (<=0.3x body)
    is_inv = us >= 2.0 * body_sz and ls <= 0.3 * body_sz
    if not is_inv:
        return InvertedHammerResult()

    downtrend = _is_downtrend(prev_candles, 5)
    strength = min(us / body_sz, 5.0) / 5.0

    return InvertedHammerResult(
        detected=True,
        signal=PATTERN_SIGNAL_BULLISH if downtrend else PATTERN_SIGNAL_NEUTRAL,
        strength=strength if downtrend else strength * 0.5,
    )


def _detect_engulfing(prev: Candle, curr: Candle) -> EngulfingResult:
    prev_o = float(prev.open)
    prev_c = float(prev.close)
    curr_o = float(curr.open)
    curr_c = float(curr.close)

    # Bullish engulfing: prev bearish, curr bullish, curr body engulfs prev body
    if prev_c < prev_o and curr_c > curr_o and curr_c >= prev_o and curr_o <= prev_c:
        strength = min((curr_c - curr_o) / abs(prev_o - prev_c), 2.0) / 2.0
        return EngulfingResult(
            detected=True,
            direction="bullish",
            signal=PATTERN_SIGNAL_BULLISH,
            strength=strength,
        )

    # Bearish engulfing: prev bullish, curr bearish, curr body engulfs prev body
    if prev_c > prev_o and curr_c < curr_o and curr_c <= prev_o and curr_o >= prev_c:
        strength = min((curr_o - curr_c) / abs(prev_c - prev_o), 2.0) / 2.0
        return EngulfingResult(
            detected=True,
            direction="bearish",
            signal=PATTERN_SIGNAL_BEARISH,
            strength=strength,
        )

    return EngulfingResult()


def _detect_morning_star(candles: List[Candle]) -> MorningStarResult:
    if len(candles) < 3:
        return MorningStarResult()

    n = len(candles)
    d1 = candles[n - 3]  # Day 1: bearish, large body
    d2 = candles[n - 2]  # Day 2: small body
    d3 = candles[n - 1]  # Day 3: bullish

    if not _is_bearish(d1):
        return MorningStarResult()

    d1_body = _body(d1)
    d2_body = _body(d2)
    d3_body = _body(d3)
    avg_rng = _avg_range(candles, 20)

    # Day 1 must have large body (> avg range * 0.5)
    if avg_rng > 0.0 and d1_body < 0.5 * avg_rng:
        return MorningStarResult()

    # Day 2: small body (< 0.4 * Day 1 body)
    if d1_body > 0.0 and d2_body > 0.4 * d1_body:
        return MorningStarResult()

    # Day 3: bullish
    if not _is_bullish(d3):
        return MorningStarResult()

    # Day 3 close > midpoint of Day 1 body
    d1_mid = _body_midpoint(d1)
    if float(d3.close) <= d1_mid:
        return MorningStarResult()

    strength = min(d3_body / d1_body, 1.5) / 1.5 if d1_body > 0.0 else 0.0

    return MorningStarResult(
        detected=True,
        signal=PATTERN_SIGNAL_BULLISH,
        strength=strength,
    )


def _detect_evening_star(candles: List[Candle]) -> EveningStarResult:
    if len(candles) < 3:
        return EveningStarResult()

    n = len(candles)
    d1 = candles[n - 3]  # Day 1: bullish, large body
    d2 = candles[n - 2]  # Day 2: small body
    d3 = candles[n - 1]  # Day 3: bearish

    if not _is_bullish(d1):
        return EveningStarResult()

    d1_body = _body(d1)
    d2_body = _body(d2)
    d3_body = _body(d3)
    avg_rng = _avg_range(candles, 20)

    # Day 1 must have large body
    if avg_rng > 0.0 and d1_body < 0.5 * avg_rng:
        return EveningStarResult()

    # Day 2: small body
    if d1_body > 0.0 and d2_body > 0.4 * d1_body:
        return EveningStarResult()

    # Day 3: bearish
    if not _is_bearish(d3):
        return EveningStarResult()

    # Day 3 close < midpoint of Day 1 body
    d1_mid = _body_midpoint(d1)
    if float(d3.close) >= d1_mid:
        return EveningStarResult()

    strength = min(d3_body / d1_body, 1.5) / 1.5 if d1_body > 0.0 else 0.0

    return EveningStarResult(
        detected=True,
        signal=PATTERN_SIGNAL_BEARISH,
        strength=strength,
    )


def _detect_three_white_soldiers(candles: List[Candle]) -> ThreeWhiteSoldiersResult:
    if len(candles) < 3:
        return ThreeWhiteSoldiersResult()

    n = len(candles)
    c1 = candles[n - 3]
    c2 = candles[n - 2]
    c3 = candles[n - 1]

    if not (_is_bullish(c1) and _is_bullish(c2) and _is_bullish(c3)):
        return ThreeWhiteSoldiersResult()

    # Each must close higher than previous
    if c2.close <= c1.close or c3.close <= c2.close:
        return ThreeWhiteSoldiersResult()

    # Strength based on consistency of the move
    total_move = float(c3.close - c1.open)
    avg_rng = _avg_range(candles, 20)
    strength = min(total_move / (3.0 * avg_rng), 1.0) if avg_rng > 0.0 else 0.7

    return ThreeWhiteSoldiersResult(
        detected=True,
        signal=PATTERN_SIGNAL_BULLISH,
        strength=strength,
    )


def _detect_three_black_crows(candles: List[Candle]) -> ThreeBlackCrowsResult:
    if len(candles) < 3:
        return ThreeBlackCrowsResult()

    n = len(candles)
    c1 = candles[n - 3]
    c2 = candles[n - 2]
    c3 = candles[n - 1]

    if not (_is_bearish(c1) and _is_bearish(c2) and _is_bearish(c3)):
        return ThreeBlackCrowsResult()

    # Each must close lower than previous
    if c2.close >= c1.close or c3.close >= c2.close:
        return ThreeBlackCrowsResult()

    total_move = float(c1.open - c3.close)
    avg_rng = _avg_range(candles, 20)
    strength = min(total_move / (3.0 * avg_rng), 1.0) if avg_rng > 0.0 else 0.7

    return ThreeBlackCrowsResult(
        detected=True,
        signal=PATTERN_SIGNAL_BEARISH,
        strength=strength,
    )


def _detect_piercing_line(prev: Candle, curr: Candle) -> PiercingLineResult:
    # Prev must be bearish
    if not _is_bearish(prev):
        return PiercingLineResult()

    # Curr must be bullish
    if not _is_bullish(curr):
        return PiercingLineResult()

    # Curr opens below prev low
    if curr.open >= prev.low:
        return PiercingLineResult()

    # Curr closes above midpoint of prev body
    prev_mid = _body_midpoint(prev)
    if float(curr.close) <= prev_mid:
        return PiercingLineResult()

    # Curr closes below prev open (penetration into body, not full engulfing)
    if float(curr.close) >= float(prev.open):
        return PiercingLineResult()

    # Strength: how far above midpoint
    prev_body_sz = _body(prev)
    penetration = float(curr.close) - prev_mid
    strength = min(penetration / prev_body_sz, 1.0) if prev_body_sz > 0.0 else 0.5

    return PiercingLineResult(
        detected=True,
        signal=PATTERN_SIGNAL_BULLISH,
        strength=strength,
    )


def _detect_dark_cloud_cover(prev: Candle, curr: Candle) -> DarkCloudCoverResult:
    # Prev must be bullish
    if not _is_bullish(prev):
        return DarkCloudCoverResult()

    # Curr must be bearish
    if not _is_bearish(curr):
        return DarkCloudCoverResult()

    # Curr opens above prev high
    if curr.open <= prev.high:
        return DarkCloudCoverResult()

    # Curr closes below midpoint of prev body
    prev_mid = _body_midpoint(prev)
    if float(curr.close) >= prev_mid:
        return DarkCloudCoverResult()

    # Curr closes above prev open (penetration into body, not full engulfing)
    if float(curr.close) <= float(prev.open):
        return DarkCloudCoverResult()

    prev_body_sz = _body(prev)
    penetration = prev_mid - float(curr.close)
    strength = min(penetration / prev_body_sz, 1.0) if prev_body_sz > 0.0 else 0.5

    return DarkCloudCoverResult(
        detected=True,
        signal=PATTERN_SIGNAL_BEARISH,
        strength=strength,
    )


def _detect_hanging_man(c: Candle, prev_candles: List[Candle]) -> HangingManResult:
    body_sz = _body(c)
    ls = _lower_shadow(c)
    us = _upper_shadow(c)

    if body_sz <= 0.0:
        return HangingManResult()

    # Same shape as hammer: long lower shadow, short upper shadow
    is_hammer_shape = ls >= 2.0 * body_sz and us <= 0.3 * body_sz
    if not is_hammer_shape:
        return HangingManResult()

    # Bearish after uptrend
    uptrend = _is_uptrend(prev_candles, 5)
    strength = min(ls / body_sz, 5.0) / 5.0

    return HangingManResult(
        detected=True,
        signal=PATTERN_SIGNAL_BEARISH if uptrend else PATTERN_SIGNAL_NEUTRAL,
        strength=strength if uptrend else strength * 0.3,
    )


def _detect_shooting_star(c: Candle, prev_candles: List[Candle]) -> ShootingStarResult:
    body_sz = _body(c)
    us = _upper_shadow(c)
    ls = _lower_shadow(c)

    if body_sz <= 0.0:
        return ShootingStarResult()

    # Same shape as inverted hammer: long upper shadow, short lower shadow
    is_inv_hammer_shape = us >= 2.0 * body_sz and ls <= 0.3 * body_sz
    if not is_inv_hammer_shape:
        return ShootingStarResult()

    # Bearish after uptrend
    uptrend = _is_uptrend(prev_candles, 5)
    strength = min(us / body_sz, 5.0) / 5.0

    return ShootingStarResult(
        detected=True,
        signal=PATTERN_SIGNAL_BEARISH if uptrend else PATTERN_SIGNAL_NEUTRAL,
        strength=strength if uptrend else strength * 0.3,
    )


def _detect_spinning_top(c: Candle) -> SpinningTopResult:
    rng = _range_hl(c)
    body_sz = _body(c)

    if rng <= 0.0:
        return SpinningTopResult()

    # Small body: < 0.3 * range
    if body_sz >= 0.3 * rng:
        return SpinningTopResult()

    us = _upper_shadow(c)
    ls = _lower_shadow(c)

    # Shadows on both sides (each must be at least 15% of range)
    if us < 0.15 * rng or ls < 0.15 * rng:
        return SpinningTopResult()

    # Shadows roughly equal: ratio between 0.3 and 3.33
    shadow_ratio = us / ls if ls > 0.0 else float("inf")
    if shadow_ratio < 0.3 or shadow_ratio > 3.33:
        return SpinningTopResult()

    return SpinningTopResult(
        detected=True,
        signal=PATTERN_SIGNAL_NEUTRAL,
        strength=0.5,
    )


def _detect_marubozu(c: Candle, avg_rng_20: float) -> MarubozuResult:
    body_sz = _body(c)
    rng = _range_hl(c)
    us = _upper_shadow(c)
    ls = _lower_shadow(c)

    if rng <= 0.0 or body_sz <= 0.0:
        return MarubozuResult()

    # Body must be at least 80% of range (minimal shadows)
    if body_sz < 0.8 * rng:
        return MarubozuResult()

    # Upper and lower shadows must be minimal (< 5% of range each)
    if us > 0.05 * rng or ls > 0.05 * rng:
        return MarubozuResult()

    strength = min(body_sz / avg_rng_20, 2.0) / 2.0 if avg_rng_20 > 0.0 else 0.7

    if _is_bullish(c):
        return MarubozuResult(
            detected=True,
            variant="bullish",
            signal=PATTERN_SIGNAL_BULLISH,
            strength=strength,
        )
    else:
        return MarubozuResult(
            detected=True,
            variant="bearish",
            signal=PATTERN_SIGNAL_BEARISH,
            strength=strength,
        )


# ─── Main Detection Function ──────────────────────────────────────────────────

def detect_candlestick_patterns(candles: List[Candle]) -> Optional[CandlestickResult]:
    if len(candles) < 3:
        return None

    avg_rng_20 = _avg_range(candles, 20)
    n = len(candles)
    current = candles[n - 1]
    prev = candles[n - 2]

    # 1. Doji
    doji = _detect_doji(current, avg_rng_20)

    # 2. Hammer
    hammer = _detect_hammer(current, candles)

    # 3. Inverted Hammer
    inverted_hammer = _detect_inverted_hammer(current, candles)

    # 4. Engulfing
    engulfing = _detect_engulfing(prev, current)

    # 5. Morning Star
    morning_star = _detect_morning_star(candles)

    # 6. Evening Star
    evening_star = _detect_evening_star(candles)

    # 7. Three White Soldiers
    three_white_soldiers = _detect_three_white_soldiers(candles)

    # 8. Three Black Crows
    three_black_crows = _detect_three_black_crows(candles)

    # 9. Piercing Line
    piercing_line = _detect_piercing_line(prev, current)

    # 10. Dark Cloud Cover
    dark_cloud_cover = _detect_dark_cloud_cover(prev, current)

    # 11. Hanging Man
    hanging_man = _detect_hanging_man(current, candles)

    # 12. Shooting Star
    shooting_star = _detect_shooting_star(current, candles)

    # 13. Spinning Top
    spinning_top = _detect_spinning_top(current)

    # 14. Marubozu
    marubozu = _detect_marubozu(current, avg_rng_20)

    # Aggregate
    patterns_detected: List[str] = []
    bullish_count = 0
    bearish_count = 0

    if doji.detected:
        patterns_detected.append(f"doji_{doji.variant}")
        if doji.signal == PATTERN_SIGNAL_BULLISH:
            bullish_count += 1
        elif doji.signal == PATTERN_SIGNAL_BEARISH:
            bearish_count += 1

    if hammer.detected:
        patterns_detected.append("hammer")
        if hammer.signal == PATTERN_SIGNAL_BULLISH:
            bullish_count += 1
        elif hammer.signal == PATTERN_SIGNAL_BEARISH:
            bearish_count += 1

    if inverted_hammer.detected:
        patterns_detected.append("inverted_hammer")
        if inverted_hammer.signal == PATTERN_SIGNAL_BULLISH:
            bullish_count += 1
        elif inverted_hammer.signal == PATTERN_SIGNAL_BEARISH:
            bearish_count += 1

    if engulfing.detected:
        patterns_detected.append(f"engulfing_{engulfing.direction}")
        if engulfing.signal == PATTERN_SIGNAL_BULLISH:
            bullish_count += 1
        elif engulfing.signal == PATTERN_SIGNAL_BEARISH:
            bearish_count += 1

    if morning_star.detected:
        patterns_detected.append("morning_star")
        bullish_count += 1

    if evening_star.detected:
        patterns_detected.append("evening_star")
        bearish_count += 1

    if three_white_soldiers.detected:
        patterns_detected.append("three_white_soldiers")
        bullish_count += 1

    if three_black_crows.detected:
        patterns_detected.append("three_black_crows")
        bearish_count += 1

    if piercing_line.detected:
        patterns_detected.append("piercing_line")
        bullish_count += 1

    if dark_cloud_cover.detected:
        patterns_detected.append("dark_cloud_cover")
        bearish_count += 1

    if hanging_man.detected:
        patterns_detected.append("hanging_man")
        if hanging_man.signal == PATTERN_SIGNAL_BEARISH:
            bearish_count += 1

    if shooting_star.detected:
        patterns_detected.append("shooting_star")
        if shooting_star.signal == PATTERN_SIGNAL_BEARISH:
            bearish_count += 1

    if spinning_top.detected:
        patterns_detected.append("spinning_top")

    if marubozu.detected:
        patterns_detected.append(f"marubozu_{marubozu.variant}")
        if marubozu.signal == PATTERN_SIGNAL_BULLISH:
            bullish_count += 1
        elif marubozu.signal == PATTERN_SIGNAL_BEARISH:
            bearish_count += 1

    if bullish_count > bearish_count:
        overall_signal = PATTERN_SIGNAL_BULLISH
    elif bearish_count > bullish_count:
        overall_signal = PATTERN_SIGNAL_BEARISH
    else:
        overall_signal = PATTERN_SIGNAL_NEUTRAL

    return CandlestickResult(
        doji=doji,
        hammer=hammer,
        inverted_hammer=inverted_hammer,
        engulfing=engulfing,
        morning_star=morning_star,
        evening_star=evening_star,
        three_white_soldiers=three_white_soldiers,
        three_black_crows=three_black_crows,
        piercing_line=piercing_line,
        dark_cloud_cover=dark_cloud_cover,
        hanging_man=hanging_man,
        shooting_star=shooting_star,
        spinning_top=spinning_top,
        marubozu=marubozu,
        overall_signal=overall_signal,
        bullish_count=bullish_count,
        bearish_count=bearish_count,
        patterns_detected=patterns_detected,
    )
