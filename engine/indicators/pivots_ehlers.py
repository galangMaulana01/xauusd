"""Pivot points and Ehlers indicators.
Replaces: src/indicators/pivots_ehlers.rs
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

from engine.candle import Candle
from engine.math_utils import closes, highs, lows, typical, highest, lowest

# ═══════════════════════════════════════════════════════════════════════════════
# Result structs
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class CamarillaPivotResult:
    pp: float = 0.0
    r1: float = 0.0
    r2: float = 0.0
    r3: float = 0.0
    r4: float = 0.0
    s1: float = 0.0
    s2: float = 0.0
    s3: float = 0.0
    s4: float = 0.0


@dataclass
class WoodiePivotResult:
    pp: float = 0.0
    r1: float = 0.0
    r2: float = 0.0
    s1: float = 0.0
    s2: float = 0.0


@dataclass
class DemarkPivotResult:
    pp: float = 0.0
    r1: float = 0.0
    s1: float = 0.0


@dataclass
class FibonacciPivotResult:
    pp: float = 0.0
    r1: float = 0.0
    r2: float = 0.0
    r3: float = 0.0
    s1: float = 0.0
    s2: float = 0.0
    s3: float = 0.0


@dataclass
class EhlersInstantaneousTrendlineResult:
    trendline: List[float] = field(default_factory=list)
    signal: str = ""


@dataclass
class MesaSineWaveResult:
    sine: List[float] = field(default_factory=list)
    lead_sine: List[float] = field(default_factory=list)
    trend_mode: List[bool] = field(default_factory=list)
    signal: str = ""


@dataclass
class EhlersCyberCycleResult:
    cycle: List[float] = field(default_factory=list)
    signal_line: List[float] = field(default_factory=list)
    signal: str = ""


@dataclass
class EhlersFisherTransformResult:
    fisher: List[float] = field(default_factory=list)
    trigger: List[float] = field(default_factory=list)
    signal: str = ""


@dataclass
class CenterOfGravityResult:
    cog: List[float] = field(default_factory=list)
    signal_line: List[float] = field(default_factory=list)
    signal: str = ""


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Camarilla Pivot Points
# ═══════════════════════════════════════════════════════════════════════════════

def camarilla_pivots(candles: List[Candle]) -> Optional[CamarillaPivotResult]:
    if len(candles) < 2:
        return None
    # Use the previous candle's H, L, C
    prev = candles[-2]
    h = float(prev.high)
    l = float(prev.low)
    c = float(prev.close)
    rng = h - l
    factor = 1.1

    return CamarillaPivotResult(
        pp=(h + l + c) / 3.0,
        r4=c + rng * factor / 2.0,
        r3=c + rng * factor / 4.0,
        r2=c + rng * factor / 6.0,
        r1=c + rng * factor / 12.0,
        s1=c - rng * factor / 12.0,
        s2=c - rng * factor / 6.0,
        s3=c - rng * factor / 4.0,
        s4=c - rng * factor / 2.0,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Woodie Pivot Points
# ═══════════════════════════════════════════════════════════════════════════════

def woodie_pivots(candles: List[Candle]) -> Optional[WoodiePivotResult]:
    if len(candles) < 2:
        return None
    prev = candles[-2]
    h = float(prev.high)
    l = float(prev.low)
    c = float(prev.close)

    pp = (h + l + 2.0 * c) / 4.0
    r1 = 2.0 * pp - l
    r2 = pp + (h - l)
    s1 = 2.0 * pp - h
    s2 = pp - (h - l)

    return WoodiePivotResult(pp=pp, r1=r1, r2=r2, s1=s1, s2=s2)


# ═══════════════════════════════════════════════════════════════════════════════
# 3. DeMark Pivot Points
# ═══════════════════════════════════════════════════════════════════════════════

def demark_pivots(candles: List[Candle]) -> Optional[DemarkPivotResult]:
    if len(candles) < 2:
        return None
    prev = candles[-2]
    h = float(prev.high)
    l = float(prev.low)
    o = float(prev.open)
    c = float(prev.close)

    if c < o:
        x = h + 2.0 * l + c
    elif c > o:
        x = 2.0 * h + l + c
    else:
        x = h + l + 2.0 * c

    pp = x / 4.0
    r1 = x / 2.0 - l
    s1 = x / 2.0 - h

    return DemarkPivotResult(pp=pp, r1=r1, s1=s1)


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Fibonacci Pivot Points
# ═══════════════════════════════════════════════════════════════════════════════

def fibonacci_pivots(candles: List[Candle]) -> Optional[FibonacciPivotResult]:
    if len(candles) < 2:
        return None
    prev = candles[-2]
    h = float(prev.high)
    l = float(prev.low)
    c = float(prev.close)
    rng = h - l

    pp = (h + l + c) / 3.0
    r1 = pp + 0.382 * rng
    r2 = pp + 0.618 * rng
    r3 = pp + 1.0 * rng
    s1 = pp - 0.382 * rng
    s2 = pp - 0.618 * rng
    s3 = pp - 1.0 * rng

    return FibonacciPivotResult(
        pp=pp, r1=r1, r2=r2, r3=r3, s1=s1, s2=s2, s3=s3,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Ehlers Instantaneous Trendline
#    Smoothed price: sp[i] = (4*C[i] + 3*C[i-1] + 2*C[i-2] + C[i-3]) / 10
#    Trendline:      it[i] = 0.5*(sp[i] - sp[i-2]) + 0.5*(it[i-1] + it[i-2])
#    Seeded with it[0] = sp[0], it[1] = sp[1]
# ═══════════════════════════════════════════════════════════════════════════════

def ehlers_instantaneous_trendline(
    candles: List[Candle],
) -> Optional[EhlersInstantaneousTrendlineResult]:
    cl = closes(candles)
    n = len(cl)
    if n < 4:
        return None

    # Smoothed price
    sp = [0.0] * n
    for i in range(3, n):
        sp[i] = (4.0 * cl[i] + 3.0 * cl[i - 1] + 2.0 * cl[i - 2] + cl[i - 3]) / 10.0
    # Fill early values with close for seeding
    sp[0] = cl[0]
    if n > 1:
        sp[1] = cl[1]
    if n > 2:
        sp[2] = cl[2]

    it = [0.0] * n
    it[0] = sp[0]
    it[1] = sp[1]
    for i in range(2, n):
        it[i] = 0.5 * (sp[i] - sp[i - 2]) + 0.5 * (it[i - 1] + it[i - 2])

    last = it[-1]
    prev = it[n - 2]
    signal = "bullish" if last > prev else "bearish"

    return EhlersInstantaneousTrendlineResult(
        trendline=it,
        signal=signal,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 6. MESA Sine Wave (Ehlers, 1992)
#    Uses Hilbert Transform to decompose price into sine and lead-sine components.
# ═══════════════════════════════════════════════════════════════════════════════

def mesa_sine_wave(candles: List[Candle]) -> Optional[MesaSineWaveResult]:
    cl = closes(candles)
    n = len(cl)
    if n < 10:
        return None

    period = 20.0

    # Smooth = (4*close + 3*close[1] + 2*close[2] + close[3]) / 10
    smooth = [0.0] * n
    for i in range(3, n):
        smooth[i] = (4.0 * cl[i] + 3.0 * cl[i - 1] + 2.0 * cl[i - 2] + cl[i - 3]) / 10.0

    # Detrender with Hilbert Transform weighting
    q1_coeff = 0.075 * period + 0.54
    detrender = [0.0] * n
    for i in range(6, n):
        detrender[i] = (0.0962 * smooth[i] + 0.5769 * smooth[i - 2]
                        - 0.5769 * smooth[i - 4]
                        - 0.0962 * smooth[i - 6]) * q1_coeff

    # Quadrature component Q1 (same transform applied to detrender)
    q1 = [0.0] * n
    for i in range(6, n):
        q1[i] = (0.0962 * detrender[i] + 0.5769 * detrender[i - 2]
                 - 0.5769 * detrender[i - 4]
                 - 0.0962 * detrender[i - 6]) * q1_coeff

    # In-phase component I1 = detrender delayed by 3 bars
    i1 = [0.0] * n
    for i in range(9, n):
        i1[i] = detrender[i - 3]

    # Phase, Sine, Lead Sine
    pi = math.pi
    sine = [0.0] * n
    lead_sine = [0.0] * n

    for i in range(9, n):
        phase = math.atan2(q1[i], i1[i])
        sine[i] = math.sin(phase)
        lead_sine[i] = math.sin(phase + pi / 4.0)

    # Trend mode: sine crosses lead_sine
    trend_mode = [False] * n
    for i in range(10, n):
        sign_now = math.copysign(1.0, sine[i] - lead_sine[i]) if (sine[i] - lead_sine[i]) != 0.0 else 0.0
        sign_prev = math.copysign(1.0, sine[i - 1] - lead_sine[i - 1]) if (sine[i - 1] - lead_sine[i - 1]) != 0.0 else 0.0
        trend_mode[i] = sign_now != sign_prev

    last_sine = sine[-1]
    last_lead = lead_sine[-1]
    signal = "bullish" if last_sine > last_lead else "bearish"

    return MesaSineWaveResult(
        sine=sine,
        lead_sine=lead_sine,
        trend_mode=trend_mode,
        signal=signal,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 7. Ehlers Cyber Cycle (Ehlers, 2001)
#    Smooth = (close + 2*close[1] + 2*close[2] + close[3]) / 6
#    Cycle[i] = (1-0.5*α)²*(smooth - 2*smooth[1] + smooth[2])
#               + 2*(1-α)*Cycle[i-1] - (1-α)²*Cycle[i-2]
#    α = 2/(period+1) with period=20
# ═══════════════════════════════════════════════════════════════════════════════

def ehlers_cyber_cycle(candles: List[Candle]) -> Optional[EhlersCyberCycleResult]:
    cl = closes(candles)
    n = len(cl)
    if n < 5:
        return None

    period = 20.0
    alpha = 2.0 / (period + 1.0)

    # Smooth
    smooth = [0.0] * n
    for i in range(3, n):
        smooth[i] = (cl[i] + 2.0 * cl[i - 1] + 2.0 * cl[i - 2] + cl[i - 3]) / 6.0
    # Fix index 2
    if n > 2:
        smooth[2] = (cl[2] + 2.0 * cl[1] + 2.0 * cl[0] + cl[0]) / 6.0

    one_minus_a = 1.0 - alpha
    coeff_sq = (1.0 - 0.5 * alpha) ** 2

    cycle = [0.0] * n
    # Seed: cycle[0..2] = 0
    for i in range(3, n):
        cycle[i] = (coeff_sq * (smooth[i] - 2.0 * smooth[i - 1] + smooth[i - 2])
                    + 2.0 * one_minus_a * cycle[i - 1]
                    - one_minus_a ** 2 * cycle[i - 2])

    # Signal line: 3-bar SMA of cycle (trigger)
    signal_line = [0.0] * n
    for i in range(2, n):
        signal_line[i] = (cycle[i] + cycle[i - 1] + cycle[i - 2]) / 3.0

    last_c = cycle[n - 1]
    last_s = signal_line[n - 1]
    if last_c > last_s and last_c > 0.0:
        signal = "bullish"
    elif last_c < last_s and last_c < 0.0:
        signal = "bearish"
    else:
        signal = "neutral"

    return EhlersCyberCycleResult(
        cycle=cycle,
        signal_line=signal_line,
        signal=signal,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 8. Ehlers Fisher Transform
#    Normalize price to [-1, 1] using highest/lowest over period
#    Fisher = 0.5 * ln((1+x)/(1-x))
#    EMA-smoothed: smooth = 0.5*value + 0.5*prev_smooth
#    Trigger = previous fisher value
# ═══════════════════════════════════════════════════════════════════════════════

def ehlers_fisher_transform(candles: List[Candle]) -> Optional[EhlersFisherTransformResult]:
    hl = typical(candles)  # (H+L+C)/3
    n = len(hl)
    period = 10
    if n < period + 1:
        return None

    # Normalize to [-1+ε, 1-ε]
    norm = [0.0] * n
    for i in range(period, n):
        window = hl[i - period + 1: i + 1]
        hi = highest(window)
        lo = lowest(window)
        rng = hi - lo
        if rng > 1e-10:
            mid = (hi + lo) / 2.0
            x_raw = 2.0 * (hl[i] - mid) / rng
            norm[i] = max(-0.999, min(0.999, x_raw))

    # Fisher transform with EMA smoothing
    value = [0.0] * n
    smoothed = [0.0] * n
    fisher = [0.0] * n

    for i in range(period, n):
        # EMA smooth the normalized value
        if i == period:
            smoothed[i] = norm[i]
        else:
            smoothed[i] = 0.5 * norm[i] + 0.5 * smoothed[i - 1]
        x = max(-0.999, min(0.999, smoothed[i]))
        value[i] = 0.5 * math.log((1.0 + x) / (1.0 - x))
        # Fisher is the cumulative sum of values (simplified Ehlers form)
        if i == period:
            fisher[i] = value[i]
        else:
            fisher[i] = 0.5 * value[i] + 0.5 * fisher[i - 1]

    # Trigger = previous fisher value
    trigger = [0.0] * n
    for i in range(1, n):
        trigger[i] = fisher[i - 1]

    last_f = fisher[n - 1]
    last_t = trigger[n - 1]
    signal = "bullish" if last_f > last_t else "bearish"

    return EhlersFisherTransformResult(
        fisher=fisher,
        trigger=trigger,
        signal=signal,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 9. Center of Gravity (COG) Oscillator (Ehlers)
#    COG = -Σ(i+1)*hl2[i] / Σ hl2[i] + (period+1)/2
#    hl2 = (high + low) / 2
#    Signal = SMA(3) of COG
# ═══════════════════════════════════════════════════════════════════════════════

def center_of_gravity(candles: List[Candle]) -> Optional[CenterOfGravityResult]:
    hi = highs(candles)
    lo = lows(candles)
    n = len(hi)
    period = 10
    if n < period + 2:
        return None

    hl2 = [(hi[i] + lo[i]) / 2.0 for i in range(n)]

    cog = [0.0] * n
    for i in range(period - 1, n):
        start = i + 1 - period
        num = 0.0
        den = 0.0
        for j in range(period):
            weight = float(j + 1)
            num += weight * hl2[start + j]
            den += hl2[start + j]
        if den > 1e-10:
            cog[i] = -num / den + (period + 1.0) / 2.0

    # Signal line: SMA(3) of COG
    signal_line = [0.0] * n
    for i in range(period + 1, n):
        signal_line[i] = (cog[i] + cog[i - 1] + cog[i - 2]) / 3.0

    last_c = cog[n - 1]
    last_s = signal_line[n - 1]
    signal = "bullish" if last_c > last_s else "bearish"

    return CenterOfGravityResult(
        cog=cog,
        signal_line=signal_line,
        signal=signal,
    )
