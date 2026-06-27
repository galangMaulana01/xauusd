"""Advanced volatility estimators.
Replaces: src/indicators/volatility_new.rs
"""
import math
from typing import Optional, List

from engine.candle import (
    Candle,
    YangZhangResult,
    RogersSatchellResult,
    BipowerVariationResult,
    RealizedVarianceResult,
    GarmanKlassYangZhangResult,
)

ANNUALIZATION_FACTOR: float = 252.0
DEFAULT_PERIOD: int = 20


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _log_returns(candles: List[Candle]) -> List[float]:
    """Compute log returns of close prices: ln(close[i] / close[i-1])."""
    result: List[float] = []
    for i in range(1, len(candles)):
        prev_close = float(candles[i - 1].close)
        curr_close = float(candles[i].close)
        if prev_close > 0.0 and curr_close > 0.0:
            result.append(math.log(curr_close / prev_close))
    return result


def _variance_pop(data: List[float]) -> float:
    """Population variance (dividing by n)."""
    if not data:
        return 0.0
    m = sum(data) / len(data)
    return sum((x - m) ** 2 for x in data) / len(data)


def _mean(data: List[float]) -> float:
    """Mean of a slice."""
    if not data:
        return 0.0
    return sum(data) / len(data)


# ─── 1. Yang-Zhang Volatility ───────────────────────────────────────────────

def compute_yang_zhang(
    candles: List[Candle],
    period: Optional[int] = None,
) -> Optional[YangZhangResult]:
    """Yang-Zhang (2000) volatility estimator.
    Combines overnight, close-to-close, and Rogers-Satchell components.
    k = 0.34 / (1.34 + (n+1)/(n-1))
    yz_var = overnight_var + k * close_to_close_var + (1-k) * rs_var
    """
    n = period if period is not None else DEFAULT_PERIOD
    if len(candles) < n + 1:
        return None

    overnight: List[float] = []
    close_to_close: List[float] = []
    rs_terms: List[float] = []

    for i in range(1, len(candles)):
        o = float(candles[i].open)
        h = float(candles[i].high)
        l = float(candles[i].low)
        c = float(candles[i].close)
        pc = float(candles[i - 1].close)

        if o <= 0.0 or h <= 0.0 or l <= 0.0 or c <= 0.0 or pc <= 0.0:
            continue

        overnight.append(math.log(o / pc))
        close_to_close.append(math.log(c / o))
        rs_terms.append(math.log(h / c) * math.log(h / o) + math.log(l / c) * math.log(l / o))

    if len(overnight) < n:
        return None

    # Use last `n` observations
    ov = overnight[len(overnight) - n:]
    cc = close_to_close[len(close_to_close) - n:]
    rs = rs_terms[len(rs_terms) - n:]

    # Yang-Zhang (2000) uses sample variance (n-1 denominator) for overnight and close-to-close
    def _sample_var(arr: List[float]) -> float:
        m = sum(arr) / len(arr)
        denom = max(len(arr) - 1, 1)
        return sum((x - m) ** 2 for x in arr) / denom

    overnight_var = _sample_var(ov)
    cc_var = _sample_var(cc)
    rs_var = _mean(rs)

    n_f = float(n)
    k = 0.34 / (1.34 + (n_f + 1.0) / (n_f - 1.0))

    yz_var = overnight_var + k * cc_var + (1.0 - k) * rs_var
    yz_vol = math.sqrt(max(yz_var, 0.0)) * math.sqrt(ANNUALIZATION_FACTOR)

    return YangZhangResult(
        volatility=yz_vol,
        overnight_var=overnight_var,
        close_to_close_var=cc_var,
        rogers_satchell_var=rs_var,
    )


# ─── 2. Rogers-Satchell Volatility ──────────────────────────────────────────

def compute_rogers_satchell(
    candles: List[Candle],
    period: Optional[int] = None,
) -> Optional[RogersSatchellResult]:
    """Rogers-Satchell (1991) volatility estimator.
    Drift-independent, uses OHLC data.
    rs_var = mean( ln(h/c)*ln(h/o) + ln(l/c)*ln(l/o) )
    """
    n = period if period is not None else DEFAULT_PERIOD
    if len(candles) < n:
        return None

    rs_vals: List[float] = []
    for c in candles:
        o = float(c.open)
        h = float(c.high)
        l = float(c.low)
        cl = float(c.close)
        if o <= 0.0 or h <= 0.0 or l <= 0.0 or cl <= 0.0:
            continue
        val = math.log(h / cl) * math.log(h / o) + math.log(l / cl) * math.log(l / o)
        rs_vals.append(val)

    if len(rs_vals) < n:
        return None

    window = rs_vals[len(rs_vals) - n:]
    rs_var = _mean(window)
    rs_vol = math.sqrt(max(rs_var, 0.0)) * math.sqrt(ANNUALIZATION_FACTOR)

    return RogersSatchellResult(volatility=rs_vol, variance=rs_var)


# ─── 3. Bipower Variation ───────────────────────────────────────────────────

def compute_bipower_variation(
    candles: List[Candle],
    period: Optional[int] = None,
) -> Optional[BipowerVariationResult]:
    """Bipower Variation (Barndorff-Nielsen & Shephard, 2004).
    Robust to jumps; measures continuous component of quadratic variation.
    bpv = (pi/2) * mean( |r[i]| * |r[i-1]| )
    """
    n = period if period is not None else DEFAULT_PERIOD
    returns = _log_returns(candles)
    if len(returns) < n:
        return None

    window = returns[len(returns) - n:]
    bpv_sum = 0.0
    for i in range(1, len(window)):
        bpv_sum += abs(window[i]) * abs(window[i - 1])

    bpv = (math.pi / 2.0) * (bpv_sum / max(len(window) - 1, 1))
    bv = math.sqrt(max(bpv, 0.0)) * math.sqrt(ANNUALIZATION_FACTOR)

    return BipowerVariationResult(volatility=bv, bipower_var=bpv)


# ─── 4. Realized Variance (close-to-close) ──────────────────────────────────

def compute_realized_variance(
    candles: List[Candle],
    period: Optional[int] = None,
) -> Optional[RealizedVarianceResult]:
    """Realized Variance: sum of squared log returns.
    Simple but assumes no microstructure noise.
    rv = sum(r[i]^2) over window
    """
    n = period if period is not None else DEFAULT_PERIOD
    returns = _log_returns(candles)
    if len(returns) < n:
        return None

    window = returns[len(returns) - n:]
    rv = sum(r ** 2 for r in window)
    vol = math.sqrt(rv * ANNUALIZATION_FACTOR)

    return RealizedVarianceResult(volatility=vol, variance=rv)


# ─── 5. Garman-Klass-Yang-Zhang (hybrid) ────────────────────────────────────

def compute_garman_klass_yang_zhang(
    candles: List[Candle],
    period: Optional[int] = None,
) -> Optional[GarmanKlassYangZhangResult]:
    """Garman-Klass-Yang-Zhang hybrid estimator.
    Combines intraday OHLC dynamics with overnight jumps.
    s2_o  = var(ln(open / close_prev))
    s2_c  = var(ln(close / open))
    s2_rs = mean(ln(h/c)*ln(h/o) + ln(l/c)*ln(l/o))
    gkyz  = s2_o + s2_c + s2_rs
    """
    n = period if period is not None else DEFAULT_PERIOD
    if len(candles) < n + 1:
        return None

    overnight_jumps: List[float] = []
    intraday_returns: List[float] = []
    rs_terms: List[float] = []

    # First candle: only intraday
    o0 = float(candles[0].open)
    h0 = float(candles[0].high)
    l0 = float(candles[0].low)
    cl0 = float(candles[0].close)
    if o0 > 0.0 and h0 > 0.0 and l0 > 0.0 and cl0 > 0.0:
        intraday_returns.append(math.log(cl0 / o0))
        rs_terms.append(math.log(h0 / cl0) * math.log(h0 / o0) + math.log(l0 / cl0) * math.log(l0 / o0))

    for i in range(1, len(candles)):
        o = float(candles[i].open)
        h = float(candles[i].high)
        l = float(candles[i].low)
        cl = float(candles[i].close)
        pc = float(candles[i - 1].close)
        if o <= 0.0 or h <= 0.0 or l <= 0.0 or cl <= 0.0 or pc <= 0.0:
            continue
        overnight_jumps.append(math.log(o / pc))
        intraday_returns.append(math.log(cl / o))
        rs_terms.append(math.log(h / cl) * math.log(h / o) + math.log(l / cl) * math.log(l / o))

    if len(overnight_jumps) < n or len(intraday_returns) < n or len(rs_terms) < n:
        return None

    ov = overnight_jumps[len(overnight_jumps) - n:]
    id_ = intraday_returns[len(intraday_returns) - n:]
    rs = rs_terms[len(rs_terms) - n:]

    s2_o = _variance_pop(ov)
    s2_c = _variance_pop(id_)
    s2_rs = _mean(rs)

    gkyz = s2_o + s2_c + s2_rs
    vol = math.sqrt(max(gkyz, 0.0)) * math.sqrt(ANNUALIZATION_FACTOR)

    return GarmanKlassYangZhangResult(
        volatility=vol,
        overnight_var=s2_o,
        intraday_var=s2_c,
        rs_var=s2_rs,
    )
