"""GARCH variant indicator functions.
Port of: src/indicators/garch_variants.rs
"""
import math
from typing import List, Optional

from engine.candle import (
    Candle,
    GjrGarchResult,
    EGarchResult,
    Garch21Result,
    ComponentGarchResult,
    ParkinsonVolResult,
    MeilijsonVolResult,
)
from engine.math_utils import closes, variance


# ─── GJR-GARCH(1,1) ─────────────────────────────────────────────────────────


def compute_gjr_garch(candles: List[Candle]) -> Optional[GjrGarchResult]:
    prices = closes(candles)
    if len(prices) < 10:
        return None

    returns = [math.log(prices[i + 1] / prices[i]) for i in range(len(prices) - 1)]
    if not returns:
        return None

    r_var = variance(returns)
    if r_var <= 0.0:
        return None

    alpha = 0.05
    gamma = 0.10
    beta = 0.85
    omega = r_var * (1.0 - alpha - gamma / 2.0 - beta)

    sigma2 = r_var
    for i in range(1, len(returns)):
        r = returns[i - 1]
        indicator = 1.0 if r < 0.0 else 0.0
        sigma2 = omega + alpha * r * r + gamma * r * r * indicator + beta * sigma2
        if not math.isfinite(sigma2) or sigma2 <= 0.0:
            sigma2 = r_var

    current_vol = sigma2 ** 0.5
    leverage = gamma > 0.0

    return GjrGarchResult(
        current_variance=sigma2,
        current_vol=current_vol,
        annualized_vol=current_vol * 252.0 ** 0.5,
        alpha=alpha,
        gamma=gamma,
        beta=beta,
        omega=omega,
        leverage_effect=leverage,
    )


# ─── EGARCH(1,1) ─────────────────────────────────────────────────────────────


def compute_egarch(candles: List[Candle]) -> Optional[EGarchResult]:
    prices = closes(candles)
    if len(prices) < 10:
        return None

    returns = [math.log(prices[i + 1] / prices[i]) for i in range(len(prices) - 1)]
    if not returns:
        return None

    r_var = variance(returns)
    if r_var <= 0.0:
        return None

    omega = 0.01
    alpha = 0.10
    gamma = -0.05
    beta = 0.90
    sqrt_2_over_pi = (2.0 / math.pi) ** 0.5

    ln_sigma2 = math.log(r_var)
    sigma = r_var ** 0.5

    for i in range(1, len(returns)):
        r = returns[i - 1]
        z = r / sigma if sigma > 1e-15 else 0.0
        abs_z = abs(z)

        ln_sigma2 = (
            omega
            + alpha * (abs_z - sqrt_2_over_pi)
            + gamma * z
            + beta * ln_sigma2
        )
        if not math.isfinite(ln_sigma2):
            ln_sigma2 = math.log(r_var)
        sigma = math.exp(ln_sigma2) ** 0.5

    current_vol = sigma
    return EGarchResult(
        log_variance=ln_sigma2,
        current_vol=current_vol,
        annualized_vol=current_vol * 252.0 ** 0.5,
        gamma=gamma,
        omega=omega,
        alpha=alpha,
        beta=beta,
    )


# ─── GARCH(2,1) ──────────────────────────────────────────────────────────────


def compute_garch21(candles: List[Candle]) -> Optional[Garch21Result]:
    prices = closes(candles)
    if len(prices) < 12:
        return None

    returns = [math.log(prices[i + 1] / prices[i]) for i in range(len(prices) - 1)]
    if len(returns) < 2:
        return None

    r_var = variance(returns)
    if r_var <= 0.0:
        return None

    alpha1 = 0.08
    alpha2 = 0.05
    beta = 0.82
    omega = r_var * (1.0 - alpha1 - alpha2 - beta)

    sigma2 = r_var
    for i in range(2, len(returns)):
        r1_sq = returns[i - 1] * returns[i - 1]
        r2_sq = returns[i - 2] * returns[i - 2]

        new_sigma2 = omega + alpha1 * r1_sq + alpha2 * r2_sq + beta * sigma2
        if not math.isfinite(new_sigma2) or new_sigma2 <= 0.0:
            sigma2 = r_var
        else:
            sigma2 = new_sigma2

    current_vol = sigma2 ** 0.5
    return Garch21Result(
        current_variance=sigma2,
        current_vol=current_vol,
        annualized_vol=current_vol * 252.0 ** 0.5,
        alpha1=alpha1,
        alpha2=alpha2,
        beta=beta,
        omega=omega,
    )


# ─── Component GARCH ─────────────────────────────────────────────────────────


def compute_component_garch(candles: List[Candle]) -> Optional[ComponentGarchResult]:
    prices = closes(candles)
    if len(prices) < 20:
        return None

    returns = [math.log(prices[i + 1] / prices[i]) for i in range(len(prices) - 1)]
    if not returns:
        return None

    omega_bar = variance(returns)
    if omega_bar <= 0.0:
        return None

    rho = 0.95
    phi = 0.05
    alpha = 0.05
    beta = 0.85

    q = omega_bar
    sigma2 = omega_bar

    for i in range(1, len(returns)):
        r = returns[i - 1]
        r_sq = r * r

        # Long-run component
        q = omega_bar + rho * (q - omega_bar) + phi * (r_sq - sigma2)
        if not math.isfinite(q) or q <= 0.0:
            q = omega_bar

        # Short-run component
        sigma2 = q + alpha * (r_sq - q) + beta * (sigma2 - q)
        if not math.isfinite(sigma2) or sigma2 <= 0.0:
            sigma2 = omega_bar

    current_vol = sigma2 ** 0.5
    return ComponentGarchResult(
        long_run_variance=omega_bar,
        current_variance=sigma2,
        current_vol=current_vol,
        annualized_vol=current_vol * 252.0 ** 0.5,
        alpha=alpha,
        beta=beta,
        rho=rho,
        phi=phi,
    )


# ─── Parkinson Realized Volatility ───────────────────────────────────────────


def compute_parkinson_vol(candles: List[Candle]) -> Optional[ParkinsonVolResult]:
    if not candles:
        return None
    ln2 = math.log(2.0)
    n = float(len(candles))

    total = 0.0
    for c in candles:
        h = float(c.high)
        l = float(c.low)
        if h > 0.0 and l > 0.0 and h >= l:
            ln_hl = math.log(h / l)
            total += ln_hl * ln_hl

    variance_est = total / (4.0 * n * ln2)
    if variance_est < 0.0:
        return None
    vol = variance_est ** 0.5

    return ParkinsonVolResult(
        volatility=vol,
        annualized_vol=vol * 252.0 ** 0.5,
    )


# ─── Meilijson (1980) Volatility ─────────────────────────────────────────────


def compute_meilijson_vol(candles: List[Candle]) -> Optional[MeilijsonVolResult]:
    if not candles:
        return None
    ln2 = math.log(2.0)
    n = float(len(candles))

    total = 0.0
    for c in candles:
        h = float(c.high)
        l = float(c.low)
        o = float(c.open)
        cl = float(c.close)
        if h > 0.0 and l > 0.0 and h >= l:
            range_term = (h - l) ** 2 / (4.0 * ln2)
            body_term = ((2.0 * ln2 - 1.0) / ln2) * (cl - o) ** 2
            total += range_term - body_term

    variance_est = total / n
    if variance_est < 0.0:
        return None
    vol = variance_est ** 0.5

    return MeilijsonVolResult(
        volatility=vol,
        annualized_vol=vol * 252.0 ** 0.5,
    )
