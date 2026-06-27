"""Advanced risk metrics indicators.
Ported from: src/indicators/risk_advanced.rs
"""
import math
from typing import List, Optional

from engine.candle import (
    Candle,
    MaxDrawdownResult,
    SharpeRatioResult,
    SortinoRatioResult,
    VaRResult,
    CVaRResult,
    KellyCriterionResult,
    OmegaRatioResult,
    GarchResult,
    EWMAResult,
    HPFilterResult,
    CornishFisherVaRResult,
    MonteCarloVaRResult,
    BootstrapCIResult,
    HaarDenoiseResult,
    EMDResult,
    SSAResult,
)
from engine.math_utils import closes, highs, lows, mean, std_dev


# ─── Helpers ────────────────────────────────────────────────────────────────


def _compute_returns(candles: List[Candle]) -> List[float]:
    c = closes(candles)
    if len(c) < 2:
        return []
    return [(c[i + 1] - c[i]) / c[i] for i in range(len(c) - 1)]


def _percentile(sorted_data: List[float], p: float) -> float:
    if not sorted_data:
        return 0.0
    idx = p * (len(sorted_data) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return sorted_data[lo]
    return sorted_data[lo] + (sorted_data[hi] - sorted_data[lo]) * (idx - lo)


def _lerp_points(x_vals: List[int], y_vals: List[float], n: int) -> List[float]:
    if not x_vals:
        return [0.0] * n
    out = [0.0] * n
    for i in range(n):
        if i <= x_vals[0]:
            out[i] = y_vals[0]
        elif i >= x_vals[-1]:
            out[i] = y_vals[-1]
        else:
            seg = 0
            for j in range(1, len(x_vals)):
                if i < x_vals[j]:
                    seg = j - 1
                    break
            x0 = float(x_vals[seg])
            x1 = float(x_vals[seg + 1])
            y0 = y_vals[seg]
            y1 = y_vals[seg + 1]
            t = (i - x0) / (x1 - x0)
            out[i] = y0 + t * (y1 - y0)
    return out


def _skewness(data: List[float]) -> float:
    """Adjusted skewness (Fisher definition)."""
    n = float(len(data))
    m = mean(data)
    s = std_dev(data)
    if s == 0.0 or n < 3.0:
        return 0.0
    skew = sum(((x - m) / s) ** 3 for x in data)
    return skew * n / ((n - 1.0) * (n - 2.0))


def _excess_kurtosis(data: List[float]) -> float:
    """Adjusted excess kurtosis."""
    n = float(len(data))
    m = mean(data)
    s = std_dev(data)
    if s == 0.0 or n < 4.0:
        return 0.0
    k4 = sum(((x - m) / s) ** 4 for x in data)
    adj = (n * (n + 1.0) / ((n - 1.0) * (n - 2.0) * (n - 3.0)) * k4
           - 3.0 * (n - 1.0) ** 2 / ((n - 2.0) * (n - 3.0)))
    return adj


# ─── 1. Max Drawdown ───────────────────────────────────────────────────────


def max_drawdown(candles: List[Candle]) -> Optional[MaxDrawdownResult]:
    """Compute maximum drawdown and its duration."""
    c = closes(candles)
    if not c:
        return None
    peak = c[0]
    max_dd = 0.0
    cur_duration = 0
    max_duration = 0
    for price in c[1:]:
        if price > peak:
            peak = price
            cur_duration = 0
        else:
            cur_duration += 1
            dd = (peak - price) / peak if peak > 0 else 0.0
            if dd > max_dd:
                max_dd = dd
            if cur_duration > max_duration:
                max_duration = cur_duration
    return MaxDrawdownResult(max_drawdown=max_dd, max_drawdown_duration=max_duration)


# ─── 2. Sharpe Ratio ───────────────────────────────────────────────────────


def sharpe_ratio(candles: List[Candle]) -> Optional[SharpeRatioResult]:
    """Annualized Sharpe ratio (risk-free rate = 2%/year)."""
    rets = _compute_returns(candles)
    if len(rets) < 2:
        return None
    rf = 0.02 / 252.0
    mr = mean(rets)
    sd = std_dev(rets)
    if sd == 0.0:
        return None
    sr = (mr - rf) / sd * math.sqrt(252.0)
    return SharpeRatioResult(sharpe_ratio=sr, mean_return=mr, volatility=sd)


# ─── 3. Sortino Ratio ─────────────────────────────────────────────────────


def sortino_ratio(candles: List[Candle]) -> Optional[SortinoRatioResult]:
    """Annualized Sortino ratio."""
    rets = _compute_returns(candles)
    if len(rets) < 2:
        return None
    target = 0.02 / 252.0
    mr = mean(rets)
    downside = []
    for r in rets:
        d = r - target
        if d < 0.0:
            downside.append(d * d)
        else:
            downside.append(0.0)
    dd = math.sqrt(mean(downside))
    if dd == 0.0:
        return None
    sr = (mr - target) / dd * math.sqrt(252.0)
    return SortinoRatioResult(sortino_ratio=sr, downside_deviation=dd)


# ─── 4. Value at Risk (Parametric) ────────────────────────────────────────


def value_at_risk(candles: List[Candle]) -> Optional[VaRResult]:
    """Parametric VaR at 95% and 99% confidence."""
    rets = _compute_returns(candles)
    if not rets:
        return None
    m = mean(rets)
    s = std_dev(rets)
    var95 = -(m - 1.645 * s)
    var99 = -(m - 2.326 * s)
    return VaRResult(var_95=var95, var_99=var99)


# ─── 5. CVaR / Expected Shortfall ─────────────────────────────────────────


def conditional_var(candles: List[Candle]) -> Optional[CVaRResult]:
    """Conditional VaR (Expected Shortfall) at 95% and 99%."""
    rets = _compute_returns(candles)
    if not rets:
        return None
    m = mean(rets)
    s = std_dev(rets)
    var95 = -(m - 1.645 * s)
    var99 = -(m - 2.326 * s)
    tail95 = [r for r in rets if r < -var95]
    tail99 = [r for r in rets if r < -var99]
    cvar95 = var95 if not tail95 else -mean(tail95)
    cvar99 = var99 if not tail99 else -mean(tail99)
    return CVaRResult(cvar_95=cvar95, cvar_99=cvar99)


# ─── 6. Kelly Criterion ──────────────────────────────────────────────────


def kelly_criterion(candles: List[Candle]) -> Optional[KellyCriterionResult]:
    """Kelly Criterion optimal bet fraction."""
    rets = _compute_returns(candles)
    if not rets:
        return None
    wins = [r for r in rets if r > 0.0]
    losses = [r for r in rets if r <= 0.0]
    if not wins or not losses:
        return None
    p = len(wins) / len(rets)
    q = 1.0 - p
    avg_win = mean(wins)
    avg_loss = abs(mean(losses))
    if avg_loss == 0.0:
        return None
    b = avg_win / avg_loss
    f = (p * b - q) / b
    return KellyCriterionResult(kelly_fraction=f, win_rate=p, payoff_ratio=b)


# ─── 7. Omega Ratio ──────────────────────────────────────────────────────


def omega_ratio(candles: List[Candle]) -> Optional[OmegaRatioResult]:
    """Omega ratio at threshold 0."""
    rets = _compute_returns(candles)
    if not rets:
        return None
    threshold = 0.0
    gains = 0.0
    losses = 0.0
    for r in rets:
        d = r - threshold
        if d > 0.0:
            gains += d
        else:
            losses += abs(d)
    if losses == 0.0:
        return None
    return OmegaRatioResult(omega=gains / losses)


# ─── 8. GARCH(1,1) ──────────────────────────────────────────────────────


def garch(candles: List[Candle]) -> Optional[GarchResult]:
    """GARCH(1,1) volatility estimation."""
    rets = _compute_returns(candles)
    if len(rets) < 10:
        return None
    v = std_dev(rets) ** 2
    alpha = 0.1
    beta = 0.85
    omega = v * (1.0 - alpha - beta)
    if omega <= 0.0:
        return None
    sigma2 = v
    for r in rets:
        sigma2 = omega + alpha * r * r + beta * sigma2
    vol = math.sqrt(sigma2)
    return GarchResult(
        current_variance=sigma2,
        current_volatility=vol,
        annualized_volatility=vol * math.sqrt(252.0),
        omega=omega,
        alpha=alpha,
        beta=beta,
    )


# ─── 9. EWMA Volatility ─────────────────────────────────────────────────


def ewma_volatility(candles: List[Candle]) -> Optional[EWMAResult]:
    """EWMA volatility estimation (lambda=0.94)."""
    rets = _compute_returns(candles)
    if not rets:
        return None
    lambda_ = 0.94
    sigma2 = std_dev(rets) ** 2
    for r in rets:
        sigma2 = lambda_ * sigma2 + (1.0 - lambda_) * r * r
    vol = math.sqrt(sigma2)
    return EWMAResult(
        current_variance=sigma2,
        current_volatility=vol,
        annualized_volatility=vol * math.sqrt(252.0),
        lambda_=lambda_,
    )


# ─── 10. Hodrick-Prescott Filter ─────────────────────────────────────────


def hp_filter(candles: List[Candle]) -> Optional[HPFilterResult]:
    """Hodrick-Prescott filter via Conjugate Gradient (lambda=6.25 daily)."""
    prices = closes(candles)
    n = len(prices)
    if n < 4:
        return None
    lam = 6.25

    def mat_vec(x: List[float]) -> List[float]:
        ax = [0.0] * n
        for i in range(n):
            val = (1.0 + 6.0 * lam) * x[i]
            if i >= 1:
                val -= 4.0 * lam * x[i - 1]
            if i >= 2:
                val += lam * x[i - 2]
            if i + 1 < n:
                val -= 4.0 * lam * x[i + 1]
            if i + 2 < n:
                val += lam * x[i + 2]
            ax[i] = val
        return ax

    def dot(a: List[float], b: List[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    # CG iteration
    x = list(prices)  # initial guess
    ax = mat_vec(x)
    r = [b - a for b, a in zip(prices, ax)]
    p = list(r)
    rsold = dot(r, r)

    for _ in range(500):
        ap = mat_vec(p)
        pap = dot(p, ap)
        if abs(pap) < 1e-30:
            break
        alpha = rsold / pap
        for i in range(n):
            x[i] += alpha * p[i]
            r[i] -= alpha * ap[i]
        rsnew = dot(r, r)
        if math.sqrt(rsnew) < 1e-10:
            break
        beta = rsnew / rsold
        for i in range(n):
            p[i] = r[i] + beta * p[i]
        rsold = rsnew

    trend = x
    cycle = [p_val - t for p_val, t in zip(prices, trend)]
    lt = trend[-1] if trend else 0.0
    lc = cycle[-1] if cycle else 0.0
    return HPFilterResult(trend=trend, cycle=cycle, last_trend=lt, last_cycle=lc)


# ─── 11. Cornish-Fisher VaR ──────────────────────────────────────────────


def cornish_fisher_var(candles: List[Candle]) -> Optional[CornishFisherVaRResult]:
    """Cornish-Fisher expansion VaR adjusting for skewness and kurtosis."""
    rets = _compute_returns(candles)
    if len(rets) < 20:
        return None
    m = mean(rets)
    s = std_dev(rets)
    skew = _skewness(rets)
    kurt = _excess_kurtosis(rets)

    def cf_adjust(z: float, sk: float, ku: float) -> float:
        return (z + (z * z - 1.0) * sk / 6.0
                + (z ** 3 - 3.0 * z) * ku / 24.0
                - (2.0 * z ** 3 - 5.0 * z) * sk * sk / 36.0)

    z95 = -1.645
    z99 = -2.326
    cf95 = cf_adjust(z95, skew, kurt)
    cf99 = cf_adjust(z99, skew, kurt)
    var95 = -(m + cf95 * s)
    var99 = -(m + cf99 * s)
    return CornishFisherVaRResult(var_95=var95, var_99=var99, skewness=skew, excess_kurtosis=kurt)


# ─── 12. Monte Carlo VaR ─────────────────────────────────────────────────


def monte_carlo_var(candles: List[Candle]) -> Optional[MonteCarloVaRResult]:
    """Monte Carlo simulation VaR (1000 paths, GBM)."""
    rets = _compute_returns(candles)
    if len(rets) < 10:
        return None
    mu = mean(rets)
    sigma = std_dev(rets)
    n_paths = 1000
    n_steps = len(rets)
    dt = 1.0

    # xorshift64 PRNG
    seed = [42]

    def rand_f64() -> float:
        seed[0] ^= (seed[0] << 13) & 0xFFFFFFFFFFFFFFFF
        seed[0] ^= (seed[0] >> 7) & 0xFFFFFFFFFFFFFFFF
        seed[0] ^= (seed[0] << 17) & 0xFFFFFFFFFFFFFFFF
        seed[0] &= 0xFFFFFFFFFFFFFFFF
        return seed[0] / 0xFFFFFFFFFFFFFFFF

    def normal() -> float:
        u1 = max(rand_f64(), 1e-10)
        u2 = rand_f64()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)

    s0 = closes(candles)[-1] if closes(candles) else 1.0
    drift = (mu - 0.5 * sigma * sigma) * dt
    diffusion = sigma * math.sqrt(dt)

    final_prices = []
    for _ in range(n_paths):
        s = s0
        for _ in range(n_steps):
            s *= math.exp(drift + diffusion * normal())
        final_prices.append(s)

    pnl = sorted([p - s0 for p in final_prices])
    var95 = -_percentile(pnl, 0.05)
    var99 = -_percentile(pnl, 0.01)
    return MonteCarloVaRResult(
        var_95=var95,
        var_99=var99,
        mean_simulated_return=mean(final_prices) / s0 - 1.0,
        simulated_paths=n_paths,
    )


# ─── 13. Bootstrap Confidence Interval ───────────────────────────────────


def bootstrap_confidence_interval(candles: List[Candle]) -> Optional[BootstrapCIResult]:
    """Bootstrap 95% CI for mean return (1000 resamples)."""
    rets = _compute_returns(candles)
    if len(rets) < 10:
        return None
    n = len(rets)
    n_boot = 1000

    seed = [12345]

    def rand_f64() -> float:
        seed[0] ^= (seed[0] << 13) & 0xFFFFFFFFFFFFFFFF
        seed[0] ^= (seed[0] >> 7) & 0xFFFFFFFFFFFFFFFF
        seed[0] ^= (seed[0] << 17) & 0xFFFFFFFFFFFFFFFF
        seed[0] &= 0xFFFFFFFFFFFFFFFF
        return seed[0] / 0xFFFFFFFFFFFFFFFF

    boot_means = []
    for _ in range(n_boot):
        sample = []
        for _ in range(n):
            idx = min(int(rand_f64() * n), n - 1)
            sample.append(rets[idx])
        boot_means.append(mean(sample))
    boot_means.sort()

    ci_lo = _percentile(boot_means, 0.025)
    ci_hi = _percentile(boot_means, 0.975)
    return BootstrapCIResult(mean_return=mean(rets), ci_lower=ci_lo, ci_upper=ci_hi)


# ─── 14. Haar Wavelet Denoising ──────────────────────────────────────────


def haar_denoise(candles: List[Candle]) -> Optional[HaarDenoiseResult]:
    """1-level Haar wavelet denoising with soft thresholding."""
    prices = closes(candles)
    n = len(prices)
    if n < 4:
        return None

    x = list(prices)
    if len(x) % 2 != 0:
        x.append(x[-1])
    nn = len(x)
    half = nn // 2
    inv_sqrt2 = 1.0 / math.sqrt(2.0)

    # 1-level Haar decomposition
    approx = [0.0] * half
    detail = [0.0] * half
    for i in range(half):
        approx[i] = (x[2 * i] + x[2 * i + 1]) * inv_sqrt2
        detail[i] = (x[2 * i] - x[2 * i + 1]) * inv_sqrt2

    # Soft threshold
    detail_var = sum(d * d for d in detail)
    sigma_est = math.sqrt(detail_var / half)
    threshold = sigma_est * math.sqrt(2.0 * math.log(nn))

    denoised_detail = [0.0] * half
    for i in range(half):
        if abs(detail[i]) > threshold:
            denoised_detail[i] = math.copysign(abs(detail[i]) - threshold, detail[i])
        else:
            denoised_detail[i] = 0.0

    # Reconstruct
    reconstructed = [0.0] * nn
    for i in range(half):
        reconstructed[2 * i] = (approx[i] + denoised_detail[i]) * inv_sqrt2
        reconstructed[2 * i + 1] = (approx[i] - denoised_detail[i]) * inv_sqrt2

    # SNR
    noise = [a - b for a, b in zip(x, reconstructed)]
    signal_power = sum(v * v for v in x)
    noise_power = sum(v * v for v in noise)
    snr = min(10.0 * math.log10(signal_power / noise_power), 9999.0) if noise_power > 0.0 else 9999.0

    denoised_price = reconstructed[n - 1]
    return HaarDenoiseResult(denoised_price=denoised_price, snr=snr)


# ─── 15. Empirical Mode Decomposition (simplified) ────────────────────────


def empirical_mode_decomposition(candles: List[Candle]) -> Optional[EMDResult]:
    """Simplified EMD: extract one IMF via envelope interpolation."""
    prices = closes(candles)
    n = len(prices)
    if n < 5:
        return None

    max_idx = []
    min_idx = []
    for i in range(1, n - 1):
        if prices[i] > prices[i - 1] and prices[i] > prices[i + 1]:
            max_idx.append(i)
        if prices[i] < prices[i - 1] and prices[i] < prices[i + 1]:
            min_idx.append(i)

    if len(max_idx) < 2 or len(min_idx) < 2:
        return None

    max_vals = [prices[i] for i in max_idx]
    min_vals = [prices[i] for i in min_idx]
    upper = _lerp_points(max_idx, max_vals, n)
    lower = _lerp_points(min_idx, min_vals, n)

    mean_env = [(u + l) / 2.0 for u, l in zip(upper, lower)]
    imf = [p - m for p, m in zip(prices, mean_env)]
    residual = list(mean_env)

    li = imf[-1] if imf else 0.0
    lr = residual[-1] if residual else 0.0
    return EMDResult(imf=imf, residual=residual, last_imf=li, last_residual=lr)


# ─── 16. Singular Spectrum Analysis (simplified) ──────────────────────────


def ssa(candles: List[Candle]) -> Optional[SSAResult]:
    """Simplified SSA: rank-1 approximation via power iteration."""
    prices = closes(candles)
    n = len(prices)
    if n < 6:
        return None
    l = n // 3  # window length
    k = n - l + 1  # number of columns
    if l < 2 or k < 2:
        return None

    # Build trajectory matrix X: l x k
    x = [[0.0] * k for _ in range(l)]
    for i in range(l):
        for j in range(k):
            x[i][j] = prices[i + j]

    # Power iteration on X*X' to get top eigenvector
    v = [1.0] * l
    norm = math.sqrt(sum(vi * vi for vi in v))
    v = [vi / norm for vi in v]

    for _ in range(10):
        # u = X' * v (k-vector)
        u = [0.0] * k
        for j in range(k):
            for i in range(l):
                u[j] += x[i][j] * v[i]
        # w = X * u (l-vector)
        w = [0.0] * l
        for i in range(l):
            for j in range(k):
                w[i] += x[i][j] * u[j]
        norm = math.sqrt(sum(wi * wi for wi in w))
        if norm > 0.0:
            v = [wi / norm for wi in w]

    # Reconstruct trend by rank-1 projection
    trend_sum = [0.0] * n
    trend_count = [0] * n
    for j in range(k):
        coeff = sum(x[i][j] * v[i] for i in range(l))
        for i in range(l):
            trend_sum[i + j] += coeff * v[i]
            trend_count[i + j] += 1

    trend = [s / c if c > 0 else 0.0 for s, c in zip(trend_sum, trend_count)]
    residual = [p - t for p, t in zip(prices, trend)]
    lt = trend[-1] if trend else 0.0
    lr = residual[-1] if residual else 0.0
    return SSAResult(trend=trend, residual=residual, last_trend=lt, last_residual=lr)
