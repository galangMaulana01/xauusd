"""Statistical tests for time series analysis.
Replaces: src/indicators/statistical_tests.rs
"""
from dataclasses import dataclass, field
from typing import List, Optional

from engine.candle import Candle
from engine.math_utils import closes, highs, lows, mean, std_dev, variance


# ─── Result Dataclasses ──────────────────────────────────────────────────────


@dataclass
class JarqueBeraResult:
    jb_statistic: float = 0.0
    skewness: float = 0.0
    kurtosis: float = 0.0
    is_normal: bool = False


@dataclass
class LjungBoxResult:
    q_statistic: float = 0.0
    lags: int = 0
    critical_value: float = 0.0
    has_autocorrelation: bool = False


@dataclass
class RunsTestResult:
    z_statistic: float = 0.0
    observed_runs: int = 0
    expected_runs: float = 0.0
    is_random: bool = False


@dataclass
class CusumResult:
    cusum_values: List[float] = field(default_factory=list)
    max_cusum: float = 0.0
    change_point_index: int = 0


@dataclass
class AdfResult:
    test_statistic: float = 0.0
    beta: float = 0.0
    lag_order: int = 0
    is_stationary: bool = False


@dataclass
class KpssResult:
    eta: float = 0.0
    bandwidth: int = 0
    is_stationary: bool = False


@dataclass
class PacfResult:
    pacf_values: List[float] = field(default_factory=list)
    max_lag: int = 0


# ─── Helper Functions ────────────────────────────────────────────────────────


def _autocorrelation(data: List[float], k: int) -> float:
    """Compute sample autocorrelation at lag k."""
    n = len(data)
    if k >= n or n < 2:
        return 0.0
    m = mean(data)
    denom = sum((v - m) ** 2 for v in data)
    if denom == 0.0:
        return 0.0
    num = sum((data[i] - m) * (data[i + k] - m) for i in range(n - k))
    return num / denom


def _solve_linear_system(a: List[float], b: List[float], n: int) -> List[float]:
    """Solve a linear system Ax = b via Gaussian elimination with partial pivoting.
    A is n x n stored as a flat list, b is length n. Returns x.
    """
    # Work on copies
    a = list(a)
    b = list(b)

    # Forward elimination with partial pivoting
    for col in range(n):
        # Find pivot
        max_val = abs(a[col * n + col])
        max_row = col
        for row in range(col + 1, n):
            if abs(a[row * n + col]) > max_val:
                max_val = abs(a[row * n + col])
                max_row = row
        # Swap rows
        if max_row != col:
            for j in range(n):
                a[col * n + j], a[max_row * n + j] = a[max_row * n + j], a[col * n + j]
            b[col], b[max_row] = b[max_row], b[col]
        pivot = a[col * n + col]
        if abs(pivot) < 1e-15:
            continue
        # Eliminate below
        for row in range(col + 1, n):
            factor = a[row * n + col] / pivot
            for j in range(col, n):
                a[row * n + j] -= factor * a[col * n + j]
            b[row] -= factor * b[col]

    # Back substitution
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = b[i]
        for j in range(i + 1, n):
            s -= a[i * n + j] * x[j]
        diag = a[i * n + i]
        x[i] = 0.0 if abs(diag) < 1e-15 else s / diag
    return x


# ─── Test 1: Jarque-Bera Test for Normality ─────────────────────────────────


def compute_jarque_bera(candles: List[Candle]) -> Optional[JarqueBeraResult]:
    """Jarque-Bera test for normality of returns.

    JB = (n/6) * (S^2 + (K^2)/4)
    where S = sample skewness, K = sample excess kurtosis.
    Reject normality at 5% if JB > 6.0 (chi2(2, 0.95) ≈ 5.991).
    """
    p = closes(candles)
    if len(p) < 20:
        return None
    returns = [(p[i + 1] - p[i]) / p[i] for i in range(len(p) - 1)]
    n = len(returns)
    if n < 20:
        return None
    m = mean(returns)
    sd = std_dev(returns)
    if sd == 0.0:
        return None
    # Sample skewness: n/((n-1)*(n-2)) * sum(((xi-m)/s)^3)
    skew = (n / ((n - 1) * (n - 2))) * sum(((v - m) / sd) ** 3 for v in returns)
    # Sample excess kurtosis (biased estimator for JB): (1/n)*sum(((xi-m)/s)^4) - 3
    kurt = sum(((v - m) / sd) ** 4 for v in returns) / n - 3.0
    jb = (n / 6.0) * (skew * skew + (kurt * kurt) / 4.0)
    # chi2(2, 0.95) ≈ 5.991, use 6.0 as stated
    is_normal = jb <= 6.0
    return JarqueBeraResult(
        jb_statistic=jb,
        skewness=skew,
        kurtosis=kurt,
        is_normal=is_normal,
    )


# ─── Test 2: Ljung-Box Test for Autocorrelation ─────────────────────────────


def compute_ljung_box(candles: List[Candle]) -> Optional[LjungBoxResult]:
    """Ljung-Box test for autocorrelation in returns.

    Q(m) = n(n+2) * sum(r[k]^2 / (n-k), k=1..m)
    m = min(10, n/5)
    Critical value approximation: chi2(m, 0.05) ≈ m + 2*sqrt(2*m)
    """
    p = closes(candles)
    if len(p) < 15:
        return None
    returns = [(p[i + 1] - p[i]) / p[i] for i in range(len(p) - 1)]
    n = len(returns)
    if n < 15:
        return None
    m = min(10, n // 5)
    if m == 0:
        return None
    nf = float(n)
    q = 0.0
    for k in range(1, m + 1):
        r_k = _autocorrelation(returns, k)
        q += r_k * r_k / (nf - k)
    q *= nf * (nf + 2.0)
    mf = float(m)
    # Rough chi2(m, 0.05) approximation
    critical_value = mf + 2.0 * (2.0 * mf) ** 0.5
    has_autocorrelation = q > critical_value
    return LjungBoxResult(
        q_statistic=q,
        lags=m,
        critical_value=critical_value,
        has_autocorrelation=has_autocorrelation,
    )


# ─── Test 3: Runs Test for Randomness ───────────────────────────────────────


def compute_runs_test(candles: List[Candle]) -> Optional[RunsTestResult]:
    """Runs test for randomness of return signs.

    A run is a maximal consecutive sequence of same-sign returns.
    Expected runs: E[R] = 2*n_pos*n_neg / n + 1
    Std of runs: sqrt(2*n_pos*n_neg*(2*n_pos*n_neg - n) / (n^2*(n-1)))
    Z = (observed - expected) / std
    Reject randomness at 5% if |Z| >= 1.96
    """
    p = closes(candles)
    if len(p) < 10:
        return None
    returns = [(p[i + 1] - p[i]) / p[i] for i in range(len(p) - 1)]
    if len(returns) < 5:
        return None
    # Filter out zero returns for the runs test
    signs = []
    for r in returns:
        if r > 0.0:
            signs.append(1)
        elif r < 0.0:
            signs.append(-1)
    n = len(signs)
    if n < 5:
        return None
    n_pos = sum(1 for s in signs if s == 1)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    # Count runs
    observed_runs = 1
    for i in range(1, n):
        if signs[i] != signs[i - 1]:
            observed_runs += 1
    nf = float(n)
    np_ = float(n_pos)
    nn = float(n_neg)
    expected_runs = 2.0 * np_ * nn / nf + 1.0
    numerator = 2.0 * np_ * nn * (2.0 * np_ * nn - nf)
    denominator = nf * nf * (nf - 1.0)
    if denominator <= 0.0 or numerator <= 0.0:
        return None
    std_runs = (numerator / denominator) ** 0.5
    z = (float(observed_runs) - expected_runs) / std_runs
    is_random = abs(z) < 1.96
    return RunsTestResult(
        z_statistic=z,
        observed_runs=observed_runs,
        expected_runs=expected_runs,
        is_random=is_random,
    )


# ─── Test 4: CUSUM (Cumulative Sum) ─────────────────────────────────────────


def compute_cusum(candles: List[Candle]) -> Optional[CusumResult]:
    """CUSUM test for detecting structural breaks / change points.

    Forward CUSUM: S[t] = sum(r[i] - mean(r), i=0..t)
    Returns the full CUSUM series (last portion), the max |S[t]| and its index.
    """
    p = closes(candles)
    if len(p) < 10:
        return None
    returns = [(p[i + 1] - p[i]) / p[i] for i in range(len(p) - 1)]
    if len(returns) < 5:
        return None
    m = mean(returns)
    n = len(returns)
    # Build full CUSUM series
    cusum = []
    cum = 0.0
    for i in range(n):
        cum += returns[i] - m
        cusum.append(cum)
    # Find max |S[t]| and its index
    max_abs = 0.0
    max_idx = 0
    for i, val in enumerate(cusum):
        abs_val = abs(val)
        if abs_val > max_abs:
            max_abs = abs_val
            max_idx = i
    # Return last portion of CUSUM (up to 20 values) for inspection
    display_count = min(20, len(cusum))
    cusum_values = cusum[len(cusum) - display_count:]
    return CusumResult(
        cusum_values=cusum_values,
        max_cusum=max_abs,
        change_point_index=max_idx,
    )


# ─── Test 5: Augmented Dickey-Fuller (simplified) ───────────────────────────


def compute_adf(candles: List[Candle]) -> Optional[AdfResult]:
    """Simplified Augmented Dickey-Fuller test for unit root / stationarity.

    Regress: delta_y[t] = alpha + beta*y[t-1] + sum(gamma[i]*delta_y[t-i], i=1..p)
    p = floor(12 * (n/100)^0.25)
    Test statistic = t-stat of beta
    Critical values: -3.45 (1%), -2.87 (5%), -2.57 (10%)
    """
    p = closes(candles)
    if len(p) < 30:
        return None
    n_raw = len(p)
    # Lag order: p_lag = floor(12*(n/100)^0.25)
    p_lag = int((12.0 * (n_raw / 100.0) ** 0.25))
    p_lag = max(1, min(p_lag, 12))
    # We need at least p_lag + 2 observations
    if n_raw < p_lag + 3:
        return None
    # Compute first differences: delta_y[t] = y[t] - y[t-1]
    delta_y = [p[i + 1] - p[i] for i in range(len(p) - 1)]
    # Observations available: from index p_lag to delta_y.len()-1 (inclusive)
    n_obs = len(delta_y) - p_lag
    if n_obs < 5:
        return None
    k = 1 + 1 + p_lag  # intercept + lagged level + p lagged differences
    # Build X matrix (n_obs x k) and y vector (n_obs)
    x_data = [0.0] * (n_obs * k)
    y_data = [0.0] * n_obs
    for i in range(n_obs):
        t = i + p_lag
        y_data[i] = delta_y[t]
        row = i * k
        x_data[row] = 1.0            # intercept
        x_data[row + 1] = p[t]       # lagged level y[t-1] = p[t]
        for j in range(p_lag):
            x_data[row + 2 + j] = delta_y[t - 1 - j]
    # OLS: Compute X'X and X'y
    xtx = [0.0] * (k * k)
    xty = [0.0] * k
    for i in range(n_obs):
        row = i * k
        for c1 in range(k):
            xty[c1] += x_data[row + c1] * y_data[i]
            for c2 in range(k):
                xtx[c1 * k + c2] += x_data[row + c1] * x_data[row + c2]
    # Solve X'X * beta = X'y
    beta_hat = _solve_linear_system(xtx, xty, k)
    # beta_hat[1] is the coefficient on the lagged level (our beta of interest)
    beta = beta_hat[1]
    # Compute residuals and standard error of beta
    rss = 0.0
    for i in range(n_obs):
        row = i * k
        fitted = 0.0
        for c in range(k):
            fitted += x_data[row + c] * beta_hat[c]
        resid = y_data[i] - fitted
        rss += resid * resid
    df = n_obs - k
    if df == 0:
        return None
    sigma2 = rss / df
    # Standard error of beta_hat[1] = sqrt(sigma2 * (X'X)^{-1}[1,1])
    # Re-build X'X and solve for unit vector
    xtx2 = [0.0] * (k * k)
    for i in range(n_obs):
        row = i * k
        for c1 in range(k):
            for c2 in range(k):
                xtx2[c1 * k + c2] += x_data[row + c1] * x_data[row + c2]
    # Compute inverse diagonal via solving for unit vector
    rhs = [0.0] * k
    rhs[1] = 1.0
    inv_col = _solve_linear_system(list(xtx2), list(rhs), k)
    var_beta = sigma2 * inv_col[1]
    if var_beta <= 0.0:
        return None
    se_beta = var_beta ** 0.5
    t_stat = beta / se_beta
    # Critical value at 5%: -2.87
    is_stationary = t_stat < -2.87
    return AdfResult(
        test_statistic=t_stat,
        beta=beta,
        lag_order=p_lag,
        is_stationary=is_stationary,
    )


# ─── Test 6: KPSS Test (trend stationarity) ─────────────────────────────────


def compute_kpss(candles: List[Candle]) -> Optional[KpssResult]:
    """KPSS test for trend stationarity.

    S[t] = sum(e[i], i=1..t) where e[i] = y[i] - mean(y) - trend*i
    eta = (1/n^2) * sum(S[t]^2, t=1..n)
    Newey-West bandwidth: l = floor(4*(n/100)^(2/9))
    Reject stationarity at 5% if eta > 0.463
    """
    p = closes(candles)
    n = len(p)
    if n < 20:
        return None
    nf = float(n)
    mean_p = mean(p)
    # Detrend: e[i] = y[i] - mean(y) - trend_coeff * i
    # Compute trend coefficient via OLS: y[i] = a + b*i + e[i]
    indices = [float(i) for i in range(n)]
    mean_idx = sum(indices) / nf
    num = 0.0
    den = 0.0
    for i in range(n):
        num += (indices[i] - mean_idx) * (p[i] - mean_p)
        den += (indices[i] - mean_idx) ** 2
    b = 0.0 if den == 0.0 else num / den
    a = mean_p - b * mean_idx
    # Residuals: e[i] = y[i] - a - b*i
    e = [p[i] - a - b * indices[i] for i in range(n)]
    # Partial sums: S[t] = sum(e[0..=t])
    s = []
    cum = 0.0
    for i in range(n):
        cum += e[i]
        s.append(cum)
    # Newey-West bandwidth
    l = int((4.0 * (nf / 100.0) ** (2.0 / 9.0)))
    l = max(1, l)
    # Compute long-run variance of e using Bartlett kernel (Newey-West)
    gamma0 = sum(v * v for v in e) / nf
    lrv = gamma0
    for j in range(1, min(l, n - 1) + 1):
        weight = 1.0 - j / (l + 1.0)
        gamma_j = sum(e[i] * e[i + j] for i in range(n - j)) / nf
        lrv += 2.0 * weight * gamma_j
    # eta = (1/n^2) * sum(S[t]^2)
    sum_s2 = sum(v * v for v in s)
    eta = sum_s2 / (nf * nf * max(lrv, 1e-30))
    # Critical value at 5%: 0.463
    is_stationary = eta <= 0.463
    return KpssResult(
        eta=eta,
        bandwidth=l,
        is_stationary=is_stationary,
    )


# ─── Test 7: Partial Autocorrelation Function (PACF) ────────────────────────


def compute_pacf(candles: List[Candle]) -> Optional[PacfResult]:
    """Partial Autocorrelation Function via Durbin-Levinson recursion.

    phi[1,1] = r[1]
    phi[k,k] = (r[k] - sum(phi[k-1,j]*r[k-j], j=1..k-1))
                / (1 - sum(phi[k-1,j]*r[j], j=1..k-1))
    phi[k,j] = phi[k-1,j] - phi[k,k]*phi[k-1,k-j]
    Returns PACF values for lags 1..min(20, n/4)
    """
    p = closes(candles)
    if len(p) < 15:
        return None
    returns = [(p[i + 1] - p[i]) / p[i] for i in range(len(p) - 1)]
    n = len(returns)
    if n < 10:
        return None
    max_lag = min(20, n // 4)
    if max_lag == 0:
        return None
    # Precompute autocorrelations r[0..=max_lag]
    r = [_autocorrelation(returns, k) for k in range(max_lag + 1)]
    # Durbin-Levinson recursion
    # pacf_vals[0] unused, pacf_vals[k] = phi[k,k]
    pacf_vals = [0.0] * (max_lag + 1)
    phi_prev = []  # phi[k-1, 1..k-1]
    for k in range(1, max_lag + 1):
        # Compute numerator: r[k] - sum(phi_prev[j-1]*r[k-j], j=1..k-1)
        num = r[k]
        for j in range(1, k):
            if j - 1 < len(phi_prev) and k - j < len(r):
                num -= phi_prev[j - 1] * r[k - j]
        # Compute denominator: 1 - sum(phi_prev[j-1]*r[j], j=1..k-1)
        den = 1.0
        for j in range(1, k):
            if j - 1 < len(phi_prev) and j < len(r):
                den -= phi_prev[j - 1] * r[j]
        phi_kk = 0.0 if abs(den) < 1e-15 else num / den
        pacf_vals[k] = phi_kk
        # Update phi for next iteration: phi[k, j] = phi[k-1, j] - phi_kk * phi[k-1, k-j]
        phi_new = [0.0] * k
        for j in range(1, k):
            if j - 1 < len(phi_prev):
                phi_new[j - 1] = phi_prev[j - 1] - phi_kk * phi_prev[k - 1 - j]
        phi_new[k - 1] = phi_kk  # phi[k, k]
        phi_prev = phi_new
    pacf_values = [pacf_vals[k] for k in range(1, max_lag + 1)]
    return PacfResult(
        pacf_values=pacf_values,
        max_lag=max_lag,
    )
