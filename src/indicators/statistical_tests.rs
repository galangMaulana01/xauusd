use crate::math::helpers::*;
use crate::math::structs::Candle;
use serde::Serialize;

// ─── Result Structs ──────────────────────────────────────────────────────────

#[derive(Clone, Default, Serialize)]
pub struct JarqueBeraResult {
    pub jb_statistic: f64,
    pub skewness: f64,
    pub kurtosis: f64,
    pub is_normal: bool,
}

#[derive(Clone, Default, Serialize)]
pub struct LjungBoxResult {
    pub q_statistic: f64,
    pub lags: usize,
    pub critical_value: f64,
    pub has_autocorrelation: bool,
}

#[derive(Clone, Default, Serialize)]
pub struct RunsTestResult {
    pub z_statistic: f64,
    pub observed_runs: usize,
    pub expected_runs: f64,
    pub is_random: bool,
}

#[derive(Clone, Default, Serialize)]
pub struct CusumResult {
    pub cusum_values: Vec<f64>,
    pub max_cusum: f64,
    pub change_point_index: usize,
}

#[derive(Clone, Default, Serialize)]
pub struct AdfResult {
    pub test_statistic: f64,
    pub beta: f64,
    pub lag_order: usize,
    pub is_stationary: bool,
}

#[derive(Clone, Default, Serialize)]
pub struct KpssResult {
    pub eta: f64,
    pub bandwidth: usize,
    pub is_stationary: bool,
}

#[derive(Clone, Default, Serialize)]
pub struct PacfResult {
    pub pacf_values: Vec<f64>,
    pub max_lag: usize,
}

// ─── Helper Functions ────────────────────────────────────────────────────────

/// Compute sample autocorrelation at lag k
fn autocorrelation(data: &[f64], k: usize) -> f64 {
    let n = data.len();
    if k >= n || n < 2 {
        return 0.0;
    }
    let m = mean(data);
    let denom: f64 = data.iter().map(|&v| (v - m).powi(2)).sum();
    if denom == 0.0 {
        return 0.0;
    }
    let num: f64 = (0..(n - k)).map(|i| (data[i] - m) * (data[i + k] - m)).sum();
    num / denom
}

/// Solve a linear system Ax = b via Gaussian elimination with partial pivoting.
/// A is n x n stored as a flat Vec, b is length n. Returns x.
fn solve_linear_system(a: &mut [f64], b: &mut [f64], n: usize) -> Vec<f64> {
    // Forward elimination with partial pivoting
    for col in 0..n {
        // Find pivot
        let mut max_val = a[col * n + col].abs();
        let mut max_row = col;
        for row in (col + 1)..n {
            if a[row * n + col].abs() > max_val {
                max_val = a[row * n + col].abs();
                max_row = row;
            }
        }
        // Swap rows
        if max_row != col {
            for j in 0..n {
                a.swap(col * n + j, max_row * n + j);
            }
            b.swap(col, max_row);
        }
        let pivot = a[col * n + col];
        if pivot.abs() < 1e-15 {
            continue;
        }
        // Eliminate below
        for row in (col + 1)..n {
            let factor = a[row * n + col] / pivot;
            for j in col..n {
                a[row * n + j] -= factor * a[col * n + j];
            }
            b[row] -= factor * b[col];
        }
    }
    // Back substitution
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = b[i];
        for j in (i + 1)..n {
            sum -= a[i * n + j] * x[j];
        }
        let diag = a[i * n + i];
        x[i] = if diag.abs() < 1e-15 { 0.0 } else { sum / diag };
    }
    x
}

// ─── Test 1: Jarque-Bera Test for Normality ─────────────────────────────────

/// Jarque-Bera test for normality of returns.
///
/// JB = (n/6) * (S^2 + (K^2)/4)
/// where S = sample skewness, K = sample excess kurtosis.
/// Reject normality at 5% if JB > 6.0 (chi2(2, 0.95) ≈ 5.991).
pub fn compute_jarque_bera(candles: &[Candle]) -> Option<JarqueBeraResult> {
    let p = closes(candles);
    if p.len() < 20 {
        return None;
    }
    let returns: Vec<f64> = p.windows(2).map(|w| (w[1] - w[0]) / w[0]).collect();
    let n = returns.len() as f64;
    if n < 20.0 {
        return None;
    }
    let m = mean(&returns);
    let sd = std_dev(&returns);
    if sd == 0.0 {
        return None;
    }
    // Sample skewness: n/((n-1)*(n-2)) * sum(((xi-m)/s)^3)
    let skew = (n / ((n - 1.0) * (n - 2.0)))
        * returns
            .iter()
            .map(|&v| ((v - m) / sd).powi(3))
            .sum::<f64>();
    // Sample excess kurtosis (using population kurtosis formula, then subtract 3)
    // Using the biased estimator for JB: (1/n)*sum(((xi-m)/s)^4) - 3
    let kurt = returns
        .iter()
        .map(|&v| ((v - m) / sd).powi(4))
        .sum::<f64>()
        / n
        - 3.0;
    let jb = (n / 6.0) * (skew * skew + (kurt * kurt) / 4.0);
    // chi2(2, 0.95) ≈ 5.991, use 6.0 as stated
    let is_normal = jb <= 6.0;
    Some(JarqueBeraResult {
        jb_statistic: jb,
        skewness: skew,
        kurtosis: kurt,
        is_normal,
    })
}

// ─── Test 2: Ljung-Box Test for Autocorrelation ─────────────────────────────

/// Ljung-Box test for autocorrelation in returns.
///
/// Q(m) = n(n+2) * sum(r[k]^2 / (n-k), k=1..m)
/// m = min(10, n/5)
/// Critical value approximation: chi2(m, 0.05) ≈ m + 2*sqrt(2*m)
pub fn compute_ljung_box(candles: &[Candle]) -> Option<LjungBoxResult> {
    let p = closes(candles);
    if p.len() < 15 {
        return None;
    }
    let returns: Vec<f64> = p.windows(2).map(|w| (w[1] - w[0]) / w[0]).collect();
    let n = returns.len();
    if n < 15 {
        return None;
    }
    let m = 10.min(n / 5);
    if m == 0 {
        return None;
    }
    let nf = n as f64;
    let mut q = 0.0;
    for k in 1..=m {
        let r_k = autocorrelation(&returns, k);
        q += r_k * r_k / (nf - k as f64);
    }
    q *= nf * (nf + 2.0);
    let mf = m as f64;
    // Rough chi2(m, 0.05) approximation
    let critical_value = mf + 2.0 * (2.0 * mf).sqrt();
    let has_autocorrelation = q > critical_value;
    Some(LjungBoxResult {
        q_statistic: q,
        lags: m,
        critical_value,
        has_autocorrelation,
    })
}

// ─── Test 3: Runs Test for Randomness ───────────────────────────────────────

/// Runs test for randomness of return signs.
///
/// A run is a maximal consecutive sequence of same-sign returns.
/// Expected runs: E[R] = 2*n_pos*n_neg / n + 1
/// Std of runs: sqrt(2*n_pos*n_neg*(2*n_pos*n_neg - n) / (n^2*(n-1)))
/// Z = (observed - expected) / std
/// Reject randomness at 5% if |Z| >= 1.96
pub fn compute_runs_test(candles: &[Candle]) -> Option<RunsTestResult> {
    let p = closes(candles);
    if p.len() < 10 {
        return None;
    }
    let returns: Vec<f64> = p.windows(2).map(|w| (w[1] - w[0]) / w[0]).collect();
    if returns.len() < 5 {
        return None;
    }
    // Filter out zero returns for the runs test
    let signs: Vec<i32> = returns
        .iter()
        .map(|&r| if r > 0.0 { 1 } else if r < 0.0 { -1 } else { 0 })
        .filter(|&s| s != 0)
        .collect();
    let n = signs.len();
    if n < 5 {
        return None;
    }
    let n_pos = signs.iter().filter(|&&s| s == 1).count();
    let n_neg = n - n_pos;
    if n_pos == 0 || n_neg == 0 {
        return None;
    }
    // Count runs
    let mut observed_runs: usize = 1;
    for i in 1..n {
        if signs[i] != signs[i - 1] {
            observed_runs += 1;
        }
    }
    let nf = n as f64;
    let np = n_pos as f64;
    let nn = n_neg as f64;
    let expected_runs = 2.0 * np * nn / nf + 1.0;
    let numerator = 2.0 * np * nn * (2.0 * np * nn - nf);
    let denominator = nf * nf * (nf - 1.0);
    let std_runs = if denominator > 0.0 && numerator > 0.0 {
        (numerator / denominator).sqrt()
    } else {
        return None;
    };
    let z = (observed_runs as f64 - expected_runs) / std_runs;
    let is_random = z.abs() < 1.96;
    Some(RunsTestResult {
        z_statistic: z,
        observed_runs,
        expected_runs,
        is_random,
    })
}

// ─── Test 4: CUSUM (Cumulative Sum) ─────────────────────────────────────────

/// CUSUM test for detecting structural breaks / change points.
///
/// Forward CUSUM: S[t] = sum(r[i] - mean(r), i=0..t)
/// Returns the full CUSUM series (last portion), the max |S[t]| and its index.
pub fn compute_cusum(candles: &[Candle]) -> Option<CusumResult> {
    let p = closes(candles);
    if p.len() < 10 {
        return None;
    }
    let returns: Vec<f64> = p.windows(2).map(|w| (w[1] - w[0]) / w[0]).collect();
    if returns.len() < 5 {
        return None;
    }
    let m = mean(&returns);
    let n = returns.len();
    // Build full CUSUM series
    let mut cusum = Vec::with_capacity(n);
    let mut cum = 0.0;
    for i in 0..n {
        cum += returns[i] - m;
        cusum.push(cum);
    }
    // Find max |S[t]| and its index
    let mut max_abs = 0.0f64;
    let mut max_idx = 0usize;
    for (i, &val) in cusum.iter().enumerate() {
        let abs_val = val.abs();
        if abs_val > max_abs {
            max_abs = abs_val;
            max_idx = i;
        }
    }
    // Return last portion of CUSUM (up to 20 values) for inspection
    let display_count = 20.min(cusum.len());
    let cusum_values = cusum[cusum.len() - display_count..].to_vec();
    Some(CusumResult {
        cusum_values,
        max_cusum: max_abs,
        change_point_index: max_idx,
    })
}

// ─── Test 5: Augmented Dickey-Fuller (simplified) ───────────────────────────

/// Simplified Augmented Dickey-Fuller test for unit root / stationarity.
///
/// Regress: delta_y[t] = alpha + beta*y[t-1] + sum(gamma[i]*delta_y[t-i], i=1..p)
/// p = floor(12 * (n/100)^0.25)
/// Test statistic = t-stat of beta
/// Critical values: -3.45 (1%), -2.87 (5%), -2.57 (10%)
pub fn compute_adf(candles: &[Candle]) -> Option<AdfResult> {
    let p = closes(candles);
    if p.len() < 30 {
        return None;
    }
    let n_raw = p.len();
    // Lag order: p = floor(12*(n/100)^0.25)
    let p_lag = (12.0 * (n_raw as f64 / 100.0).powf(0.25)).floor() as usize;
    let p_lag = p_lag.max(1).min(12);
    // We need at least p_lag + 2 observations
    if n_raw < p_lag + 3 {
        return None;
    }
    // Compute first differences: delta_y[t] = y[t] - y[t-1]
    let delta_y: Vec<f64> = p.windows(2).map(|w| w[1] - w[0]).collect();
    // Observations available: from index p_lag to delta_y.len()-1 (inclusive)
    // For each t in [p_lag..delta_y.len()):
    //   dependent: delta_y[t]
    //   regressors: [1, p[t+1] (lagged level), delta_y[t-1], ..., delta_y[t-p_lag]]
    // Note: y index = t+1 in original, y[t] = p[t+1] in the price array
    // Actually let's be careful:
    //   delta_y[t] corresponds to price change from p[t] to p[t+1]
    //   y[t-1] in the regression corresponds to p[t] (the lagged level)
    //   delta_y[t-i] corresponds to delta_y[t-i]
    // So for t in [p_lag..delta_y.len()):
    //   dep = delta_y[t]
    //   regressors = [1, p[t], delta_y[t-1], ..., delta_y[t-p_lag]]
    let n_obs = delta_y.len() - p_lag;
    if n_obs < 5 {
        return None;
    }
    let k = 1 + 1 + p_lag; // intercept + lagged level + p lagged differences
    // Build X matrix (n_obs x k) and y vector (n_obs)
    let mut x_data = vec![0.0f64; n_obs * k];
    let mut y_data = vec![0.0f64; n_obs];
    for i in 0..n_obs {
        let t = i + p_lag;
        y_data[i] = delta_y[t];
        let row = i * k;
        x_data[row] = 1.0;           // intercept
        x_data[row + 1] = p[t];      // lagged level y[t-1] = p[t] (since delta_y[t] = p[t+1]-p[t])
        for j in 0..p_lag {
            x_data[row + 2 + j] = delta_y[t - 1 - j];
        }
    }
    // OLS: beta_hat = (X'X)^{-1} X'y
    // Compute X'X and X'y
    let mut xtx = vec![0.0f64; k * k];
    let mut xty = vec![0.0f64; k];
    for i in 0..n_obs {
        let row = i * k;
        for c1 in 0..k {
            xty[c1] += x_data[row + c1] * y_data[i];
            for c2 in 0..k {
                xtx[c1 * k + c2] += x_data[row + c1] * x_data[row + c2];
            }
        }
    }
    // Solve X'X * beta = X'y
    let beta_hat = solve_linear_system(&mut xtx, &mut xty, k);
    // beta_hat[1] is the coefficient on the lagged level (our beta of interest)
    let beta = beta_hat[1];
    // Compute residuals and standard error of beta
    let mut rss = 0.0f64;
    for i in 0..n_obs {
        let row = i * k;
        let mut fitted = 0.0;
        for c in 0..k {
            fitted += x_data[row + c] * beta_hat[c];
        }
        let resid = y_data[i] - fitted;
        rss += resid * resid;
    }
    let df = n_obs - k;
    if df == 0 {
        return None;
    }
    let sigma2 = rss / df as f64;
    // Standard error of beta_hat[1] = sqrt(sigma2 * (X'X)^{-1}[1,1])
    // We need the diagonal of (X'X)^{-1}. Re-solve with identity columns.
    // For simplicity, re-invert or use the fact that we already have X'X decomposed.
    // Let's re-build X'X and invert column by column.
    // Rebuild X'X
    let mut xtx2 = vec![0.0f64; k * k];
    for i in 0..n_obs {
        let row = i * k;
        for c1 in 0..k {
            for c2 in 0..k {
                xtx2[c1 * k + c2] += x_data[row + c1] * x_data[row + c2];
            }
        }
    }
    // Compute inverse diagonal via solving for unit vectors
    // We only need [1,1] element of inverse, so solve X'X * e = unit_vec_1
    let mut rhs = vec![0.0f64; k];
    rhs[1] = 1.0;
    let inv_col = solve_linear_system(&mut xtx2.clone(), &mut rhs, k);
    let var_beta = sigma2 * inv_col[1];
    let se_beta = if var_beta > 0.0 { var_beta.sqrt() } else { return None };
    let t_stat = beta / se_beta;
    // Critical value at 5%: -2.87
    let is_stationary = t_stat < -2.87;
    Some(AdfResult {
        test_statistic: t_stat,
        beta,
        lag_order: p_lag,
        is_stationary,
    })
}

// ─── Test 6: KPSS Test (trend stationarity) ─────────────────────────────────

/// KPSS test for trend stationarity.
///
/// S[t] = sum(e[i], i=1..t) where e[i] = y[i] - mean(y) - trend*i
/// eta = (1/n^2) * sum(S[t]^2, t=1..n)
/// Newey-West bandwidth: l = floor(4*(n/100)^(2/9))
/// Reject stationarity at 5% if eta > 0.463
pub fn compute_kpss(candles: &[Candle]) -> Option<KpssResult> {
    let p = closes(candles);
    let n = p.len();
    if n < 20 {
        return None;
    }
    let nf = n as f64;
    let mean_p = mean(&p);
    // Detrend: e[i] = y[i] - mean(y) - trend_coeff * i
    // Compute trend coefficient via OLS: y[i] = a + b*i + e[i]
    let indices: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let mean_idx = indices.iter().sum::<f64>() / nf;
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for i in 0..n {
        num += (indices[i] - mean_idx) * (p[i] - mean_p);
        den += (indices[i] - mean_idx).powi(2);
    }
    let b = if den == 0.0 { 0.0 } else { num / den };
    let a = mean_p - b * mean_idx;
    // Residuals: e[i] = y[i] - a - b*i
    let e: Vec<f64> = (0..n).map(|i| p[i] - a - b * indices[i]).collect();
    // Partial sums: S[t] = sum(e[0..=t])
    let mut s = Vec::with_capacity(n);
    let mut cum = 0.0f64;
    for i in 0..n {
        cum += e[i];
        s.push(cum);
    }
    // Newey-West bandwidth
    let l = (4.0 * (nf / 100.0).powf(2.0 / 9.0)).floor() as usize;
    let l = l.max(1);
    // Compute long-run variance of e using Bartlett kernel (Newey-West)
    let gamma0: f64 = e.iter().map(|&v| v * v).sum::<f64>() / nf;
    let mut lrv = gamma0;
    for j in 1..=l.min(n - 1) {
        let weight = 1.0 - j as f64 / (l as f64 + 1.0);
        let gamma_j: f64 = (0..(n - j)).map(|i| e[i] * e[i + j]).sum::<f64>() / nf;
        lrv += 2.0 * weight * gamma_j;
    }
    // eta = (1/n^2) * sum(S[t]^2)
    let sum_s2: f64 = s.iter().map(|&v| v * v).sum();
    let eta = sum_s2 / (nf * nf * lrv.max(1e-30));
    // Critical value at 5%: 0.463
    let is_stationary = eta <= 0.463;
    Some(KpssResult {
        eta,
        bandwidth: l,
        is_stationary,
    })
}

// ─── Test 7: Partial Autocorrelation Function (PACF) ────────────────────────

/// Partial Autocorrelation Function via Durbin-Levinson recursion.
///
/// phi[1,1] = r[1]
/// phi[k,k] = (r[k] - sum(phi[k-1,j]*r[k-j], j=1..k-1))
///             / (1 - sum(phi[k-1,j]*r[j], j=1..k-1))
/// phi[k,j] = phi[k-1,j] - phi[k,k]*phi[k-1,k-j]
/// Returns PACF values for lags 1..min(20, n/4)
pub fn compute_pacf(candles: &[Candle]) -> Option<PacfResult> {
    let p = closes(candles);
    if p.len() < 15 {
        return None;
    }
    let returns: Vec<f64> = p.windows(2).map(|w| (w[1] - w[0]) / w[0]).collect();
    let n = returns.len();
    if n < 10 {
        return None;
    }
    let max_lag = 20.min(n / 4);
    if max_lag == 0 {
        return None;
    }
    // Precompute autocorrelations r[0..=max_lag]
    let r: Vec<f64> = (0..=max_lag).map(|k| autocorrelation(&returns, k)).collect();
    // Durbin-Levinson recursion
    // phi is stored as a flat 2D: phi[k][j] for k in 1..=max_lag, j in 1..=k
    // We'll maintain current row only
    let mut pacf_vals = vec![0.0f64; max_lag + 1]; // pacf_vals[0] unused, pacf_vals[k] = phi[k,k]
    let mut phi_prev: Vec<f64> = Vec::new(); // phi[k-1, 1..k-1]
    for k in 1..=max_lag {
        // Compute numerator: r[k] - sum(phi_prev[j-1]*r[k-j], j=1..k-1)
        let mut num = r[k];
        for j in 1..k {
            if j - 1 < phi_prev.len() && k - j < r.len() {
                num -= phi_prev[j - 1] * r[k - j];
            }
        }
        // Compute denominator: 1 - sum(phi_prev[j-1]*r[j], j=1..k-1)
        let mut den = 1.0f64;
        for j in 1..k {
            if j - 1 < phi_prev.len() && j < r.len() {
                den -= phi_prev[j - 1] * r[j];
            }
        }
        let phi_kk = if den.abs() < 1e-15 { 0.0 } else { num / den };
        pacf_vals[k] = phi_kk;
        // Update phi for next iteration: phi[k, j] = phi[k-1, j] - phi_kk * phi[k-1, k-j]
        let mut phi_new = vec![0.0f64; k];
        for j in 1..k {
            if j - 1 < phi_prev.len() {
                phi_new[j - 1] = phi_prev[j - 1] - phi_kk * phi_prev[k - 1 - j];
            }
        }
        phi_new[k - 1] = phi_kk; // phi[k, k]
        phi_prev = phi_new;
    }
    let pacf_values: Vec<f64> = (1..=max_lag).map(|k| pacf_vals[k]).collect();
    Some(PacfResult {
        pacf_values,
        max_lag,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::structs::Candle;

    fn make_candles(prices: &[f64]) -> Vec<Candle> {
        prices
            .iter()
            .enumerate()
            .map(|(i, &p)| Candle {
                timestamp: i as u64 * 60,
                open: p as f32,
                high: p as f32,
                low: p as f32,
                close: p as f32,
            })
            .collect()
    }

    fn gold_candles() -> Vec<Candle> {
        let base = 2000.0f64;
        let mut prices = Vec::new();
        for i in 0..200 {
            let trend = i as f64 * 0.15;
            let noise = ((i as f64 * 7.3).sin() * 8.0) + ((i as f64 * 3.1).cos() * 5.0);
            let seasonal = (i as f64 * 0.05).sin() * 12.0;
            prices.push(base + trend + noise + seasonal);
        }
        make_candles(&prices)
    }

    #[test]
    fn test_jarque_bera() {
        let candles = gold_candles();
        let r = compute_jarque_bera(&candles).expect("should return Some");
        assert!(r.jb_statistic >= 0.0, "JB stat must be >= 0, got {}", r.jb_statistic);
    }

    #[test]
    fn test_ljung_box() {
        let candles = gold_candles();
        let r = compute_ljung_box(&candles).expect("should return Some");
        assert!(r.q_statistic >= 0.0);
        assert!(r.lags > 0 && r.lags <= 10);
        assert!(r.critical_value > 0.0);
    }

    #[test]
    fn test_runs_test() {
        let candles = gold_candles();
        let r = compute_runs_test(&candles).expect("should return Some");
        assert!(r.observed_runs > 0);
        assert!(r.expected_runs > 0.0);
    }

    #[test]
    fn test_cusum() {
        let candles = gold_candles();
        let r = compute_cusum(&candles).expect("should return Some");
        assert!(!r.cusum_values.is_empty());
        assert!(r.max_cusum >= 0.0);
        assert!(r.change_point_index < 199);
    }

    #[test]
    fn test_adf() {
        let candles = gold_candles();
        let r = compute_adf(&candles).expect("should return Some");
        assert!(r.lag_order >= 1 && r.lag_order <= 12);
        assert!(r.test_statistic.is_finite());
        assert!(r.beta.is_finite());
    }

    #[test]
    fn test_kpss() {
        let candles = gold_candles();
        let r = compute_kpss(&candles).expect("should return Some");
        assert!(r.eta >= 0.0);
        assert!(r.bandwidth >= 1);
    }

    #[test]
    fn test_pacf() {
        let candles = gold_candles();
        let r = compute_pacf(&candles).expect("should return Some");
        assert!(!r.pacf_values.is_empty());
        assert!(r.max_lag >= 1);
        assert_eq!(r.pacf_values.len(), r.max_lag);
        for (i, &v) in r.pacf_values.iter().enumerate() {
            assert!(v.abs() <= 1.001, "PACF[{}] = {} out of [-1,1]", i + 1, v);
        }
    }

    #[test]
    fn test_edge_cases_too_few() {
        let tiny = make_candles(&[100.0, 101.0, 99.0]);
        assert!(compute_jarque_bera(&tiny).is_none());
        assert!(compute_ljung_box(&tiny).is_none());
        assert!(compute_runs_test(&tiny).is_none());
        assert!(compute_cusum(&tiny).is_none());
        assert!(compute_adf(&tiny).is_none());
        assert!(compute_kpss(&tiny).is_none());
        assert!(compute_pacf(&tiny).is_none());
    }

    #[test]
    fn test_edge_cases_flat() {
        let flat = make_candles(&vec![100.0; 100]);
        assert!(compute_jarque_bera(&flat).is_none(), "flat: JB should be None (sd=0)");
        assert!(compute_runs_test(&flat).is_none(), "flat: runs should be None");
        assert!(compute_adf(&flat).is_none(), "flat: ADF should be None (sd=0)");
    }
}
