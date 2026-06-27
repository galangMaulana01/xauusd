use crate::math::helpers::{closes, mean, std_dev};
use crate::math::structs::Candle;
use serde::Serialize;

// ─── Result structs ────────────────────────────────────────────────────────

#[derive(Clone, Default, Serialize)]
pub struct MaxDrawdownResult {
    pub max_drawdown: f64,
    pub max_drawdown_duration: usize,
}

#[derive(Clone, Default, Serialize)]
pub struct SharpeRatioResult {
    pub sharpe_ratio: f64,
    pub mean_return: f64,
    pub volatility: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct SortinoRatioResult {
    pub sortino_ratio: f64,
    pub downside_deviation: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct VaRResult {
    pub var_95: f64,
    pub var_99: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct CVaRResult {
    pub cvar_95: f64,
    pub cvar_99: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct KellyCriterionResult {
    pub kelly_fraction: f64,
    pub win_rate: f64,
    pub payoff_ratio: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct OmegaRatioResult {
    pub omega: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct GarchResult {
    pub current_variance: f64,
    pub current_volatility: f64,
    pub annualized_volatility: f64,
    pub omega: f64,
    pub alpha: f64,
    pub beta: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct EWMAResult {
    pub current_variance: f64,
    pub current_volatility: f64,
    pub annualized_volatility: f64,
    pub lambda: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct HPFilterResult {
    pub trend: Vec<f64>,
    pub cycle: Vec<f64>,
    pub last_trend: f64,
    pub last_cycle: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct CornishFisherVaRResult {
    pub var_95: f64,
    pub var_99: f64,
    pub skewness: f64,
    pub excess_kurtosis: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct MonteCarloVaRResult {
    pub var_95: f64,
    pub var_99: f64,
    pub mean_simulated_return: f64,
    pub simulated_paths: usize,
}

#[derive(Clone, Default, Serialize)]
pub struct BootstrapCIResult {
    pub mean_return: f64,
    pub ci_lower: f64,
    pub ci_upper: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct HaarDenoiseResult {
    pub denoised_price: f64,
    pub snr: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct EMDResult {
    pub imf: Vec<f64>,
    pub residual: Vec<f64>,
    pub last_imf: f64,
    pub last_residual: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct SSAResult {
    pub trend: Vec<f64>,
    pub residual: Vec<f64>,
    pub last_trend: f64,
    pub last_residual: f64,
}

// ─── Helpers ───────────────────────────────────────────────────────────────

fn compute_returns(candles: &[Candle]) -> Vec<f64> {
    let c = closes(candles);
    if c.len() < 2 {
        return vec![];
    }
    c.windows(2).map(|w| (w[1] - w[0]) / w[0]).collect()
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = p * (sorted.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo as f64)
    }
}

fn lerp_points(x_vals: &[usize], y_vals: &[f64], n: usize) -> Vec<f64> {
    if x_vals.is_empty() {
        return vec![0.0; n];
    }
    let mut out = vec![0.0f64; n];
    for (i, item) in out.iter_mut().enumerate().take(n) {
        if i <= x_vals[0] {
            *item = y_vals[0];
        } else if i >= *x_vals.last().unwrap() {
            *item = *y_vals.last().unwrap();
        } else {
            let mut seg = 0;
            for (j, &xv) in x_vals.iter().enumerate().skip(1) {
                if i < xv {
                    seg = j - 1;
                    break;
                }
            }
            let x0 = x_vals[seg] as f64;
            let x1 = x_vals[seg + 1] as f64;
            let y0 = y_vals[seg];
            let y1 = y_vals[seg + 1];
            let t = (i as f64 - x0) / (x1 - x0);
            *item = y0 + t * (y1 - y0);
        }
    }
    out
}

// ─── 1. Max Drawdown ──────────────────────────────────────────────────────

pub fn max_drawdown(candles: &[Candle]) -> Option<MaxDrawdownResult> {
    let c = closes(candles);
    if c.is_empty() {
        return None;
    }
    let mut peak = c[0];
    let mut max_dd = 0.0f64;
    let mut cur_duration = 0usize;
    let mut max_duration = 0usize;

    for &price in &c[1..] {
        if price > peak {
            peak = price;
            cur_duration = 0;
        } else {
            cur_duration += 1;
            let dd = (peak - price) / peak;
            if dd > max_dd {
                max_dd = dd;
            }
            if cur_duration > max_duration {
                max_duration = cur_duration;
            }
        }
    }

    Some(MaxDrawdownResult {
        max_drawdown: max_dd,
        max_drawdown_duration: max_duration,
    })
}

// ─── 2. Sharpe Ratio ──────────────────────────────────────────────────────

pub fn sharpe_ratio(candles: &[Candle]) -> Option<SharpeRatioResult> {
    let rets = compute_returns(candles);
    if rets.len() < 2 {
        return None;
    }
    let rf = 0.02 / 252.0;
    let mr = mean(&rets);
    let sd = std_dev(&rets);
    if sd == 0.0 {
        return None;
    }
    let sr = (mr - rf) / sd * (252.0f64).sqrt();
    Some(SharpeRatioResult {
        sharpe_ratio: sr,
        mean_return: mr,
        volatility: sd,
    })
}

// ─── 3. Sortino Ratio ────────────────────────────────────────────────────

pub fn sortino_ratio(candles: &[Candle]) -> Option<SortinoRatioResult> {
    let rets = compute_returns(candles);
    if rets.len() < 2 {
        return None;
    }
    let target = 0.02 / 252.0;
    let mr = mean(&rets);
    let downside: Vec<f64> = rets
        .iter()
        .map(|&r| {
            let d = r - target;
            if d < 0.0 {
                d * d
            } else {
                0.0
            }
        })
        .collect();
    let dd = (mean(&downside)).sqrt();
    if dd == 0.0 {
        return None;
    }
    let sr = (mr - target) / dd * (252.0f64).sqrt();
    Some(SortinoRatioResult {
        sortino_ratio: sr,
        downside_deviation: dd,
    })
}

// ─── 4. Value at Risk (Parametric) ────────────────────────────────────────

pub fn value_at_risk(candles: &[Candle]) -> Option<VaRResult> {
    let rets = compute_returns(candles);
    if rets.is_empty() {
        return None;
    }
    let m = mean(&rets);
    let s = std_dev(&rets);
    let var95 = -(m - 1.645 * s);
    let var99 = -(m - 2.326 * s);
    Some(VaRResult {
        var_95: var95,
        var_99: var99,
    })
}

// ─── 5. CVaR / Expected Shortfall ─────────────────────────────────────────

pub fn conditional_var(candles: &[Candle]) -> Option<CVaRResult> {
    let rets = compute_returns(candles);
    if rets.is_empty() {
        return None;
    }
    let m = mean(&rets);
    let s = std_dev(&rets);

    let var95 = -(m - 1.645 * s);
    let var99 = -(m - 2.326 * s);

    let tail95: Vec<f64> = rets.iter().filter(|&&r| r < -var95).copied().collect();
    let tail99: Vec<f64> = rets.iter().filter(|&&r| r < -var99).copied().collect();

    let cvar95 = if tail95.is_empty() {
        var95
    } else {
        -mean(&tail95)
    };
    let cvar99 = if tail99.is_empty() {
        var99
    } else {
        -mean(&tail99)
    };

    Some(CVaRResult {
        cvar_95: cvar95,
        cvar_99: cvar99,
    })
}

// ─── 6. Kelly Criterion ──────────────────────────────────────────────────

pub fn kelly_criterion(candles: &[Candle]) -> Option<KellyCriterionResult> {
    let rets = compute_returns(candles);
    if rets.is_empty() {
        return None;
    }
    let wins: Vec<f64> = rets.iter().filter(|&&r| r > 0.0).copied().collect();
    let losses: Vec<f64> = rets.iter().filter(|&&r| r <= 0.0).copied().collect();

    if wins.is_empty() || losses.is_empty() {
        return None;
    }

    let p = wins.len() as f64 / rets.len() as f64;
    let q = 1.0 - p;
    let avg_win = mean(&wins);
    let avg_loss = mean(&losses).abs();
    if avg_loss == 0.0 {
        return None;
    }
    let b = avg_win / avg_loss;
    let f = (p * b - q) / b;

    Some(KellyCriterionResult {
        kelly_fraction: f,
        win_rate: p,
        payoff_ratio: b,
    })
}

// ─── 7. Omega Ratio ──────────────────────────────────────────────────────

pub fn omega_ratio(candles: &[Candle]) -> Option<OmegaRatioResult> {
    let rets = compute_returns(candles);
    if rets.is_empty() {
        return None;
    }
    let threshold = 0.0f64;
    let mut gains = 0.0f64;
    let mut losses = 0.0f64;
    for &r in &rets {
        let d = r - threshold;
        if d > 0.0 {
            gains += d;
        } else {
            losses += d.abs();
        }
    }
    if losses == 0.0 {
        return None;
    }
    Some(OmegaRatioResult {
        omega: gains / losses,
    })
}

// ─── 8. GARCH(1,1) ──────────────────────────────────────────────────────

pub fn garch(candles: &[Candle]) -> Option<GarchResult> {
    let rets = compute_returns(candles);
    if rets.len() < 10 {
        return None;
    }
    let v = std_dev(&rets).powi(2);
    let alpha = 0.1f64;
    let beta = 0.85f64;
    let omega = v * (1.0 - alpha - beta);
    if omega <= 0.0 {
        return None;
    }

    let mut sigma2 = v;
    for &r in &rets {
        sigma2 = omega + alpha * r * r + beta * sigma2;
    }

    let vol = sigma2.sqrt();
    Some(GarchResult {
        current_variance: sigma2,
        current_volatility: vol,
        annualized_volatility: vol * (252.0f64).sqrt(),
        omega,
        alpha,
        beta,
    })
}

// ─── 9. EWMA Volatility ─────────────────────────────────────────────────

pub fn ewma_volatility(candles: &[Candle]) -> Option<EWMAResult> {
    let rets = compute_returns(candles);
    if rets.is_empty() {
        return None;
    }
    let lambda = 0.94f64;
    let mut sigma2 = std_dev(&rets).powi(2);
    for &r in &rets {
        sigma2 = lambda * sigma2 + (1.0 - lambda) * r * r;
    }
    let vol = sigma2.sqrt();
    Some(EWMAResult {
        current_variance: sigma2,
        current_volatility: vol,
        annualized_volatility: vol * (252.0f64).sqrt(),
        lambda,
    })
}

// ─── 10. Hodrick-Prescott Filter ─────────────────────────────────────────

pub fn hp_filter(candles: &[Candle]) -> Option<HPFilterResult> {
    let prices = closes(candles);
    let n = prices.len();
    if n < 4 {
        return None;
    }
    let lambda = 6.25f64; // daily

    // Solve (I + λK'K)t = y via Conjugate Gradient.
    // A*x for pentadiagonal A = I + λK'K: (Ax)[i] = λ*x[i-2] - 4λ*x[i-1] + (1+6λ)*x[i] - 4λ*x[i+1] + λ*x[i+2]
    let mat_vec = |x: &[f64]| -> Vec<f64> {
        let mut ax = vec![0.0f64; n];
        for i in 0..n {
            let mut val = (1.0 + 6.0 * lambda) * x[i];
            if i >= 1 {
                val -= 4.0 * lambda * x[i - 1];
            }
            if i >= 2 {
                val += lambda * x[i - 2];
            }
            if i + 1 < n {
                val -= 4.0 * lambda * x[i + 1];
            }
            if i + 2 < n {
                val += lambda * x[i + 2];
            }
            ax[i] = val;
        }
        ax
    };

    let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b.iter()).map(|(x, y)| x * y).sum() };

    // CG iteration
    let mut x = prices.clone(); // initial guess
    let ax = mat_vec(&x);
    let mut r: Vec<f64> = prices.iter().zip(ax.iter()).map(|(b, a)| b - a).collect();
    let mut p = r.clone();
    let mut rsold = dot(&r, &r);

    for _ in 0..500 {
        let ap = mat_vec(&p);
        let pap = dot(&p, &ap);
        if pap.abs() < 1e-30 {
            break;
        }
        let alpha = rsold / pap;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        let rsnew = dot(&r, &r);
        if rsnew.sqrt() < 1e-10 {
            break;
        }
        let beta = rsnew / rsold;
        for i in 0..n {
            p[i] = r[i] + beta * p[i];
        }
        rsold = rsnew;
    }

    let trend = x;

    let cycle: Vec<f64> = prices
        .iter()
        .zip(trend.iter())
        .map(|(p, t)| p - t)
        .collect();
    let lt = *trend.last().unwrap_or(&0.0);
    let lc = *cycle.last().unwrap_or(&0.0);

    Some(HPFilterResult {
        trend,
        cycle,
        last_trend: lt,
        last_cycle: lc,
    })
}

// ─── 11. Cornish-Fisher VaR ──────────────────────────────────────────────

fn skewness(data: &[f64]) -> f64 {
    let n = data.len() as f64;
    let m = mean(data);
    let s = std_dev(data);
    if s == 0.0 || n < 3.0 {
        return 0.0;
    }
    let skew: f64 = data.iter().map(|&x| ((x - m) / s).powi(3)).sum();
    skew * n / ((n - 1.0) * (n - 2.0))
}

fn excess_kurtosis(data: &[f64]) -> f64 {
    let n = data.len() as f64;
    let m = mean(data);
    let s = std_dev(data);
    if s == 0.0 || n < 4.0 {
        return 0.0;
    }
    let k4: f64 = data.iter().map(|&x| ((x - m) / s).powi(4)).sum();
    let adj = n * (n + 1.0) / ((n - 1.0) * (n - 2.0) * (n - 3.0)) * k4
        - 3.0 * (n - 1.0).powi(2) / ((n - 2.0) * (n - 3.0));
    adj
}

pub fn cornish_fisher_var(candles: &[Candle]) -> Option<CornishFisherVaRResult> {
    let rets = compute_returns(candles);
    if rets.len() < 20 {
        return None;
    }
    let m = mean(&rets);
    let s = std_dev(&rets);
    let skew = skewness(&rets);
    let kurt = excess_kurtosis(&rets);

    fn cf_adjust(z: f64, s: f64, k: f64) -> f64 {
        z + (z * z - 1.0) * s / 6.0 + (z.powi(3) - 3.0 * z) * k / 24.0
            - (2.0 * z.powi(3) - 5.0 * z) * s * s / 36.0
    }

    let z95 = -1.645f64;
    let z99 = -2.326f64;
    let cf95 = cf_adjust(z95, skew, kurt);
    let cf99 = cf_adjust(z99, skew, kurt);

    let var95 = -(m + cf95 * s);
    let var99 = -(m + cf99 * s);

    Some(CornishFisherVaRResult {
        var_95: var95,
        var_99: var99,
        skewness: skew,
        excess_kurtosis: kurt,
    })
}

// ─── 12. Monte Carlo VaR ─────────────────────────────────────────────────

pub fn monte_carlo_var(candles: &[Candle]) -> Option<MonteCarloVaRResult> {
    let rets = compute_returns(candles);
    if rets.len() < 10 {
        return None;
    }
    let mu = mean(&rets);
    let sigma = std_dev(&rets);
    let n_paths = 1000usize;
    let n_steps = rets.len();
    let dt = 1.0f64;

    // Simple PRNG: xorshift64
    let mut seed: u64 = 42u64;
    let mut rand_f64 = || -> f64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        // Map to [0,1)
        (seed as f64) / (u64::MAX as f64)
    };

    // Box-Muller
    let mut normal = || -> f64 {
        let u1 = rand_f64().max(1e-10);
        let u2 = rand_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    };

    let s0 = *closes(candles).last().unwrap_or(&1.0);
    let drift = (mu - 0.5 * sigma * sigma) * dt;
    let diffusion = sigma * dt.sqrt();

    let mut final_prices = Vec::with_capacity(n_paths);
    for _ in 0..n_paths {
        let mut s = s0;
        for _ in 0..n_steps {
            s *= (drift + diffusion * normal()).exp();
        }
        final_prices.push(s);
    }

    let mut pnl: Vec<f64> = final_prices.iter().map(|&p| p - s0).collect();
    pnl.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let var95 = -percentile(&pnl, 0.05);
    let var99 = -percentile(&pnl, 0.01);

    Some(MonteCarloVaRResult {
        var_95: var95,
        var_99: var99,
        mean_simulated_return: mean(&final_prices) / s0 - 1.0,
        simulated_paths: n_paths,
    })
}

// ─── 13. Bootstrap Confidence Interval ───────────────────────────────────

pub fn bootstrap_confidence_interval(candles: &[Candle]) -> Option<BootstrapCIResult> {
    let rets = compute_returns(candles);
    if rets.len() < 10 {
        return None;
    }
    let n = rets.len();
    let n_boot = 1000usize;

    let mut seed: u64 = 12345u64;
    let mut rand_f64 = || -> f64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed as f64) / (u64::MAX as f64)
    };

    let mut boot_means = Vec::with_capacity(n_boot);
    for _ in 0..n_boot {
        let mut sample = Vec::with_capacity(n);
        for _ in 0..n {
            let idx = (rand_f64() * n as f64) as usize;
            let idx = idx.min(n - 1);
            sample.push(rets[idx]);
        }
        boot_means.push(mean(&sample));
    }
    boot_means.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let ci_lo = percentile(&boot_means, 0.025);
    let ci_hi = percentile(&boot_means, 0.975);

    Some(BootstrapCIResult {
        mean_return: mean(&rets),
        ci_lower: ci_lo,
        ci_upper: ci_hi,
    })
}

// ─── 14. Haar Wavelet Denoising ──────────────────────────────────────────

pub fn haar_denoise(candles: &[Candle]) -> Option<HaarDenoiseResult> {
    let prices = closes(candles);
    let n = prices.len();
    if n < 4 {
        return None;
    }

    // Pad to even length
    let mut x = prices.clone();
    if x.len() % 2 != 0 {
        x.push(*x.last().unwrap());
    }
    let nn = x.len();
    let half = nn / 2;

    let inv_sqrt2 = 1.0f64 / (2.0f64).sqrt();

    // 1-level Haar decomposition
    let mut approx = vec![0.0f64; half];
    let mut detail = vec![0.0f64; half];
    for i in 0..half {
        approx[i] = (x[2 * i] + x[2 * i + 1]) * inv_sqrt2;
        detail[i] = (x[2 * i] - x[2 * i + 1]) * inv_sqrt2;
    }

    // Soft threshold on detail coefficients
    let mut detail_var = 0.0f64;
    for &d in &detail {
        detail_var += d * d;
    }
    let sigma_est = (detail_var / detail.len() as f64).sqrt();
    let threshold = sigma_est * (2.0 * (nn as f64).ln()).sqrt();

    let mut denoised_detail = vec![0.0f64; half];
    for i in 0..half {
        if detail[i].abs() > threshold {
            denoised_detail[i] = detail[i].signum() * (detail[i].abs() - threshold);
        } else {
            denoised_detail[i] = 0.0;
        }
    }

    // Reconstruct
    let mut reconstructed = vec![0.0f64; nn];
    for i in 0..half {
        reconstructed[2 * i] = (approx[i] + denoised_detail[i]) * inv_sqrt2;
        reconstructed[2 * i + 1] = (approx[i] - denoised_detail[i]) * inv_sqrt2;
    }

    // SNR: signal power / noise power
    let noise: Vec<f64> = x
        .iter()
        .zip(reconstructed.iter())
        .map(|(a, b)| a - b)
        .collect();
    let signal_power: f64 = x.iter().map(|v| v * v).sum();
    let noise_power: f64 = noise.iter().map(|v| v * v).sum();
    let snr = if noise_power > 0.0 {
        10.0 * (signal_power / noise_power).log10()
    } else {
        f64::INFINITY
    };

    let denoised_price = reconstructed[n - 1];

    Some(HaarDenoiseResult {
        denoised_price,
        snr,
    })
}

// ─── 15. Empirical Mode Decomposition (simplified) ────────────────────────

pub fn empirical_mode_decomposition(candles: &[Candle]) -> Option<EMDResult> {
    let prices = closes(candles);
    let n = prices.len();
    if n < 5 {
        return None;
    }

    // Find local maxima and minima
    let mut max_idx = Vec::new();
    let mut min_idx = Vec::new();
    for i in 1..n - 1 {
        if prices[i] > prices[i - 1] && prices[i] > prices[i + 1] {
            max_idx.push(i);
        }
        if prices[i] < prices[i - 1] && prices[i] < prices[i + 1] {
            min_idx.push(i);
        }
    }

    if max_idx.len() < 2 || min_idx.len() < 2 {
        return None;
    }

    // Envelope via linear interpolation
    let max_vals: Vec<f64> = max_idx.iter().map(|&i| prices[i]).collect();
    let min_vals: Vec<f64> = min_idx.iter().map(|&i| prices[i]).collect();

    let upper = lerp_points(&max_idx, &max_vals, n);
    let lower = lerp_points(&min_idx, &min_vals, n);

    let mean_env: Vec<f64> = upper
        .iter()
        .zip(lower.iter())
        .map(|(u, l)| (u + l) / 2.0)
        .collect();
    let imf: Vec<f64> = prices
        .iter()
        .zip(mean_env.iter())
        .map(|(p, m)| p - m)
        .collect();
    let residual: Vec<f64> = mean_env;

    let li = *imf.last().unwrap_or(&0.0);
    let lr = *residual.last().unwrap_or(&0.0);

    Some(EMDResult {
        imf,
        residual,
        last_imf: li,
        last_residual: lr,
    })
}

// ─── 16. Singular Spectrum Analysis (simplified) ──────────────────────────

pub fn ssa(candles: &[Candle]) -> Option<SSAResult> {
    let prices = closes(candles);
    let n = prices.len();
    if n < 6 {
        return None;
    }
    let l = n / 3; // window length
    let k = n - l + 1; // number of columns

    if l < 2 || k < 2 {
        return None;
    }

    // Build trajectory matrix X: l x k
    let mut x = vec![vec![0.0f64; k]; l];
    for i in 0..l {
        for j in 0..k {
            x[i][j] = prices[i + j];
        }
    }

    // Compute X'X (k x k) - but for simplicity, work with X*X' (l x l) since l < k typically
    // Use power iteration on X*X' to get top eigenvector
    let mut v: Vec<f64> = vec![1.0; l];
    let norm: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    for vi in v.iter_mut() {
        *vi /= norm;
    }

    for _ in 0..10 {
        // v = X * X' * v
        // First: u = X' * v (k-vector)
        let mut u = vec![0.0f64; k];
        for j in 0..k {
            for i in 0..l {
                u[j] += x[i][j] * v[i];
            }
        }
        // Then: w = X * u (l-vector)
        let mut w = vec![0.0f64; l];
        for i in 0..l {
            for j in 0..k {
                w[i] += x[i][j] * u[j];
            }
        }
        let norm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 0.0 {
            for wi in w.iter_mut() {
                *wi /= norm;
            }
            v = w;
        }
    }

    // Top eigenvector v. Reconstruct trend: project each column onto v, then average diagonals
    let mut trend_sum = vec![0.0f64; n];
    let mut trend_count = vec![0usize; n];

    for j in 0..k {
        // Projection coefficient = dot product of column j with v
        let mut coeff = 0.0f64;
        for i in 0..l {
            coeff += x[i][j] * v[i];
        }
        // Rank-1 contribution: coeff * v
        for i in 0..l {
            trend_sum[i + j] += coeff * v[i];
            trend_count[i + j] += 1;
        }
    }

    let trend: Vec<f64> = trend_sum
        .iter()
        .zip(trend_count.iter())
        .map(|(&s, &c)| if c > 0 { s / c as f64 } else { 0.0 })
        .collect();

    let residual: Vec<f64> = prices
        .iter()
        .zip(trend.iter())
        .map(|(p, t)| p - t)
        .collect();

    let lt = *trend.last().unwrap_or(&0.0);
    let lr = *residual.last().unwrap_or(&0.0);

    Some(SSAResult {
        trend,
        residual,
        last_trend: lt,
        last_residual: lr,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a synthetic candle series with a known uptrend then downtrend
    fn make_candles() -> Vec<Candle> {
        // 50 candles: uptrend 100→120, then downtrend 120→90
        let mut candles = Vec::new();
        for i in 0..50u64 {
            let price = if i < 25 {
                100.0 + i as f32 * 0.8
            } else {
                120.0 - (i - 25) as f32 * 1.2
            };
            candles.push(Candle {
                timestamp: i,
                open: price - 0.1,
                high: price + 0.5,
                low: price - 0.5,
                close: price,
            });
        }
        candles
    }

    /// Build noisy candles with sinusoidal oscillations (has many local extrema)
    fn make_noisy_candles() -> Vec<Candle> {
        let mut candles = Vec::new();
        for i in 0..50u64 {
            let t = i as f64;
            let price = 100.0 + 0.5 * t + 3.0 * (t * 0.5).sin() + 1.5 * (t * 1.2).cos();
            let pf = price as f32;
            candles.push(Candle {
                timestamp: i,
                open: pf - 0.1,
                high: pf + 0.5,
                low: pf - 0.5,
                close: pf,
            });
        }
        candles
    }

    #[test]
    fn test_max_drawdown() {
        let c = make_candles();
        let r = max_drawdown(&c).unwrap();
        assert!(r.max_drawdown > 0.0, "drawdown should be positive");
        assert!(r.max_drawdown_duration > 0, "duration should be positive");
        // Peak is at candle 24 (120), then price drops to 90 → dd ≈ 0.25
        assert!(r.max_drawdown > 0.15, "expected dd>0.15, got {}", r.max_drawdown);
    }

    #[test]
    fn test_sharpe_ratio() {
        let c = make_candles();
        let r = sharpe_ratio(&c).unwrap();
        // Should return a finite number
        assert!(r.sharpe_ratio.is_finite(), "sharpe must be finite");
        assert!(r.volatility > 0.0, "vol must be > 0");
    }

    #[test]
    fn test_sortino_ratio() {
        let c = make_candles();
        let r = sortino_ratio(&c).unwrap();
        assert!(r.sortino_ratio.is_finite(), "sortino must be finite");
        assert!(r.downside_deviation >= 0.0, "downside dev must be >= 0");
    }

    #[test]
    fn test_value_at_risk() {
        let c = make_candles();
        let r = value_at_risk(&c).unwrap();
        assert!(r.var_95 > 0.0, "VaR95 should be > 0: {}", r.var_95);
        assert!(r.var_99 > r.var_95, "VaR99 should be > VaR95");
    }

    #[test]
    fn test_conditional_var() {
        let c = make_candles();
        let r = conditional_var(&c).unwrap();
        assert!(r.cvar_95 > 0.0, "CVaR95 should be > 0");
        assert!(r.cvar_99 >= r.cvar_95, "CVaR99 should be >= CVaR95");
    }

    #[test]
    fn test_kelly_criterion() {
        let c = make_candles();
        let r = kelly_criterion(&c).unwrap();
        assert!(r.win_rate > 0.0 && r.win_rate < 1.0, "win_rate should be (0,1)");
        assert!(r.payoff_ratio > 0.0, "payoff ratio must be > 0");
        assert!(r.kelly_fraction.is_finite(), "kelly must be finite");
    }

    #[test]
    fn test_omega_ratio() {
        let c = make_candles();
        let r = omega_ratio(&c).unwrap();
        assert!(r.omega > 0.0, "omega must be > 0");
    }

    #[test]
    fn test_garch() {
        let c = make_candles();
        let r = garch(&c).unwrap();
        assert!(r.current_variance > 0.0, "variance must be > 0");
        assert!(r.current_volatility > 0.0, "vol must be > 0");
        assert!(r.annualized_volatility > r.current_volatility, "annualized > daily");
        assert!((r.alpha + r.beta).abs() < 1.0, "stationarity: a+b < 1? got {}", r.alpha + r.beta);
    }

    #[test]
    fn test_ewma_volatility() {
        let c = make_candles();
        let r = ewma_volatility(&c).unwrap();
        assert!(r.current_variance > 0.0);
        assert!(r.current_volatility > 0.0);
        assert!(r.lambda == 0.94);
        assert!(r.annualized_volatility > r.current_volatility);
    }

    #[test]
    fn test_hp_filter() {
        let c = make_candles();
        let r = hp_filter(&c).unwrap();
        assert_eq!(r.trend.len(), c.len());
        assert_eq!(r.cycle.len(), c.len());
        // Structural property: trend + cycle = original prices
        let cl = closes(&c);
        for (i, price) in cl.iter().enumerate() {
            let recon = r.trend[i] + r.cycle[i];
            assert!(
                (recon - *price).abs() < 1e-6,
                "HP recon mismatch at {}: {} vs {}",
                i,
                recon,
                price
            );
        }
        // All values should be finite
        assert!(r.last_trend.is_finite());
        assert!(r.last_cycle.is_finite());
    }

    #[test]
    fn test_cornish_fisher_var() {
        let c = make_candles();
        let r = cornish_fisher_var(&c).unwrap();
        assert!(r.var_95.is_finite(), "CF VaR95 must be finite");
        assert!(r.var_99.is_finite(), "CF VaR99 must be finite");
        assert!(r.skewness.is_finite(), "skewness must be finite");
        assert!(r.excess_kurtosis.is_finite(), "kurtosis must be finite");
    }

    #[test]
    fn test_monte_carlo_var() {
        let c = make_candles();
        let r = monte_carlo_var(&c).unwrap();
        assert!(r.var_95.is_finite(), "MC VaR95 must be finite");
        assert!(r.var_99.is_finite(), "MC VaR99 must be finite");
        assert_eq!(r.simulated_paths, 1000);
        assert!(r.var_99 >= r.var_95 - 1e-10, "VaR99 >= VaR95");
    }

    #[test]
    fn test_bootstrap_confidence_interval() {
        let c = make_candles();
        let r = bootstrap_confidence_interval(&c).unwrap();
        assert!(r.ci_lower <= r.mean_return, "CI lower <= mean");
        assert!(r.ci_upper >= r.mean_return, "CI upper >= mean");
        assert!(r.ci_upper > r.ci_lower, "CI width > 0");
    }

    #[test]
    fn test_haar_denoise() {
        let c = make_candles();
        let r = haar_denoise(&c).unwrap();
        // Denoised price should be in a reasonable range of the last close
        let last_close = c.last().unwrap().close as f64;
        assert!(
            (r.denoised_price - last_close).abs() < 100.0,
            "denoised={}, close={}",
            r.denoised_price,
            last_close
        );
        assert!(r.snr.is_finite(), "SNR must be finite");
        assert!(r.snr > 0.0, "SNR should be positive: {}", r.snr);
    }

    #[test]
    fn test_emd() {
        let c = make_noisy_candles();
        let r = empirical_mode_decomposition(&c).unwrap();
        assert_eq!(r.imf.len(), c.len());
        assert_eq!(r.residual.len(), c.len());
        // imf + residual should approximately reconstruct the original
        let cl = closes(&c);
        for (i, price) in cl.iter().enumerate() {
            let recon = r.imf[i] + r.residual[i];
            assert!(
                (recon - *price as f64).abs() < 1e-10,
                "reconstruction mismatch at {}: {} vs {}",
                i, recon, price
            );
        }
    }

    #[test]
    fn test_ssa() {
        let c = make_candles();
        let r = ssa(&c).unwrap();
        assert_eq!(r.trend.len(), c.len());
        assert_eq!(r.residual.len(), c.len());
        // trend + residual ≈ original
        let closes = closes(&c);
        for (i, price) in closes.iter().enumerate() {
            let recon = r.trend[i] + r.residual[i];
            assert!(
                (recon - *price as f64).abs() < 1e-6,
                "SSA recon mismatch at {}: {} vs {}",
                i, recon, price
            );
        }
    }

    #[test]
    fn test_empty_candles() {
        let empty: Vec<Candle> = vec![];
        assert!(max_drawdown(&empty).is_none());
        assert!(sharpe_ratio(&empty).is_none());
        assert!(sortino_ratio(&empty).is_none());
        assert!(value_at_risk(&empty).is_none());
        assert!(conditional_var(&empty).is_none());
        assert!(kelly_criterion(&empty).is_none());
        assert!(omega_ratio(&empty).is_none());
        assert!(garch(&empty).is_none());
        assert!(ewma_volatility(&empty).is_none());
        assert!(hp_filter(&empty).is_none());
        assert!(cornish_fisher_var(&empty).is_none());
        assert!(monte_carlo_var(&empty).is_none());
        assert!(bootstrap_confidence_interval(&empty).is_none());
        assert!(haar_denoise(&empty).is_none());
        assert!(empirical_mode_decomposition(&empty).is_none());
        assert!(ssa(&empty).is_none());
    }
}
