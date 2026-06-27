use serde::Serialize;

use crate::math::helpers::*;
use crate::math::structs::Candle;

// ─── Result Structs ──────────────────────────────────────────────────────────

#[derive(Clone, Default, Serialize)]
pub struct ApEnResult {
    pub apen: f64,
    pub interpretation: String,
}

#[derive(Clone, Default, Serialize)]
pub struct TransferEntropyResult {
    pub te_value: f64,
    pub direction: String,
}

#[derive(Clone, Default, Serialize)]
pub struct MultiscaleEntropyResult {
    pub scale_entropies: Vec<f64>,
    pub complexity_index: f64,
    pub interpretation: String,
}

#[derive(Clone, Default, Serialize)]
pub struct ShannonEntropyResult {
    pub entropy: f64,
    pub normalized_entropy: f64,
    pub interpretation: String,
}

#[derive(Clone, Default, Serialize)]
pub struct FisherInformationResult {
    pub fisher_info: f64,
    pub interpretation: String,
}

#[derive(Clone, Default, Serialize)]
pub struct DCCAResult {
    pub dcca_coefficient: f64,
    pub interpretation: String,
}

// ─── 1. Approximate Entropy ─────────────────────────────────────────────────

/// Compute Approximate Entropy (ApEn) for a time series.
///
/// Standard ApEn uses self-matches (i can match j=i), unlike sample entropy.
/// For m=2, r=0.2*stddev(data):
///   Cm(i) = (number of j where d(x[i],x[j]) < r) / (N-m+1)
///   phi(m) = (1/(N-m+1)) * sum(ln(Cm(i)))
///   ApEn = phi(m) - phi(m+1)
pub fn compute_approximate_entropy(candles: &[Candle]) -> Option<ApEnResult> {
    let data = closes(candles);
    if data.len() < 20 {
        return None;
    }
    let _n = data.len();
    let sd = std_dev(&data);
    if sd == 0.0 {
        return Some(ApEnResult {
            apen: 0.0,
            interpretation: "constant_series".into(),
        });
    }
    let r = 0.2 * sd;

    let apen = approximate_entropy_inner(&data, 2, r);

    let interpretation = if apen < 0.1 {
        "very_regular_predictable"
    } else if apen < 0.3 {
        "moderately_regular"
    } else if apen < 0.7 {
        "moderate_complexity"
    } else {
        "highly_complex_random"
    };

    Some(ApEnResult {
        apen,
        interpretation: interpretation.into(),
    })
}

fn approximate_entropy_inner(data: &[f64], m: usize, r: f64) -> f64 {
    let phi_m = phi_func(data, m, r);
    let phi_m1 = phi_func(data, m + 1, r);
    phi_m - phi_m1
}

fn phi_func(data: &[f64], m: usize, r: f64) -> f64 {
    let n = data.len();
    let count = n - m + 1;
    if count == 0 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..count {
        let mut matches = 0usize;
        for j in 0..count {
            // Chebyshev distance between template vectors
            let mut max_dist = 0.0f64;
            for k in 0..m {
                let d = (data[i + k] - data[j + k]).abs();
                if d > max_dist {
                    max_dist = d;
                }
            }
            if max_dist < r {
                matches += 1;
            }
        }
        let cm = matches as f64 / count as f64;
        if cm > 0.0 {
            sum += cm.ln();
        }
    }
    sum / count as f64
}

// ─── 2. Transfer Entropy ────────────────────────────────────────────────────

/// Compute Transfer Entropy from X to Y (self-lagged: price to price).
///
/// TE(X->Y) = sum( p(y[t+1], y[t], x[t]) * ln( p(y[t+1]|y[t],x[t]) / p(y[t+1]|y[t]) ) )
/// Discretize returns into bins (8 bins).
/// Uses lag 1 for both x and y (self-lagged: x = returns, y = returns shifted).
pub fn compute_transfer_entropy(candles: &[Candle]) -> Option<TransferEntropyResult> {
    let prices = closes(candles);
    if prices.len() < 30 {
        return None;
    }

    // Compute returns
    let returns: Vec<f64> = prices.windows(2).map(|w| (w[1] - w[0]) / w[0]).collect();
    if returns.len() < 20 {
        return None;
    }

    // For self-lagged TE: X = returns, Y = same returns but shifted
    // TE(X->Y) with lag 1 means: does x[t] help predict y[t+1] beyond y[t]?
    // y[t+1] = returns[t+1], y[t] = returns[t], x[t] = returns[t-1] (lagged by 1)
    let n = returns.len();
    // We need: y[t+1], y[t], x[t] for t = 1..n-2
    // y[t+1] = returns[t+1], y[t] = returns[t], x[t] = returns[t-1]
    let nbins = 8;

    // Collect triplets
    let mut triplets: Vec<(f64, f64, f64)> = Vec::new();
    for t in 1..n - 1 {
        triplets.push((returns[t + 1], returns[t], returns[t - 1]));
    }
    if triplets.len() < 20 {
        return None;
    }

    // Find min/max for binning
    let all_vals: Vec<f64> = triplets.iter().flat_map(|&(a, b, c)| vec![a, b, c]).collect();
    let min_val = all_vals.iter().cloned().fold(f64::INFINITY, f64::min);
    let max_val = all_vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let range = max_val - min_val;
    if range == 0.0 {
        return Some(TransferEntropyResult {
            te_value: 0.0,
            direction: "no_information_flow".into(),
        });
    }
    let bin_width = range / nbins as f64;

    let discretize = |v: f64| -> usize {
        let idx = ((v - min_val) / bin_width) as usize;
        idx.min(nbins - 1)
    };

    // Build frequency tables
    let mut count_yt1_yt_xt: std::collections::HashMap<(usize, usize, usize), usize> =
        std::collections::HashMap::new();
    let mut count_yt1_yt: std::collections::HashMap<(usize, usize), usize> =
        std::collections::HashMap::new();
    let mut count_yt: std::collections::HashMap<usize, usize> =
        std::collections::HashMap::new();

    for &(yt1, yt, xt) in &triplets {
        let b_yt1 = discretize(yt1);
        let b_yt = discretize(yt);
        let b_xt = discretize(xt);

        *count_yt1_yt_xt.entry((b_yt1, b_yt, b_xt)).or_insert(0) += 1;
        *count_yt1_yt.entry((b_yt1, b_yt)).or_insert(0) += 1;
        *count_yt.entry(b_yt).or_insert(0) += 1;
    }

    let total = triplets.len() as f64;

    // TE = sum over (y[t+1], y[t], x[t]) of:
    //   p(y[t+1], y[t], x[t]) * ln( p(y[t+1]|y[t],x[t]) / p(y[t+1]|y[t]) )
    let mut te = 0.0f64;
    for (&(b_yt1, b_yt, b_xt), &cnt_3) in &count_yt1_yt_xt {
        let p_3 = cnt_3 as f64 / total;
        // p(y[t+1] | y[t], x[t]) = p(y[t+1], y[t], x[t]) / p(y[t], x[t])
        // p(y[t], x[t]) = sum over y[t+1] of p(y[t+1], y[t], x[t])
        let cnt_yt_xt: usize = count_yt1_yt_xt
            .iter()
            .filter(|&((_a, b, c), _)| *b == b_yt && *c == b_xt)
            .map(|(_, &v)| v)
            .sum();
        if cnt_yt_xt == 0 {
            continue;
        }
        let p_yt1_given_yt_xt = cnt_3 as f64 / cnt_yt_xt as f64;

        // p(y[t+1] | y[t])
        let cnt_yt1_yt_val = *count_yt1_yt.get(&(b_yt1, b_yt)).unwrap_or(&0);
        let cnt_yt_val = *count_yt.get(&b_yt).unwrap_or(&1);
        let p_yt1_given_yt = cnt_yt1_yt_val as f64 / cnt_yt_val as f64;

        if p_yt1_given_yt > 0.0 && p_yt1_given_yt_xt > 0.0 {
            te += p_3 * (p_yt1_given_yt_xt / p_yt1_given_yt).ln();
        }
    }

    let direction = if te > 0.01 {
        "information_flow_present"
    } else {
        "no_information_flow"
    };

    Some(TransferEntropyResult {
        te_value: te,
        direction: direction.into(),
    })
}

// ─── 3. Multiscale Entropy ──────────────────────────────────────────────────

/// Compute Multiscale Entropy (MSE).
///
/// For scale factors s = 1, 2, ..., 10:
///   Coarse-grain: y_s[j] = (1/s) * sum(x[i], i=(j-1)*s..j*s) (0-indexed)
///   Compute Sample Entropy for each coarse-grained series
/// Returns entropy values at each scale and complexity index.
pub fn compute_multiscale_entropy(candles: &[Candle]) -> Option<MultiscaleEntropyResult> {
    let data = closes(candles);
    if data.len() < 30 {
        return None;
    }

    let max_scale = 10;
    let mut scale_entropies: Vec<f64> = Vec::new();

    for s in 1..=max_scale {
        if data.len() / s < 10 {
            break;
        }
        // Coarse-grain the series
        let cg = coarse_grain(&data, s);
        if cg.len() < 10 {
            break;
        }
        let se = sample_entropy_inner(&cg, 2, 0.2 * std_dev(&data));
        scale_entropies.push(se);
    }

    if scale_entropies.is_empty() {
        return None;
    }

    // Complexity index = area under the MSE curve
    let complexity_index: f64 = scale_entropies.iter().sum();

    let interpretation = if complexity_index < 0.5 {
        "low_complexity_regime"
    } else if complexity_index < 2.0 {
        "moderate_complexity"
    } else {
        "high_complexity_regime"
    };

    Some(MultiscaleEntropyResult {
        scale_entropies,
        complexity_index,
        interpretation: interpretation.into(),
    })
}

fn coarse_grain(data: &[f64], scale: usize) -> Vec<f64> {
    let n = data.len() / scale;
    (0..n)
        .map(|j| {
            let start = j * scale;
            let end = start + scale;
            data[start..end].iter().sum::<f64>() / scale as f64
        })
        .collect()
}

/// Sample entropy (used internally for MSE; does NOT use self-matches).
fn sample_entropy_inner(data: &[f64], m: usize, r: f64) -> f64 {
    let n = data.len();
    if n < m + 2 || r == 0.0 {
        return 0.0;
    }
    let count_m = n - m;
    let count_m1 = n - m - 1;
    if count_m == 0 || count_m1 == 0 {
        return 0.0;
    }

    let mut a = 0usize; // matches for m+1
    let mut b = 0usize; // matches for m

    for i in 0..count_m {
        for j in i + 1..count_m {
            // Chebyshev distance for m-length template
            let mut max_dist_m = 0.0f64;
            for k in 0..m {
                let d = (data[i + k] - data[j + k]).abs();
                if d > max_dist_m {
                    max_dist_m = d;
                }
            }
            if max_dist_m < r {
                b += 1;
                // Check m+1 length
                if i < count_m1 && j < count_m1 {
                    let d_ext = (data[i + m] - data[j + m]).abs();
                    if d_ext < r {
                        a += 1;
                    }
                }
            }
        }
    }

    if b == 0 {
        return f64::INFINITY;
    }
    -(a as f64 / b as f64).ln()
}

// ─── 4. Shannon Entropy ─────────────────────────────────────────────────────

/// Compute Shannon Entropy of the returns distribution.
///
/// Discretize returns into nbins=20.
/// p[i] = count in bin i / total
/// H = -sum(p[i] * ln(p[i]))
/// Normalized: H / ln(nbins)
pub fn compute_shannon_entropy(candles: &[Candle]) -> Option<ShannonEntropyResult> {
    let prices = closes(candles);
    if prices.len() < 22 {
        return None;
    }

    let returns: Vec<f64> = prices.windows(2).map(|w| (w[1] - w[0]) / w[0]).collect();
    if returns.len() < 20 {
        return None;
    }

    let nbins = 20;
    let min_val = returns.iter().cloned().fold(f64::INFINITY, f64::min);
    let max_val = returns.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let range = max_val - min_val;
    if range == 0.0 {
        return Some(ShannonEntropyResult {
            entropy: 0.0,
            normalized_entropy: 0.0,
            interpretation: "deterministic_no_uncertainty".into(),
        });
    }
    let bin_width = range / nbins as f64;

    let mut bins = vec![0usize; nbins];
    for &r in &returns {
        let idx = ((r - min_val) / bin_width) as usize;
        let idx = idx.min(nbins - 1);
        bins[idx] += 1;
    }

    let total = returns.len() as f64;
    let mut h = 0.0f64;
    for &count in &bins {
        if count > 0 {
            let p = count as f64 / total;
            h -= p * p.ln();
        }
    }

    let max_h = (nbins as f64).ln();
    let normalized = if max_h > 0.0 { h / max_h } else { 0.0 };

    let interpretation = if normalized < 0.6 {
        "low_entropy_concentrated_distribution"
    } else if normalized < 0.85 {
        "moderate_entropy"
    } else {
        "high_entropy_nearly_uniform"
    };

    Some(ShannonEntropyResult {
        entropy: h,
        normalized_entropy: normalized,
        interpretation: interpretation.into(),
    })
}

// ─── 5. Fisher Information Measure ──────────────────────────────────────────

/// Compute Fisher Information Measure for discrete distribution.
///
/// FI = sum( (sqrt(p[i]) - sqrt(p[i-1]))^2 ) for i=1..nbins
/// where p is the probability distribution discretized into nbins bins.
pub fn compute_fisher_information(candles: &[Candle]) -> Option<FisherInformationResult> {
    let prices = closes(candles);
    if prices.len() < 22 {
        return None;
    }

    let returns: Vec<f64> = prices.windows(2).map(|w| (w[1] - w[0]) / w[0]).collect();
    if returns.len() < 20 {
        return None;
    }

    let nbins = 20;
    let min_val = returns.iter().cloned().fold(f64::INFINITY, f64::min);
    let max_val = returns.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let range = max_val - min_val;
    if range == 0.0 {
        return Some(FisherInformationResult {
            fisher_info: 0.0,
            interpretation: "deterministic_distribution".into(),
        });
    }
    let bin_width = range / nbins as f64;

    let mut bins = vec![0usize; nbins];
    for &r in &returns {
        let idx = ((r - min_val) / bin_width) as usize;
        let idx = idx.min(nbins - 1);
        bins[idx] += 1;
    }

    let total = returns.len() as f64;
    let p: Vec<f64> = bins.iter().map(|&c| c as f64 / total).collect();

    // FI = sum( (sqrt(p[i]) - sqrt(p[i-1]))^2 )
    let mut fi = 0.0f64;
    for i in 1..p.len() {
        let diff = p[i].sqrt() - p[i - 1].sqrt();
        fi += diff * diff;
    }

    // Normalize: FI * n / pi
    let normalized_fi = fi * nbins as f64 / std::f64::consts::PI;

    let interpretation = if normalized_fi < 0.1 {
        "smooth_distribution_low_sensitivity"
    } else if normalized_fi < 1.0 {
        "moderate_sensitivity"
    } else {
        "high_sensitivity_distribution_shifts"
    };

    Some(FisherInformationResult {
        fisher_info: normalized_fi,
        interpretation: interpretation.into(),
    })
}

// ─── 6. Detrended Cross-Correlation Analysis (DCCA) ─────────────────────────

/// Compute DCCA coefficient.
///
/// rho_DCCA = F_DCCA^2(x,y) / (F_DFA(x) * F_DFA(y))
/// Uses window sizes from 4 to N/4, log-log regression for scaling exponent.
/// Returns the DCCA coefficient as an indicator of cross-correlation strength.
pub fn compute_dcca(candles: &[Candle]) -> Option<DCCAResult> {
    let prices = closes(candles);
    if prices.len() < 40 {
        return None;
    }

    // Use price returns as x and volume proxy (high-low range) as y
    let returns: Vec<f64> = prices.windows(2).map(|w| (w[1] - w[0]) / w[0]).collect();
    let hl_range: Vec<f64> = candles
        .windows(2)
        .map(|w| (w[1].high - w[1].low) as f64)
        .collect();

    let n = returns.len().min(hl_range.len());
    if n < 20 {
        return None;
    }

    let x = &returns[..n];
    let y = &hl_range[..n];

    // Cumulative deviation from mean
    let mean_x = mean(x);
    let mean_y = mean(y);
    let mut cum_x: Vec<f64> = Vec::with_capacity(n);
    let mut cum_y: Vec<f64> = Vec::with_capacity(n);
    let (mut sx, mut sy) = (0.0f64, 0.0f64);
    for i in 0..n {
        sx += x[i] - mean_x;
        sy += y[i] - mean_y;
        cum_x.push(sx);
        cum_y.push(sy);
    }

    // Window sizes: 4 to n/4, logarithmically spaced
    let max_win = n / 4;
    if max_win < 4 {
        return None;
    }
    let mut windows: Vec<usize> = Vec::new();
    let mut w = 4usize;
    while w <= max_win {
        windows.push(w);
        w = (w as f64 * 1.2).ceil() as usize;
        if w == windows[windows.len() - 1] {
            w += 1;
        }
    }
    if windows.len() < 3 {
        return None;
    }

    // Compute F_DFA(x), F_DFA(y), F_DCCA(x,y) for each window size
    let mut log_ws: Vec<f64> = Vec::new();
    let mut log_dfa_x: Vec<f64> = Vec::new();
    let mut log_dfa_y: Vec<f64> = Vec::new();
    let mut log_dcca: Vec<f64> = Vec::new();
    let mut raw_f_dcca: Vec<f64> = Vec::new();

    for &ws in &windows {
        let num_segments = n / ws;
        if num_segments < 1 {
            continue;
        }

        let (mut f_dfa_x_sum, mut f_dfa_y_sum, mut f_dcca_sum) = (0.0f64, 0.0f64, 0.0f64);
        let mut seg_count = 0usize;

        for seg in 0..num_segments {
            let start = seg * ws;
            let end = start + ws;
            let seg_x = &cum_x[start..end];
            let seg_y = &cum_y[start..end];

            // Linear regression (detrending)
            let (trend_x, trend_y) = linear_trend_pair(seg_x, seg_y, ws);

            // Detrended fluctuation
            let mut dx_sum = 0.0f64;
            let mut dy_sum = 0.0f64;
            let mut dxy_sum = 0.0f64;
            for i in 0..ws {
                let dx = seg_x[i] - trend_x[i];
                let dy = seg_y[i] - trend_y[i];
                dx_sum += dx * dx;
                dy_sum += dy * dy;
                dxy_sum += dx * dy;
            }
            f_dfa_x_sum += dx_sum / ws as f64;
            f_dfa_y_sum += dy_sum / ws as f64;
            f_dcca_sum += dxy_sum / ws as f64;
            seg_count += 1;
        }

        if seg_count == 0 {
            continue;
        }

        let f_dfa_x = (f_dfa_x_sum / seg_count as f64).sqrt();
        let f_dfa_y = (f_dfa_y_sum / seg_count as f64).sqrt();
        let f_dcca = f_dcca_sum / seg_count as f64;

        if f_dfa_x > 0.0 && f_dfa_y > 0.0 {
            log_ws.push((ws as f64).ln());
            log_dfa_x.push(f_dfa_x.ln());
            log_dfa_y.push(f_dfa_y.ln());
            log_dcca.push(f_dcca.abs().ln());
            raw_f_dcca.push(f_dcca);
        }
    }

    if log_ws.len() < 3 {
        return None;
    }

    // Compute rho_DCCA at the largest window size (or average)
    // rho = F_DCCA^2 / (F_DFA_x * F_DFA_y)
    // Use the last (largest) window for the coefficient
    let last_idx = log_ws.len() - 1;
    let f_dfa_x_last = log_dfa_x[last_idx].exp();
    let f_dfa_y_last = log_dfa_y[last_idx].exp();
    let f_dcca_last = raw_f_dcca[last_idx];

    let denom = f_dfa_x_last * f_dfa_y_last;
    let rho = if denom > 0.0 {
        f_dcca_last / denom
    } else {
        0.0
    };
    // Clamp to [-1, 1]
    let rho_clamped = rho.max(-1.0).min(1.0);

    // Scaling exponents via log-log regression
    let (_alpha_x, _) = linear_regression(&log_ws, &log_dfa_x);
    let (_alpha_y, _) = linear_regression(&log_ws, &log_dfa_y);
    let (_alpha_dcca, _) = linear_regression(&log_ws, &log_dcca);

    let interpretation = if rho_clamped > 0.7 {
        "strong_positive_cross_correlation"
    } else if rho_clamped > 0.3 {
        "moderate_positive_cross_correlation"
    } else if rho_clamped > -0.3 {
        "weak_cross_correlation"
    } else {
        "negative_cross_correlation"
    };

    Some(DCCAResult {
        dcca_coefficient: rho_clamped,
        interpretation: interpretation.into(),
    })
}

/// Simple linear regression: returns (slope, intercept).
fn linear_regression(x: &[f64], y: &[f64]) -> (f64, f64) {
    let mx = mean(x);
    let my = mean(y);
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for i in 0..x.len() {
        num += (x[i] - mx) * (y[i] - my);
        den += (x[i] - mx) * (x[i] - mx);
    }
    let slope = if den == 0.0 { 0.0 } else { num / den };
    let intercept = my - slope * mx;
    (slope, intercept)
}

/// Compute linear trend for two series simultaneously, returning trend values.
fn linear_trend_pair(x: &[f64], y: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    // For x series
    let (sx, ix) = linear_regression_seq(x, n);
    let trend_x: Vec<f64> = (0..n).map(|i| sx * i as f64 + ix).collect();

    // For y series
    let (sy, iy) = linear_regression_seq(y, n);
    let trend_y: Vec<f64> = (0..n).map(|i| sy * i as f64 + iy).collect();

    (trend_x, trend_y)
}

/// Linear regression of y values against indices 0..n.
fn linear_regression_seq(y: &[f64], n: usize) -> (f64, f64) {
    let n_f = n as f64;
    let mx = (n_f - 1.0) / 2.0;
    let my = mean(y);
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for i in 0..n {
        let xi = i as f64;
        num += (xi - mx) * (y[i] - my);
        den += (xi - mx) * (xi - mx);
    }
    let slope = if den == 0.0 { 0.0 } else { num / den };
    let intercept = my - slope * mx;
    (slope, intercept)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::structs::Candle;

    fn make_candles(prices: &[f32]) -> Vec<Candle> {
        prices
            .iter()
            .enumerate()
            .map(|(i, &p)| Candle {
                timestamp: i as u64,
                open: p,
                high: p * 1.005,
                low: p * 0.995,
                close: p,
            })
            .collect()
    }

    fn random_candles(n: usize, seed: u64) -> Vec<Candle> {
        let mut prices = Vec::new();
        let mut val = 1800.0f32;
        let mut s = seed;
        for _ in 0..n {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let noise = ((s >> 33) as f32) / (1u32 << 31) as f32 - 0.5;
            val += noise * 5.0;
            prices.push(val);
        }
        make_candles(&prices)
    }

    #[test]
    fn test_apen_normal() {
        let c = random_candles(200, 42);
        let r = compute_approximate_entropy(&c).unwrap();
        assert!(r.apen.is_finite() && r.apen >= 0.0, "apen={}", r.apen);
        assert!(!r.interpretation.is_empty());
    }

    #[test]
    fn test_apen_constant() {
        let flat = make_candles(&vec![100.0; 100]);
        let r = compute_approximate_entropy(&flat).unwrap();
        assert_eq!(r.apen, 0.0);
    }

    #[test]
    fn test_apen_too_short() {
        assert!(compute_approximate_entropy(&make_candles(&[1.0, 2.0, 3.0])).is_none());
    }

    #[test]
    fn test_transfer_entropy_normal() {
        let c = random_candles(200, 42);
        let r = compute_transfer_entropy(&c).unwrap();
        assert!(r.te_value.is_finite() && r.te_value >= 0.0, "te={}", r.te_value);
        assert!(!r.direction.is_empty());
    }

    #[test]
    fn test_transfer_entropy_short() {
        assert!(compute_transfer_entropy(&make_candles(&[1.0, 2.0])).is_none());
    }

    #[test]
    fn test_multiscale_entropy_normal() {
        let c = random_candles(200, 42);
        let r = compute_multiscale_entropy(&c).unwrap();
        assert!(r.scale_entropies.len() >= 3, "only {} scales", r.scale_entropies.len());
        assert!(r.complexity_index.is_finite());
        assert!(r.scale_entropies.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_multiscale_entropy_short() {
        assert!(compute_multiscale_entropy(&make_candles(&[1.0, 2.0, 3.0])).is_none());
    }

    #[test]
    fn test_shannon_entropy_normal() {
        let c = random_candles(200, 42);
        let r = compute_shannon_entropy(&c).unwrap();
        assert!(r.entropy.is_finite() && r.entropy > 0.0, "entropy={}", r.entropy);
        assert!(r.normalized_entropy >= 0.0 && r.normalized_entropy <= 1.01);
    }

    #[test]
    fn test_shannon_entropy_short() {
        assert!(compute_shannon_entropy(&make_candles(&[1.0, 2.0])).is_none());
    }

    #[test]
    fn test_fisher_information_normal() {
        let c = random_candles(200, 42);
        let r = compute_fisher_information(&c).unwrap();
        assert!(r.fisher_info.is_finite() && r.fisher_info >= 0.0, "fi={}", r.fisher_info);
    }

    #[test]
    fn test_fisher_information_short() {
        assert!(compute_fisher_information(&make_candles(&[1.0, 2.0])).is_none());
    }

    #[test]
    fn test_dcca_normal() {
        let c = random_candles(200, 42);
        let r = compute_dcca(&c).unwrap();
        assert!(r.dcca_coefficient.is_finite(), "dcca={}", r.dcca_coefficient);
        assert!(r.dcca_coefficient >= -1.01 && r.dcca_coefficient <= 1.01);
    }

    #[test]
    fn test_dcca_short() {
        assert!(compute_dcca(&make_candles(&[1.0, 2.0, 3.0, 4.0])).is_none());
    }
}
