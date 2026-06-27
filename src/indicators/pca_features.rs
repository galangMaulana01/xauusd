#[allow(dead_code)]
use serde::Serialize;

use crate::math::helpers::*;
use crate::math::structs::Candle;

// ── Result structs ──────────────────────────────────────────────────────────

#[derive(Clone, Default, Serialize)]
pub struct PcaResult {
    pub eigenvalues: Vec<f64>,
    pub explained_variance_ratio: Vec<f64>,
    pub cumulative_variance: f64,
    pub loadings: Vec<Vec<f64>>,
}

#[derive(Clone, Default, Serialize)]
pub struct FeatureRedundancyResult {
    pub correlation_matrix: Vec<f64>,
    pub redundant_pairs: Vec<(usize, usize, f64)>,
    pub recommended_subset: Vec<usize>,
}

#[derive(Clone, Default, Serialize)]
pub struct InformationGainResult {
    pub indicators: Vec<(usize, f64)>,
}

// ── Indicator computations ──────────────────────────────────────────────────

const INDICATOR_NAMES: [&str; 8] = [
    "RSI",
    "MACD_hist",
    "StochK",
    "BB_pctB",
    "CCI",
    "ROC",
    "ADX",
    "ATR_norm",
];

fn compute_rsi(closes: &[f64], period: usize) -> Vec<f64> {
    let n = closes.len();
    if n < period + 1 {
        return vec![f64::NAN; n];
    }
    let mut rsi = vec![f64::NAN; n];
    let mut gains = 0.0f64;
    let mut losses = 0.0f64;
    for i in 1..=period {
        let change = closes[i] - closes[i - 1];
        if change >= 0.0 {
            gains += change;
        } else {
            losses -= change;
        }
    }
    let mut avg_gain = gains / period as f64;
    let mut avg_loss = losses / period as f64;
    rsi[period] = if avg_loss == 0.0 {
        100.0
    } else {
        100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    };
    for i in (period + 1)..n {
        let change = closes[i] - closes[i - 1];
        let (g, l) = if change >= 0.0 {
            (change, 0.0)
        } else {
            (0.0, -change)
        };
        avg_gain = (avg_gain * (period as f64 - 1.0) + g) / period as f64;
        avg_loss = (avg_loss * (period as f64 - 1.0) + l) / period as f64;
        rsi[i] = if avg_loss == 0.0 {
            100.0
        } else {
            100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
        };
    }
    rsi
}

fn compute_macd_histogram(closes: &[f64]) -> Vec<f64> {
    let ema12 = compute_ema_values(closes, 12);
    let ema26 = compute_ema_values(closes, 26);
    if ema12.is_empty() || ema26.is_empty() {
        return vec![f64::NAN; closes.len()];
    }
    let offset = closes.len() - ema12.len();
    let offset26 = closes.len() - ema26.len();
    let macd_line: Vec<f64> = ema26
        .iter()
        .enumerate()
        .map(|(i, _)| {
            let idx12 = i + offset26 - offset;
            if idx12 < ema12.len() {
                ema12[idx12] - ema26[i]
            } else {
                0.0
            }
        })
        .collect();
    let signal = if macd_line.len() >= 9 {
        compute_ema_values(&macd_line, 9)
    } else {
        return vec![f64::NAN; closes.len()];
    };
    let sig_offset = macd_line.len() - signal.len();
    let mut result = vec![f64::NAN; closes.len()];
    let start = offset26 + sig_offset;
    for (i, s) in signal.iter().enumerate() {
        let full_idx = start + i;
        let macd_idx = sig_offset + i;
        if full_idx < closes.len() && macd_idx < macd_line.len() {
            result[full_idx] = macd_line[macd_idx] - s;
        }
    }
    result
}

fn compute_stochastic_k(highs: &[f64], lows: &[f64], closes: &[f64], period: usize) -> Vec<f64> {
    let n = closes.len();
    let mut k = vec![f64::NAN; n];
    for i in (period - 1)..n {
        let h = highest(&highs[i + 1 - period..=i]);
        let l = lowest(&lows[i + 1 - period..=i]);
        let range = h - l;
        k[i] = if range.abs() < 1e-12 {
            50.0
        } else {
            (closes[i] - l) / range * 100.0
        };
    }
    k
}

fn compute_bollinger_pctb(closes: &[f64], period: usize) -> Vec<f64> {
    let n = closes.len();
    let mut pctb = vec![f64::NAN; n];
    for i in (period - 1)..n {
        let window = &closes[i + 1 - period..=i];
        let m = mean(window);
        let sd = std_dev(window);
        let upper = m + 2.0 * sd;
        let lower = m - 2.0 * sd;
        let bandwidth = upper - lower;
        pctb[i] = if bandwidth.abs() < 1e-12 {
            0.5
        } else {
            (closes[i] - lower) / bandwidth
        };
    }
    pctb
}

fn compute_cci(highs: &[f64], lows: &[f64], closes: &[f64], period: usize) -> Vec<f64> {
    let n = closes.len();
    let mut cci = vec![f64::NAN; n];
    let tp: Vec<f64> = (0..n)
        .map(|i| (highs[i] + lows[i] + closes[i]) / 3.0)
        .collect();
    for i in (period - 1)..n {
        let window = &tp[i + 1 - period..=i];
        let m = mean(window);
        let md: f64 = window.iter().map(|v| (v - m).abs()).sum::<f64>() / period as f64;
        cci[i] = if md.abs() < 1e-12 {
            0.0
        } else {
            (tp[i] - m) / (0.015 * md)
        };
    }
    cci
}

fn compute_roc(closes: &[f64], period: usize) -> Vec<f64> {
    let n = closes.len();
    let mut roc = vec![f64::NAN; n];
    for i in period..n {
        roc[i] = if closes[i - period].abs() < 1e-12 {
            0.0
        } else {
            (closes[i] - closes[i - period]) / closes[i - period] * 100.0
        };
    }
    roc
}

fn compute_adx(highs: &[f64], lows: &[f64], closes: &[f64], period: usize) -> Vec<f64> {
    let n = closes.len();
    if n < period + 1 {
        return vec![f64::NAN; n];
    }
    let mut tr = vec![0.0f64; n];
    let mut plus_dm = vec![0.0f64; n];
    let mut minus_dm = vec![0.0f64; n];
    for i in 1..n {
        let hl = highs[i] - lows[i];
        let hc = (highs[i] - closes[i - 1]).abs();
        let lc = (lows[i] - closes[i - 1]).abs();
        tr[i] = hl.max(hc).max(lc);
        let up = highs[i] - highs[i - 1];
        let down = lows[i - 1] - lows[i];
        plus_dm[i] = if up > down && up > 0.0 { up } else { 0.0 };
        minus_dm[i] = if down > up && down > 0.0 { down } else { 0.0 };
    }
    let atr_smooth = smooth_wilder(&tr, period);
    let plus_dm_smooth = smooth_wilder(&plus_dm, period);
    let minus_dm_smooth = smooth_wilder(&minus_dm, period);
    let mut dx = vec![0.0f64; n];
    for i in 0..n {
        let sum_dm = plus_dm_smooth[i] + minus_dm_smooth[i];
        if atr_smooth[i].abs() < 1e-12 || sum_dm.abs() < 1e-12 {
            dx[i] = 0.0;
        } else {
            let pdi = plus_dm_smooth[i] / atr_smooth[i] * 100.0;
            let mdi = minus_dm_smooth[i] / atr_smooth[i] * 100.0;
            let di_sum = pdi + mdi;
            dx[i] = if di_sum.abs() < 1e-12 {
                0.0
            } else {
                (pdi - mdi).abs() / di_sum * 100.0
            };
        }
    }
    smooth_wilder(&dx, period)
}

fn smooth_wilder(data: &[f64], period: usize) -> Vec<f64> {
    let n = data.len();
    if n < period {
        return vec![0.0; n];
    }
    let mut result = vec![0.0f64; n];
    let mut sum = 0.0;
    for i in 0..period {
        sum += data[i];
    }
    result[period - 1] = sum;
    for i in period..n {
        result[i] = result[i - 1] - result[i - 1] / period as f64 + data[i];
    }
    result
}

fn compute_atr_normalized(highs: &[f64], lows: &[f64], closes: &[f64], period: usize) -> Vec<f64> {
    let n = closes.len();
    if n < 2 {
        return vec![f64::NAN; n];
    }
    let mut tr = vec![0.0f64; n];
    tr[0] = highs[0] - lows[0];
    for i in 1..n {
        let hl = highs[i] - lows[i];
        let hc = (highs[i] - closes[i - 1]).abs();
        let lc = (lows[i] - closes[i - 1]).abs();
        tr[i] = hl.max(hc).max(lc);
    }
    let atr = smooth_wilder(&tr, period);
    let mut result = vec![f64::NAN; n];
    for i in (period - 1)..n {
        result[i] = if closes[i].abs() < 1e-12 {
            0.0
        } else {
            atr[i] / (period as f64) / closes[i] * 100.0
        };
    }
    result
}

/// Build the [k × n] matrix of indicator columns (8 indicators × n candles).
fn build_indicator_matrix(candles: &[Candle]) -> Option<Vec<Vec<f64>>> {
    let c = closes(candles);
    let h = highs(candles);
    let l = lows(candles);
    let n = c.len();
    if n < 30 {
        return None;
    }
    let cols = vec![
        compute_rsi(&c, 14),
        compute_macd_histogram(&c),
        compute_stochastic_k(&h, &l, &c, 14),
        compute_bollinger_pctb(&c, 20),
        compute_cci(&h, &l, &c, 20),
        compute_roc(&c, 10),
        compute_adx(&h, &l, &c, 14),
        compute_atr_normalized(&h, &l, &c, 14),
    ];
    Some(cols)
}

/// Standardize each column to zero mean, unit variance.
/// NaN values are replaced with 0.0 after standardisation.
fn standardize_columns(cols: &[Vec<f64>]) -> (Vec<Vec<f64>>, Vec<f64>, Vec<f64>) {
    let n = cols[0].len();
    let k = cols.len();
    let mut means = vec![0.0f64; k];
    let mut sds = vec![0.0f64; k];
    let mut out = vec![vec![0.0f64; n]; k];
    for j in 0..k {
        let valid: Vec<f64> = cols[j].iter().copied().filter(|v| !v.is_nan()).collect();
        if valid.is_empty() {
            continue;
        }
        let m = mean(&valid);
        let sd = std_dev(&valid);
        means[j] = m;
        sds[j] = if sd.abs() < 1e-12 { 1.0 } else { sd };
        for i in 0..n {
            out[j][i] = if cols[j][i].is_nan() {
                0.0
            } else {
                (cols[j][i] - m) / sds[j]
            };
        }
    }
    (out, means, sds)
}

// ── Linear algebra helpers ──────────────────────────────────────────────────

/// Compute the [k × k] covariance matrix from [k × n] standardised columns.
fn covariance_matrix(std_cols: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let k = std_cols.len();
    let n = std_cols[0].len() as f64;
    let mut cov = vec![vec![0.0f64; k]; k];
    for i in 0..k {
        for j in i..k {
            let dot: f64 = std_cols[i]
                .iter()
                .zip(std_cols[j].iter())
                .map(|(a, b)| a * b)
                .sum();
            cov[i][j] = dot / n;
            cov[j][i] = cov[i][j];
        }
    }
    cov
}

/// Power iteration: extract the dominant eigenvector of a symmetric matrix.
/// Returns (eigenvalue, eigenvector).
fn power_iteration(matrix: &[Vec<f64>], max_iter: usize, tol: f64) -> (f64, Vec<f64>) {
    let k = matrix.len();
    let mut v: Vec<f64> = (0..k).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect();
    let mut eigenvalue = 0.0f64;
    for _ in 0..max_iter {
        // w = M * v
        let mut w = vec![0.0f64; k];
        for i in 0..k {
            w[i] = matrix[i].iter().zip(v.iter()).map(|(a, b)| a * b).sum();
        }
        let norm: f64 = w.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm < 1e-15 {
            break;
        }
        let new_lambda: f64 = v.iter().zip(w.iter()).map(|(a, b)| a * b).sum();
        for i in 0..k {
            v[i] = w[i] / norm;
        }
        if (new_lambda - eigenvalue).abs() < tol {
            eigenvalue = new_lambda;
            break;
        }
        eigenvalue = new_lambda;
    }
    (eigenvalue, v)
}

/// Deflate a symmetric matrix by removing the contribution of one eigenvector.
fn deflate(matrix: &[Vec<f64>], eigenvalue: f64, eigenvector: &[f64]) -> Vec<Vec<f64>> {
    let k = matrix.len();
    let mut out = vec![vec![0.0f64; k]; k];
    for i in 0..k {
        for j in 0..k {
            out[i][j] = matrix[i][j] - eigenvalue * eigenvector[i] * eigenvector[j];
        }
    }
    out
}

/// Compute entropy of a binary distribution.
fn entropy2(p1: f64, p2: f64) -> f64 {
    let mut h = 0.0f64;
    if p1 > 1e-15 {
        h -= p1 * p1.ln();
    }
    if p2 > 1e-15 {
        h -= p2 * p2.ln();
    }
    h
}

// ── Public API ──────────────────────────────────────────────────────────────

/// Compute PCA on 8 technical indicators extracted from candles.
///
/// Returns the top 3 principal components, their eigenvalues, explained
/// variance ratios, and the loadings matrix (how each indicator maps to each
/// PC).
pub fn compute_pca(candles: &[Candle]) -> Option<PcaResult> {
    let raw_cols = build_indicator_matrix(candles)?;
    let (std_cols, _m, _s) = standardize_columns(&raw_cols);
    let k = std_cols.len(); // 8
    let cov = covariance_matrix(&std_cols);
    let total_variance: f64 = (0..k).map(|i| cov[i][i]).sum();

    let num_components = 3usize;
    let mut eigenvalues = Vec::with_capacity(num_components);
    let mut eigenvectors = Vec::with_capacity(num_components);
    let mut current = cov;

    for _ in 0..num_components {
        let (val, vec) = power_iteration(&current, 200, 1e-10);
        if val.abs() < 1e-15 {
            break;
        }
        eigenvalues.push(val);
        eigenvectors.push(vec.clone());
        current = deflate(&current, val, &vec);
    }

    if eigenvalues.is_empty() {
        return None;
    }

    let explained_variance_ratio: Vec<f64> = eigenvalues
        .iter()
        .map(|ev| {
            if total_variance.abs() < 1e-15 {
                0.0
            } else {
                ev / total_variance
            }
        })
        .collect();
    let cumulative_variance: f64 = explained_variance_ratio.iter().sum();

    // loadings: rows = indicators, cols = principal components
    let nc = eigenvectors.len();
    let mut loadings = vec![vec![0.0f64; nc]; k];
    for i in 0..k {
        for j in 0..nc {
            loadings[i][j] = eigenvectors[j][i];
        }
    }

    Some(PcaResult {
        eigenvalues,
        explained_variance_ratio,
        cumulative_variance,
        loadings,
    })
}

/// Compute pairwise Pearson correlations between all 8 indicators and
/// identify redundant pairs with |correlation| > 0.8.
pub fn compute_feature_redundancy(candles: &[Candle]) -> Option<FeatureRedundancyResult> {
    let raw_cols = build_indicator_matrix(candles)?;
    let k = raw_cols.len();
    let n = raw_cols[0].len();

    // Flatten correlation matrix (row-major)
    let mut corr_matrix = vec![0.0f64; k * k];
    let mut means = vec![0.0f64; k];
    let mut sds = vec![0.0f64; k];
    for j in 0..k {
        let valid: Vec<f64> = raw_cols[j]
            .iter()
            .copied()
            .filter(|v| !v.is_nan())
            .collect();
        means[j] = mean(&valid);
        let sd = std_dev(&valid);
        sds[j] = if sd.abs() < 1e-12 { 1.0 } else { sd };
    }
    for i in 0..k {
        for j in 0..k {
            let mut num = 0.0f64;
            let mut count = 0usize;
            for t in 0..n {
                if !raw_cols[i][t].is_nan() && !raw_cols[j][t].is_nan() {
                    num += (raw_cols[i][t] - means[i]) * (raw_cols[j][t] - means[j]);
                    count += 1;
                }
            }
            let denom = sds[i] * sds[j] * count as f64;
            corr_matrix[i * k + j] = if denom.abs() < 1e-15 {
                0.0
            } else {
                num / denom
            };
        }
    }

    let mut redundant_pairs = Vec::new();
    for i in 0..k {
        for j in (i + 1)..k {
            let c = corr_matrix[i * k + j];
            if c.abs() > 0.8 {
                redundant_pairs.push((i, j, c));
            }
        }
    }

    // Recommended subset: greedily pick features that are not redundant with
    // already-selected ones, preferring features that appear in fewer
    // redundant pairs (more unique information).
    let mut skip = vec![false; k];
    let mut pair_count = vec![0usize; k];
    for &(a, b, _) in &redundant_pairs {
        pair_count[a] += 1;
        pair_count[b] += 1;
    }
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by_key(|&idx| pair_count[idx]); // fewer redundancies first
    let mut recommended = Vec::new();
    for &idx in &order {
        if skip[idx] {
            continue;
        }
        recommended.push(idx);
        // Mark highly correlated features as skipped
        for j in 0..k {
            if j != idx && corr_matrix[idx * k + j].abs() > 0.8 {
                skip[j] = true;
            }
        }
    }
    recommended.sort();

    Some(FeatureRedundancyResult {
        correlation_matrix: corr_matrix,
        redundant_pairs,
        recommended_subset: recommended,
    })
}

/// Compute information gain of each indicator with respect to next-candle
/// direction (up / down). Indicators are discretised into 5 bins.
///
/// IG(X) = H(Y) - H(Y|X)
///
/// where Y = next candle direction (1=up, 0=down).
pub fn compute_information_gain(candles: &[Candle]) -> Option<InformationGainResult> {
    let raw_cols = build_indicator_matrix(candles)?;
    let k = raw_cols.len();
    let n = raw_cols[0].len();
    if n < 2 {
        return None;
    }

    // Build target Y: next candle direction (1 = up, 0 = down)
    let closes_vals = closes(candles);
    let mut y = vec![0u8; n];
    let mut valid_rows = Vec::new();
    for i in 0..(n - 1) {
        y[i] = if closes_vals[i + 1] > closes_vals[i] {
            1
        } else {
            0
        };
        // Only include rows where all indicators are valid
        let all_valid = (0..k).all(|j| !raw_cols[j][i].is_nan());
        if all_valid {
            valid_rows.push(i);
        }
    }
    if valid_rows.is_empty() {
        return None;
    }

    // H(Y) over valid rows
    let count_up: f64 = valid_rows.iter().filter(|&&i| y[i] == 1).count() as f64;
    let total = valid_rows.len() as f64;
    let p_up = count_up / total;
    let p_down = 1.0 - p_up;
    let h_y = entropy2(p_up, p_down);

    let num_bins = 5usize;
    let mut ig_scores = Vec::with_capacity(k);

    for j in 0..k {
        // Get valid values for this indicator
        let vals: Vec<f64> = valid_rows.iter().map(|&i| raw_cols[j][i]).collect();
        let mut sorted = vals.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        // Compute quantile breakpoints for 5 equal-frequency bins
        let mut breakpoints = Vec::new();
        for q in 1..num_bins {
            let idx = (q as f64 / num_bins as f64 * sorted.len() as f64) as usize;
            let idx = idx.min(sorted.len() - 1);
            breakpoints.push(sorted[idx]);
        }
        breakpoints.dedup_by(|a, b| (*a - *b).abs() < 1e-15);

        // Assign bins
        let bins: Vec<usize> = vals
            .iter()
            .map(|&v| {
                let mut b = 0;
                for (idx, &bp) in breakpoints.iter().enumerate() {
                    if v > bp {
                        b = idx + 1;
                    }
                }
                b
            })
            .collect();

        // H(Y | X)
        let num_actual_bins = breakpoints.len() + 1;
        let mut h_y_given_x = 0.0f64;
        for bin in 0..num_actual_bins {
            let bin_indices: Vec<usize> =
                (0..valid_rows.len()).filter(|&i| bins[i] == bin).collect();
            if bin_indices.is_empty() {
                continue;
            }
            let bin_size = bin_indices.len() as f64;
            let bin_up: f64 = bin_indices
                .iter()
                .filter(|&&i| y[valid_rows[i]] == 1)
                .count() as f64;
            let bin_p = bin_size / total;
            let bin_p_up = bin_up / bin_size;
            let bin_p_down = 1.0 - bin_p_up;
            h_y_given_x += bin_p * entropy2(bin_p_up, bin_p_down);
        }

        let ig = h_y - h_y_given_x;
        ig_scores.push((j, ig));
    }

    ig_scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    Some(InformationGainResult {
        indicators: ig_scores,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::structs::Candle;

    fn make_candles(n: usize) -> Vec<Candle> {
        let mut candles = Vec::with_capacity(n);
        let mut price = 2000.0f32;
        for i in 0..n {
            let change = ((i as f64 * 0.7).sin() * 5.0) as f32;
            let open = price;
            let close = price + change;
            let high = open.max(close) + 2.0;
            let low = open.min(close) - 2.0;
            candles.push(Candle {
                timestamp: i as u64 * 60,
                open,
                high,
                low,
                close,
            });
            price = close;
        }
        candles
    }

    #[test]
    fn test_compute_pca() {
        let candles = make_candles(100);
        let result = compute_pca(&candles);
        assert!(result.is_some());
        let r = result.unwrap();
        assert_eq!(r.eigenvalues.len(), 3);
        assert_eq!(r.explained_variance_ratio.len(), 3);
        assert!(r.cumulative_variance > 0.0);
        assert_eq!(r.loadings.len(), 8);
        assert_eq!(r.loadings[0].len(), 3);
    }

    #[test]
    fn test_feature_redundancy() {
        let candles = make_candles(100);
        let result = compute_feature_redundancy(&candles);
        assert!(result.is_some());
        let r = result.unwrap();
        assert_eq!(r.correlation_matrix.len(), 64);
        assert!(!r.recommended_subset.is_empty());
    }

    #[test]
    fn test_information_gain() {
        let candles = make_candles(100);
        let result = compute_information_gain(&candles);
        assert!(result.is_some());
        let r = result.unwrap();
        assert_eq!(r.indicators.len(), 8);
        // All IG values should be >= 0
        for &(_, ig) in &r.indicators {
            assert!(ig >= -1e-10, "IG should be non-negative, got {}", ig);
        }
    }
}
