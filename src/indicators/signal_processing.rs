use serde::Serialize;

use crate::math::helpers::*;
use crate::math::structs::Candle;

use std::f64::consts::PI;

// ─── Result Structs ──────────────────────────────────────────────────────────

#[derive(Clone, Default, Serialize)]
pub struct DctResult {
    pub trend_value: f64,
    pub num_coefficients_kept: usize,
    pub compression_ratio: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct KernelRegressionResult {
    pub estimated_price: f64,
    pub velocity: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct HendersonResult {
    pub smoothed: Vec<f64>,
    pub trend_cycle: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct BandpassResult {
    pub cycle_component: Vec<f64>,
    pub trend: Vec<f64>,
}

#[derive(Clone, Default, Serialize)]
pub struct SingularSpectrumResult {
    pub trend: Vec<f64>,
    pub cycle: Vec<f64>,
    pub residual: Vec<f64>,
}

#[derive(Clone, Default, Serialize)]
pub struct EmpiricalWaveletResult {
    pub band_energies: Vec<f64>,
    pub dominant_band: usize,
}

// ─── 1. Discrete Cosine Transform (DCT-II) ──────────────────────────────────

/// Compute DCT-II: X[k] = 2 * sum(x[n] * cos(pi*k*(2n+1)/(2N)), n=0..N-1)
fn dct_forward(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let mut result = vec![0.0; n];
    for k in 0..n {
        let mut sum = 0.0;
        for (nn, &val) in x.iter().enumerate() {
            sum += val * (PI * k as f64 * (2 * nn + 1) as f64 / (2 * n) as f64).cos();
        }
        result[k] = 2.0 * sum;
    }
    result
}

/// Inverse DCT: x[n] = (1/N) * sum(X[k] * cos(pi*k*(2n+1)/(2N)), k=0..N-1)
/// with first term halved (standard convention)
fn dct_inverse(coeffs: &[f64]) -> Vec<f64> {
    let n = coeffs.len();
    let mut result = vec![0.0; n];
    for nn in 0..n {
        let mut sum = coeffs[0] * 0.5;
        for k in 1..n {
            sum += coeffs[k] * (PI * k as f64 * (2 * nn + 1) as f64 / (2 * n) as f64).cos();
        }
        result[nn] = sum / n as f64;
    }
    result
}

pub fn compute_dct(candles: &[Candle]) -> Option<DctResult> {
    let prices = closes(candles);
    let n = prices.len();
    if n < 16 {
        return None;
    }

    // Use last 64 or 128 points
    let window = if n >= 128 { 128 } else { 64.min(n) };
    let start = n - window;
    let slice = &prices[start..];

    let coeffs = dct_forward(slice);

    // Keep top 5 low-frequency coefficients (k=0..4)
    let num_keep = 5;
    let mut filtered = vec![0.0; window];
    for k in 0..num_keep.min(window) {
        filtered[k] = coeffs[k];
    }

    let reconstructed = dct_inverse(&filtered);
    let trend_value = *reconstructed.last().unwrap_or(&0.0);

    Some(DctResult {
        trend_value,
        num_coefficients_kept: num_keep,
        compression_ratio: num_keep as f64 / window as f64,
    })
}

// ─── 2. Nadaraya-Watson Kernel Regression ───────────────────────────────────

pub fn compute_kernel_regression(candles: &[Candle]) -> Option<KernelRegressionResult> {
    let prices = closes(candles);
    let n = prices.len();
    if n < 10 {
        return None;
    }

    let window_size = 50usize.min(n);
    let start = n - window_size;
    let window = &prices[start..];

    // Silverman's rule: h = 0.5 * std_dev * n^(-1/5)
    let sd = std_dev(window);
    let h = if sd > 0.0 {
        0.5 * sd * (window_size as f64).powf(-0.2)
    } else {
        return None;
    };
    let h2 = 2.0 * h * h;

    let target = window_size - 1; // last point
    let t = target as f64;

    let mut weighted_sum = 0.0;
    let mut weight_sum = 0.0;
    let mut weighted_sum_deriv = 0.0;

    for (s, &y_s) in window.iter().enumerate() {
        let diff = t - s as f64;
        let k = (-diff * diff / h2).exp();
        weighted_sum += k * y_s;
        weight_sum += k;
        // Derivative: dK/dt = K * (-(t-s)/h²), since h2=2h² this is K * (-2*(t-s)/h2)
        weighted_sum_deriv += k * (-2.0 * diff / h2) * y_s;
    }

    if weight_sum.abs() < 1e-15 {
        return None;
    }

    let estimated_price = weighted_sum / weight_sum;
    let velocity = weighted_sum_deriv / weight_sum;

    Some(KernelRegressionResult {
        estimated_price,
        velocity,
    })
}

// ─── 3. Henderson Moving Average (13-term symmetric) ────────────────────────

fn henderson_weights_13() -> [f64; 13] {
    // Standard 13-term Henderson smoothing weights (derived from cubic polynomial)
    // These are the well-known symmetric Henderson weights
    [
        -0.019, -0.028, 0.0, 0.066, 0.147, 0.214, 0.240, 0.214, 0.147, 0.066, 0.0, -0.028,
        -0.019,
    ]
}

pub fn compute_henderson(candles: &[Candle]) -> Option<HendersonResult> {
    let prices = closes(candles);
    let n = prices.len();
    if n < 13 {
        return None;
    }

    let weights = henderson_weights_13();
    let half = 6usize; // (13-1)/2
    let mut smoothed = Vec::with_capacity(n);

    for i in 0..n {
        if i < half || i + half >= n {
            // Not enough data for symmetric window; use simple average
            let lo = if i >= half { i - half } else { 0 };
            let hi = (i + half + 1).min(n);
            let slice = &prices[lo..hi];
            smoothed.push(mean(slice));
        } else {
            let mut val = 0.0;
            for (j, &w) in weights.iter().enumerate() {
                val += w * prices[i - half + j];
            }
            smoothed.push(val);
        }
    }

    let trend_cycle = *smoothed.last().unwrap_or(&0.0);

    Some(HendersonResult {
        smoothed,
        trend_cycle,
    })
}

// ─── 4. Baxter-King Bandpass Filter ─────────────────────────────────────────

pub fn compute_bandpass(candles: &[Candle]) -> Option<BandpassResult> {
    let prices = closes(candles);
    let n = prices.len();
    if n < 32 {
        return None;
    }

    let p1 = 8.0f64; // lower period bound
    let p2 = 32.0f64; // upper period bound
    let k = 12usize; // truncation on each side

    // Compute ideal bandpass weights: w[k] = (sin(2*pi*k/P1) - sin(2*pi*k/P2)) / (pi*k)
    // where P1 < P2 are the period bounds (f_high = 1/P1, f_low = 1/P2)
    // For k=0: w[0] = 2*(1/P1 - 1/P2)
    let mut weights = vec![0.0f64; 2 * k + 1];
    weights[k] = 2.0 * (1.0 / p1 - 1.0 / p2); // center weight (k_offset=0)

    for i in 1..=k {
        let ki = i as f64;
        let w = (2.0 * PI * ki / p1).sin() - (2.0 * PI * ki / p2).sin();
        let val = w / (PI * ki);
        weights[k + i] = val;
        weights[k - i] = val; // symmetric
    }

    // Normalize weights to sum to zero (bandpass property)
    let wsum: f64 = weights.iter().sum();
    let adjustment = wsum / weights.len() as f64;
    for w in weights.iter_mut() {
        *w -= adjustment;
    }

    // Apply symmetric moving average
    let mut cycle_component = vec![0.0; n];
    for i in k..(n - k) {
        let mut val = 0.0;
        for j in 0..weights.len() {
            val += weights[j] * prices[i - k + j];
        }
        cycle_component[i] = val;
    }

    // Trend = original - cycle
    let trend: Vec<f64> = prices
        .iter()
        .zip(cycle_component.iter())
        .map(|(&p, &c)| p - c)
        .collect();

    Some(BandpassResult {
        cycle_component,
        trend,
    })
}

// ─── 5. Singular Spectrum Analysis (enhanced) ───────────────────────────────

/// Power iteration to find the dominant singular triplet of a matrix.
/// Returns (sigma, u, v) where A ≈ sigma * u * v^T
fn power_iteration(
    matrix: &[Vec<f64>],
    rows: usize,
    cols: usize,
    max_iter: usize,
    tol: f64,
) -> Option<(f64, Vec<f64>, Vec<f64>)> {
    if rows == 0 || cols == 0 {
        return None;
    }

    // Initialize v randomly (deterministic seed via index)
    let mut v: Vec<f64> = (0..cols).map(|i| ((i as f64 * 1.618) % 1.0) + 0.1).collect();
    let vnorm: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    for x in v.iter_mut() {
        *x /= vnorm;
    }

    let mut sigma = 0.0;
    for _ in 0..max_iter {
        // u = A * v
        let mut u = vec![0.0; rows];
        for i in 0..rows {
            for j in 0..cols {
                u[i] += matrix[i][j] * v[j];
            }
        }
        let unorm: f64 = u.iter().map(|x| x * x).sum::<f64>().sqrt();
        if unorm < 1e-15 {
            return None;
        }
        for x in u.iter_mut() {
            *x /= unorm;
        }

        // v = A^T * u
        let mut v_new = vec![0.0; cols];
        for j in 0..cols {
            for i in 0..rows {
                v_new[j] += matrix[i][j] * u[i];
            }
        }
        let vnorm: f64 = v_new.iter().map(|x| x * x).sum::<f64>().sqrt();
        if vnorm < 1e-15 {
            return None;
        }
        for x in v_new.iter_mut() {
            *x /= vnorm;
        }

        // sigma = u^T * A * v_new
        let mut new_sigma = 0.0;
        for i in 0..rows {
            for j in 0..cols {
                new_sigma += u[i] * matrix[i][j] * v_new[j];
            }
        }

        if (new_sigma - sigma).abs() < tol {
            return Some((new_sigma, u, v_new));
        }
        sigma = new_sigma;
        v = v_new;
    }

    // Return the best we have
    let mut u = vec![0.0; rows];
    for i in 0..rows {
        for j in 0..cols {
            u[i] += matrix[i][j] * v[j];
        }
    }
    let unorm: f64 = u.iter().map(|x| x * x).sum::<f64>().sqrt();
    if unorm > 1e-15 {
        for x in u.iter_mut() {
            *x /= unorm;
        }
    }
    Some((sigma, u, v))
}

/// Deflate matrix: subtract sigma * u * v^T
fn deflate(matrix: &mut [Vec<f64>], sigma: f64, u: &[f64], v: &[f64], rows: usize, cols: usize) {
    for i in 0..rows {
        for j in 0..cols {
            matrix[i][j] -= sigma * u[i] * v[j];
        }
    }
}

/// Diagonal averaging: convert rank-1 matrix (u * sigma * v^T) back to series
fn diagonal_average(sigma: f64, u: &[f64], v: &[f64], n: usize, l: usize) -> Vec<f64> {
    let k = n - l + 1; // number of columns
    let mut result = vec![0.0; n];
    let mut counts = vec![0usize; n];

    for i in 0..l {
        for j in 0..k {
            let idx = i + j;
            if idx < n {
                result[idx] += sigma * u[i] * v[j];
                counts[idx] += 1;
            }
        }
    }

    for i in 0..n {
        if counts[i] > 0 {
            result[i] /= counts[i] as f64;
        }
    }

    result
}

pub fn compute_ssa(candles: &[Candle]) -> Option<SingularSpectrumResult> {
    let prices = closes(candles);
    let n = prices.len();
    if n < 20 {
        return None;
    }

    // Embedding dimension L = N/3 (rounded), minimum 4
    let l = (n / 3).max(4).min(n / 2);
    let k = n - l + 1; // number of columns

    // Build trajectory matrix
    let mut trajectory = vec![vec![0.0; k]; l];
    for i in 0..l {
        for j in 0..k {
            trajectory[i][j] = prices[i + j];
        }
    }

    // Extract top 3 singular triplets via power iteration + deflation
    let num_triplets = 3;
    let mut working_matrix = trajectory.clone();
    let mut triplets: Vec<(f64, Vec<f64>, Vec<f64>)> = Vec::new();

    for _ in 0..num_triplets {
        if let Some((sigma, u, v)) =
            power_iteration(&working_matrix, l, k, 200, 1e-10)
        {
            deflate(&mut working_matrix, sigma, &u, &v, l, k);
            triplets.push((sigma, u, v));
        } else {
            break;
        }
    }

    if triplets.is_empty() {
        return None;
    }

    // Group: triplet 0 = trend, triplets 1.. = cycle
    let mut trend = vec![0.0; n];
    let mut cycle = vec![0.0; n];

    if triplets.len() >= 1 {
        let (s, ref u, ref v) = triplets[0];
        let comp = diagonal_average(s, u, v, n, l);
        for i in 0..n {
            trend[i] += comp[i];
        }
    }

    for t_idx in 1..triplets.len() {
        let (s, ref u, ref v) = triplets[t_idx];
        let comp = diagonal_average(s, u, v, n, l);
        for i in 0..n {
            cycle[i] += comp[i];
        }
    }

    let residual: Vec<f64> = prices
        .iter()
        .zip(trend.iter())
        .zip(cycle.iter())
        .map(|((&p, &t), &c)| p - t - c)
        .collect();

    Some(SingularSpectrumResult {
        trend,
        cycle,
        residual,
    })
}

// ─── 6. Empirical Wavelet Transform (simplified) ────────────────────────────

pub fn compute_empirical_wavelet(candles: &[Candle]) -> Option<EmpiricalWaveletResult> {
    let prices = closes(candles);
    let n = prices.len();
    if n < 32 {
        return None;
    }

    // Compute DFT magnitudes to detect frequency boundaries
    let half_n = n / 2;
    let mut magnitudes = vec![0.0f64; half_n];
    for freq in 1..half_n {
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        for (i, &p) in prices.iter().enumerate() {
            let angle = 2.0 * PI * freq as f64 * i as f64 / n as f64;
            re += p * angle.cos();
            im += p * angle.sin();
        }
        magnitudes[freq] = (re * re + im * im).sqrt() / n as f64;
    }

    // Detect 3 frequency band boundaries from local minima of spectrum
    // Divide spectrum into 3 roughly equal bands as a robust fallback,
    // then refine boundaries to nearest local minima
    let third = half_n / 3;

    let find_local_min = |range_start: usize, range_end: usize| -> usize {
        let rs = range_start.max(1);
        let re = range_end.min(half_n - 2);
        let mut best = rs;
        for i in rs..=re {
            if magnitudes[i] < magnitudes[best] {
                best = i;
            }
        }
        best
    };

    let boundary1 = find_local_min(third - third / 4, third + third / 4);
    let boundary2 = find_local_min(2 * third - third / 4, 2 * third + third / 4);

    // Construct 3 sub-band filters and compute energies
    let mut band_energies = vec![0.0f64; 3];

    for freq in 1..half_n {
        let band = if freq <= boundary1 {
            0
        } else if freq <= boundary2 {
            1
        } else {
            2
        };
        band_energies[band] += magnitudes[freq] * magnitudes[freq];
    }

    // Find dominant band
    let dominant_band = band_energies
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(idx, _)| idx)
        .unwrap_or(0);

    Some(EmpiricalWaveletResult {
        band_energies,
        dominant_band,
    })
}


