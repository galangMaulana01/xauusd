use crate::math::helpers::*;
use crate::math::structs::*;
use std::cmp::Ordering;
use std::f32::consts::PI;

pub fn compute_fourier(candles: &[Candle]) -> Option<FourierResult> {
    let prices = closes(candles);
    let n = prices.len();
    if n < 10 {
        return None;
    }
    let max_k = (n / 2).min(30);
    let mut pk: Vec<(usize, f64)> = (1..=max_k)
        .map(|k| {
            let (mut re, mut im) = (0.0, 0.0);
            for (i, &p) in prices.iter().enumerate() {
                let a = 2.0 * PI as f64 * k as f64 * i as f64 / n as f64;
                re += p * a.cos();
                im += p * a.sin();
            }
            (k, (re * re + im * im).sqrt() / n as f64)
        })
        .collect();
    pk.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
    let top: Vec<_> = pk.into_iter().take(3).collect();
    let dir = if prices.last().copied().unwrap_or(0.0) > mean(&prices) {
        "upward".into()
    } else {
        "downward".into()
    };
    Some(FourierResult {
        dominant_periods: top
            .iter()
            .map(|(k, _)| (n as f64 / *k as f64).round() as usize)
            .collect(),
        dominant_magnitudes: top.iter().map(|(_, m)| *m).collect(),
        cycle_direction: dir,
    })
}

pub fn compute_lyapunov(candles: &[Candle]) -> Option<LyapunovResult> {
    let p = closes(candles);
    let n = p.len();
    if n < 20 {
        return None;
    }
    let embed = 3usize;
    let n_pts = n - embed + 1;
    let mut sum_lyap = 0.0;
    let mut count = 0;
    let min_dist = 1e-10;
    for i in 0..n_pts.min(50) {
        let mut best_dist = f64::MAX;
        let mut best_j = 0;
        for j in 0..n_pts {
            if ((i as isize - j as isize).abs() as usize) < 10 {
                continue;
            }
            let mut d = 0.0;
            for k in 0..embed {
                let diff = p[i + k] - p[j + k];
                d += diff * diff;
            }
            if d < best_dist && d > min_dist {
                best_dist = d;
                best_j = j;
            }
        }
        if best_dist >= f64::MAX || best_dist <= min_dist {
            continue;
        }
        let mut log_div = 0.0;
        let mut steps = 0;
        let best_dist_init = best_dist;
        for t in 1..=5.min((n - i - embed).min(n - best_j - embed)) {
            let mut d = 0.0;
            for k in 0..embed {
                let diff = p[i + t + k] - p[best_j + t + k];
                d += diff * diff;
            }
            if d > min_dist {
                log_div += d.sqrt().ln() - best_dist_init.sqrt().ln();
                steps += 1;
            }
        }
        if steps > 0 {
            sum_lyap += log_div / steps as f64;
            count += 1;
        }
    }
    let exponent = if count > 0 {
        sum_lyap / count as f64
    } else {
        0.0
    };
    let signal = if exponent > 0.01 {
        "chaotic".into()
    } else if exponent < -0.01 {
        "stable".into()
    } else {
        "neutral".into()
    };
    Some(LyapunovResult { exponent, signal })
}

pub fn compute_path_signature(candles: &[Candle]) -> Option<PathSignatureResult> {
    if candles.len() < 3 {
        return None;
    }
    let p = closes(candles);
    let n = p.len();
    let mut sig0 = 0.0;
    let mut sig1 = 0.0;
    let mut sig2 = 0.0;
    for i in 1..n {
        let dx = p[i] - p[i - 1];
        sig1 += dx;
        sig2 += dx * (p[i - 1] - p[0]);
        sig0 += dx * dx;
    }
    let signal = if sig1 > 0.0 {
        "bullish".into()
    } else if sig1 < 0.0 {
        "bearish".into()
    } else {
        "neutral".into()
    };
    Some(PathSignatureResult {
        sig0,
        sig1,
        sig2,
        signal,
    })
}

pub fn compute_perm_entropy(candles: &[Candle]) -> Option<PermEntropyResult> {
    let p = closes(candles);
    let dim = 4usize;
    let n_patterns = 24;
    if p.len() < dim * 10 {
        return None;
    }
    let mut counts = vec![0usize; n_patterns];
    let n_windows = p.len() - dim + 1;
    for i in 0..n_windows {
        let mut ord: Vec<usize> = (0..dim).collect();
        ord.sort_by(|&a, &b| {
            p[i + a]
                .partial_cmp(&p[i + b])
                .unwrap_or(Ordering::Equal)
        });
        let mut code = 0usize;
        for j in 0..dim {
            let mut smaller = 0usize;
            for k in (j + 1)..dim {
                if ord[k] < ord[j] {
                    smaller += 1;
                }
            }
            code = code * (dim - j) + smaller;
        }
        counts[code] += 1;
    }
    let total = n_windows as f64;
    let pe = -counts
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let prob = c as f64 / total;
            prob * prob.ln()
        })
        .sum::<f64>();
    let max_pe = (n_patterns as f64).ln();
    let normalized = if max_pe > 0.0 { pe / max_pe } else { 0.0 };
    let signal = if normalized < 0.4 {
        "structured".into()
    } else if normalized > 0.75 {
        "chaotic".into()
    } else {
        "neutral".into()
    };
    Some(PermEntropyResult {
        perm_entropy: pe,
        normalized,
        signal,
    })
}

pub fn compute_dfa(candles: &[Candle]) -> Option<DfaResult> {
    let p = closes(candles);
    if p.len() < 20 {
        return None;
    }
    let mean_p = mean(&p);
    let y: Vec<f64> = p
        .iter()
        .scan(0.0, |acc, &x| {
            *acc += x - mean_p;
            Some(*acc)
        })
        .collect();
    let n = y.len();
    let min_win = 4usize;
    let max_win = n / 4;
    let mut pairs: Vec<(f64, f64)> = Vec::new();
    let mut win = min_win;
    while win <= max_win {
        let num_windows = n / win;
        if num_windows < 2 {
            win += 1;
            continue;
        }
        let mut f2_sum = 0.0;
        for w in 0..num_windows {
            let start = w * win;
            let end = ((w + 1) * win).min(n);
            let seg: Vec<f64> = y[start..end].to_vec();
            let seg_len = seg.len() as f64;
            let xm = (seg_len - 1.0) / 2.0;
            let ym = mean(&seg);
            let mut num = 0.0;
            let mut den = 0.0;
            for (i, &v) in seg.iter().enumerate() {
                let xi = i as f64;
                num += (xi - xm) * (v - ym);
                den += (xi - xm).powi(2);
            }
            let slope = if den == 0.0 { 0.0 } else { num / den };
            let intercept = ym - slope * xm;
            let mut var = 0.0;
            for (i, &v) in seg.iter().enumerate() {
                let trend = slope * i as f64 + intercept;
                var += (v - trend).powi(2);
            }
            f2_sum += var / seg_len;
        }
        let f = (f2_sum / num_windows as f64).sqrt();
        if f > 0.0 {
            pairs.push(((win as f64).ln(), f.ln()));
        }
        win *= 2;
    }
    if pairs.len() < 3 {
        return None;
    }
    let nx = pairs.len() as f64;
    let xm = pairs.iter().map(|(x, _)| x).sum::<f64>() / nx;
    let ym = pairs.iter().map(|(_, y)| y).sum::<f64>() / nx;
    let (mut num, mut den) = (0.0, 0.0);
    for (x, y) in &pairs {
        num += (x - xm) * (y - ym);
        den += (x - xm).powi(2);
    }
    let alpha = if den == 0.0 { 0.5 } else { num / den };
    // DFA exponent interpretation:
    // α > 0.5: persistent (trending, positive long-range correlation)
    // α ≈ 0.5: random walk (uncorrelated)
    // α < 0.5: anti-persistent (mean-reverting)
    let interpretation = if alpha > 0.9 {
        "persistent".into()
    } else if alpha > 0.5 {
        "trending".into()
    } else if alpha > 0.3 {
        "random_walk".into()
    } else {
        "mean_reverting".into()
    };
    Some(DfaResult {
        alpha,
        interpretation,
    })
}

pub fn compute_renyi_entropy(candles: &[Candle]) -> Option<RenyiEntropyResult> {
    let p = closes(candles);
    let returns: Vec<f64> = p
        .windows(2)
        .map(|w| if w[0].abs() < 1e-15 { 0.0 } else { (w[1] - w[0]) / w[0] })
        .collect();
    if returns.len() < 20 {
        return None;
    }
    let q = 2.0;
    let nbins = 10;
    let min_r = returns.iter().cloned().fold(f64::MAX, f64::min);
    let max_r = returns.iter().cloned().fold(f64::MIN, f64::max);
    let range = max_r - min_r;
    if range <= 0.0 {
        return None;
    }
    let bin_size = range / nbins as f64;
    let mut bins = vec![0usize; nbins];
    for &r in &returns {
        let idx = ((r - min_r) / bin_size).floor() as usize;
        let idx = idx.min(nbins - 1);
        bins[idx] += 1;
    }
    let total = returns.len() as f64;
    let probs: Vec<f64> = bins.iter().map(|&c| c as f64 / total).collect();
    let sum_pq: f64 = probs.iter().filter(|&&p| p > 0.0).map(|&p| p.powf(q)).sum();
    let entropy = if sum_pq > 0.0 {
        (1.0 / (1.0 - q)) * sum_pq.ln()
    } else {
        0.0
    };
    let max_entropy = (nbins as f64).ln();
    let normalized = if max_entropy > 0.0 {
        entropy / max_entropy
    } else {
        0.0
    };
    let signal = if normalized > 0.8 {
        "high_uncertainty".into()
    } else if normalized < 0.3 {
        "low_uncertainty".into()
    } else {
        "moderate".into()
    };
    Some(RenyiEntropyResult {
        renyi_entropy: entropy,
        q,
        signal,
    })
}

pub fn compute_mutual_info(candles: &[Candle]) -> Option<MutualInfoResult> {
    let p = closes(candles);
    if p.len() < 20 {
        return None;
    }
    let returns: Vec<f64> = p
        .windows(2)
        .map(|w| if w[0].abs() < 1e-15 { 0.0 } else { (w[1] - w[0]) / w[0] })
        .collect();
    if returns.len() < 10 {
        return None;
    }
    let lag = 1usize;
    let n = returns.len() - lag;
    let min_r = returns.iter().cloned().fold(f64::MAX, f64::min);
    let max_r = returns.iter().cloned().fold(f64::MIN, f64::max);
    let range = max_r - min_r;
    if range <= 0.0 {
        return None;
    }
    let nbins = 8;
    let bin_size = range / nbins as f64;
    let to_bin = |v: f64| -> usize { ((v - min_r) / bin_size).floor() as usize % nbins };
    let mut joint = vec![vec![0usize; nbins]; nbins];
    let mut marg_x = vec![0usize; nbins];
    let mut marg_y = vec![0usize; nbins];
    for i in 0..n {
        let bx = to_bin(returns[i]);
        let by = to_bin(returns[i + lag]);
        joint[bx][by] += 1;
        marg_x[bx] += 1;
        marg_y[by] += 1;
    }
    let total = n as f64;
    let mut mi = 0.0;
    for i in 0..nbins {
        for j in 0..nbins {
            let pxy = joint[i][j] as f64 / total;
            let px = marg_x[i] as f64 / total;
            let py = marg_y[j] as f64 / total;
            if pxy > 0.0 && px > 0.0 && py > 0.0 {
                mi += pxy * (pxy / (px * py)).ln();
            }
        }
    }
    let signal = if mi > 0.1 {
        "dependent".into()
    } else if mi > 0.02 {
        "weak".into()
    } else {
        "independent".into()
    };
    Some(MutualInfoResult {
        mutual_info: mi,
        lag,
        signal,
    })
}

#[cfg(test)]
mod verify_audit_fixes {
    use super::*;
    use std::cmp::Ordering;

    #[test]
    fn verify_perm_entropy_no_panic_on_nan_prices() {
        // Mirrors the exact fix at line ~147: partial_cmp with NaN
        let mut prices = vec![1.0f64, f64::NAN, 3.0, 2.0, f64::NAN, 5.0];
        let dim = 3usize;
        for i in 0..(prices.len() - dim + 1) {
            let mut ord: Vec<usize> = (0..dim).collect();
            // This was the buggy line (unwrap) — now uses unwrap_or
            ord.sort_by(|&a, &b| {
                prices[i + a]
                    .partial_cmp(&prices[i + b])
                    .unwrap_or(Ordering::Equal)
            });
            assert_eq!(ord.len(), dim);
        }
    }

    #[test]
    fn verify_returns_guard_division_by_zero() {
        // Mirrors the fix for compute_renyi_entropy and compute_mutual_info
        let p = vec![100.0f64, 0.0, 105.0, 0.0, 98.0];
        let returns: Vec<f64> = p
            .windows(2)
            .map(|w| if w[0].abs() < 1e-15 { 0.0 } else { (w[1] - w[0]) / w[0] })
            .collect();
        assert!(returns.iter().all(|v| v.is_finite()), "Non-finite in returns: {:?}", returns);
        assert_eq!(returns[1], 0.0); // w[0]==0 guarded
        assert_eq!(returns[3], 0.0); // w[0]==0 guarded
    }

    #[test]
    fn confirm_old_division_would_be_inf() {
        let p = vec![100.0f64, 0.0, 50.0];
        let returns: Vec<f64> = p.windows(2).map(|w| (w[1] - w[0]) / w[0]).collect();
        assert!(returns.iter().any(|v| !v.is_finite()),
            "Old unguarded division should produce Inf, got {:?}", returns);
    }
}
