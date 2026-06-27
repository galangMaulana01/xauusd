use crate::math::helpers::*;
use crate::math::structs::*;

pub fn compute_correlation_result(candles: &[Candle]) -> Option<CorrelationResult> {
    let p = closes(candles);
    if p.len() < 10 {
        return None;
    }
    let ret: Vec<f64> = p.windows(2).map(|w| (w[1] - w[0]) / w[0]).collect();
    if ret.len() < 3 {
        return None;
    }
    let n = ret.len() - 1;
    let (r0, r1) = (&ret[..n], &ret[1..]);
    let (m0, m1) = (mean(r0), mean(r1));
    let (mut num, mut d0, mut d1) = (0.0, 0.0, 0.0);
    for i in 0..n {
        num += (r0[i] - m0) * (r1[i] - m1);
        d0 += (r0[i] - m0).powi(2);
        d1 += (r1[i] - m1).powi(2);
    }
    let c = if (d0 * d1).sqrt() == 0.0 {
        0.0
    } else {
        num / (d0 * d1).sqrt()
    };
    let interp = if c > 0.3 {
        "trending".into()
    } else if c < -0.3 {
        "mean_reverting".into()
    } else {
        "random".into()
    };
    Some(CorrelationResult {
        auto_corr_lag1: c,
        interpretation: interp,
    })
}

pub fn compute_entropy_result(candles: &[Candle]) -> Option<EntropyResult> {
    let p = closes(candles);
    if p.len() < 30 {
        return None;
    }
    let sd = std_dev(&p);
    fn count_matches(data: &[f64], m: usize, r: f64) -> usize {
        let n = data.len();
        let mut cnt = 0;
        for i in 0..(n - m) {
            for j in (i + 1)..(n - m + 1) {
                if (0..m).all(|k| (data[i + k] - data[j + k]).abs() < r) {
                    cnt += 1;
                }
            }
        }
        cnt
    }
    let r = 0.2 * sd;
    let b = count_matches(&p, 2, r);
    let a = count_matches(&p, 3, r);
    let se = if b > 0 && a > 0 {
        Some(-((a as f64 / b as f64).ln()))
    } else {
        None
    };

    let log_ret: Vec<f64> = p.windows(2).map(|w| (w[1] / w[0]).ln()).collect();
    let total = log_ret.len();
    let hurst = if total >= 20 {
        let max_n = (total / 4).max(5);
        let mut rs_pairs: Vec<(f64, f64)> = Vec::new();
        let mut bs = 5;
        while bs <= max_n {
            let num_sub = total / bs;
            if num_sub >= 2 {
                let mut rs_sum = 0.0;
                let mut cnt = 0;
                for b in 0..num_sub {
                    let sub: Vec<f64> = log_ret[b * bs..((b + 1) * bs).min(total)].to_vec();
                    if sub.len() < 2 {
                        continue;
                    }
                    let m = mean(&sub);
                    let dev: Vec<f64> = sub.iter().map(|x| x - m).collect();
                    let cum: Vec<f64> = dev
                        .iter()
                        .scan(0.0, |a, &x| {
                            *a += x;
                            Some(*a)
                        })
                        .collect();
                    let r_val = cum.iter().cloned().fold(f64::MIN, f64::max)
                        - cum.iter().cloned().fold(f64::MAX, f64::min);
                    let s = std_dev(&sub);
                    if s > 0.0 {
                        rs_sum += r_val / s;
                        cnt += 1;
                    }
                }
                if cnt > 0 {
                    let mrs = rs_sum / cnt as f64;
                    if mrs > 0.0 {
                        rs_pairs.push(((bs as f64).ln(), mrs.ln()));
                    }
                }
            }
            bs *= 2;
        }
        if rs_pairs.len() >= 3 {
            let nx = rs_pairs.len() as f64;
            let xm = rs_pairs.iter().map(|(x, _)| x).sum::<f64>() / nx;
            let ym = rs_pairs.iter().map(|(_, y)| y).sum::<f64>() / nx;
            let (mut num, mut den) = (0.0, 0.0);
            for (x, y) in &rs_pairs {
                num += (x - xm) * (y - ym);
                den += (x - xm).powi(2);
            }
            Some((if den == 0.0 { 0.5 } else { num / den }).clamp(0.0, 1.0))
        } else {
            None
        }
    } else {
        None
    };
    let mt = match hurst {
        Some(h) if h > 0.55 => "trending".into(),
        Some(h) if h < 0.45 => "mean_reverting".into(),
        _ => "random_walk".into(),
    };
    Some(EntropyResult {
        sample_entropy: se,
        hurst_exponent: hurst,
        market_type: mt,
    })
}

pub fn compute_zscore_result(candles: &[Candle]) -> Option<ZScoreResult> {
    let p = closes(candles);
    if p.len() < 10 {
        return None;
    }
    let last = *p.last().unwrap_or(&0.0);
    let m = mean(&p);
    let sd = std_dev(&p);
    let z = if sd == 0.0 { 0.0 } else { (last - m) / sd };
    Some(ZScoreResult {
        z_score: z,
        outlier: z.abs() > 3.0,
    })
}

pub fn compute_kalman(candles: &[Candle]) -> Option<KalmanResult> {
    if candles.len() < 3 {
        return None;
    }
    let p = closes(candles);
    let mut x = p[0];
    let mut vel = 0.0;
    let mut p_est = 1.0;
    let q = 0.01;
    let r = 1.0;
    for i in 1..p.len() {
        x = x + vel;
        p_est = p_est + q;
        let k = p_est / (p_est + r);
        let residual = p[i] - x;
        x = x + k * residual;
        vel = vel + k * residual * 0.1;
        p_est = (1.0 - k) * p_est;
    }
    let residual = p.last().unwrap() - x;
    Some(KalmanResult {
        estimated: x,
        velocity: vel,
        residual,
    })
}

pub fn compute_markov(candles: &[Candle]) -> Option<MarkovResult> {
    if candles.len() < 10 {
        return None;
    }
    let p = closes(candles);
    let mut up_up = 0;
    let mut up_down = 0;
    let mut down_up = 0;
    let mut down_down = 0;
    for i in 2..p.len() {
        let prev_up = p[i - 1] > p[i - 2];
        let curr_up = p[i] > p[i - 1];
        match (prev_up, curr_up) {
            (true, true) => up_up += 1,
            (true, false) => up_down += 1,
            (false, true) => down_up += 1,
            (false, false) => down_down += 1,
        }
    }
    let total_up = up_up + up_down;
    let total_down = down_up + down_down;
    let p_ug_up = if total_up == 0 {
        0.5
    } else {
        up_up as f64 / total_up as f64
    };
    let p_dg_down = if total_down == 0 {
        0.5
    } else {
        down_down as f64 / total_down as f64
    };
    let steady_up = if (1.0 - p_ug_up + 1.0 - p_dg_down) == 0.0 {
        0.5
    } else {
        (1.0 - p_dg_down) / (2.0 - p_ug_up - p_dg_down)
    };
    let regime = if steady_up > 0.6 {
        "bullish_biased".into()
    } else if steady_up < 0.4 {
        "bearish_biased".into()
    } else {
        "neutral".into()
    };
    Some(MarkovResult {
        p_up_given_up: p_ug_up,
        p_down_given_down: p_dg_down,
        steady_state_up: steady_up,
        regime,
    })
}

pub fn compute_ou_process(candles: &[Candle]) -> Option<OUProcessResult> {
    let p = closes(candles);
    if p.len() < 10 {
        return None;
    }
    let dt = 1.0;
    let mut sum_x = 0.0;
    let mut sum_y = 0.0;
    let mut sum_xy = 0.0;
    let mut sum_x2 = 0.0;
    let n = p.len() - 1;
    for i in 1..p.len() {
        let x = p[i - 1];
        let y = p[i] - p[i - 1];
        sum_x += x;
        sum_y += y;
        sum_xy += x * y;
        sum_x2 += x * x;
    }
    let b = if n as f64 * sum_x2 - sum_x * sum_x == 0.0 {
        0.0
    } else {
        (n as f64 * sum_xy - sum_x * sum_y) / (n as f64 * sum_x2 - sum_x * sum_x)
    };
    let theta = -b;
    let mu = if theta == 0.0 {
        p.iter().sum::<f64>() / p.len() as f64
    } else {
        (b * sum_x - sum_y) / (n as f64 * b)
    };
    let mut resid2 = 0.0;
    for i in 1..p.len() {
        let expected = p[i - 1] + theta * (mu - p[i - 1]) * dt;
        let res = p[i] - expected;
        resid2 += res * res;
    }
    let sigma = (resid2 / n as f64).sqrt();
    let half_life = if theta > 0.0 {
        2.0_f64.ln() / theta
    } else {
        0.0
    };
    Some(OUProcessResult {
        theta,
        mu,
        sigma,
        half_life,
    })
}

pub fn compute_fractal_dim(candles: &[Candle]) -> Option<FractalDimResult> {
    let p = closes(candles);
    if p.len() < 10 {
        return None;
    }
    let n = p.len() - 1;
    let path_len: f64 = p.windows(2).map(|w| (w[1] - w[0]).abs()).sum();
    let first = p[0];
    let last = p[p.len() - 1];
    let d = (0..p.len())
        .map(|i| (p[i] - first).abs())
        .fold(0.0, f64::max)
        .max((last - first).abs());
    let fractal_dim = if d <= 0.0 || path_len <= 0.0 || n == 0 {
        1.0
    } else {
        // Box-counting / divider dimension for a time series graph:
        // D = 1 + ln(path_len / d) / ln(n)
        // where L = path length, d = diameter (max distance from first point)
        1.0 + (path_len / d).ln() / (n as f64).ln()
    };
    let hurst_from_fd = (2.0 - fractal_dim).clamp(0.0, 1.0);
    let market_type = if hurst_from_fd > 0.55 {
        "trending".into()
    } else if hurst_from_fd < 0.45 {
        "mean_reverting".into()
    } else {
        "random".into()
    };
    Some(FractalDimResult {
        fractal_dim,
        hurst_from_fd,
        market_type,
    })
}

pub fn compute_skewness(candles: &[Candle]) -> Option<SkewnessResult> {
    let p = closes(candles);
    if p.len() < 5 {
        return None;
    }
    let m = mean(&p);
    let sd = std_dev(&p);
    if sd == 0.0 {
        return None;
    }
    let n = p.len() as f64;
    // Sample skewness with correction: n/((n-1)*(n-2)) * sum((xi-mean)/s)^3
    let correction = n / ((n - 1.0) * (n - 2.0));
    let skew = correction * p.iter().map(|&v| ((v - m) / sd).powi(3)).sum::<f64>();
    let signal = if skew > 0.5 {
        "right_skewed".into()
    } else if skew < -0.5 {
        "left_skewed".into()
    } else {
        "symmetric".into()
    };
    Some(SkewnessResult {
        skewness: skew,
        signal,
    })
}

pub fn compute_kurtosis(candles: &[Candle]) -> Option<KurtosisResult> {
    let p = closes(candles);
    if p.len() < 5 {
        return None;
    }
    let m = mean(&p);
    let sd = std_dev(&p);
    if sd == 0.0 {
        return None;
    }
    let n = p.len() as f64;
    // Fisher-Pearson corrected excess kurtosis (unbiased estimator)
    let m4: f64 = p.iter().map(|&v| ((v - m) / sd).powi(4)).sum::<f64>();
    let kurt = (n * (n + 1.0) / ((n - 1.0) * (n - 2.0) * (n - 3.0))) * m4
        - 3.0 * (n - 1.0).powi(2) / ((n - 2.0) * (n - 3.0));
    let signal = if kurt > 1.0 {
        "leptokurtic".into()
    } else if kurt < -0.5 {
        "platykurtic".into()
    } else {
        "mesokurtic".into()
    };
    Some(KurtosisResult {
        kurtosis: kurt,
        signal,
    })
}

pub fn compute_hill_tail(candles: &[Candle]) -> Option<HillTailResult> {
    let p = closes(candles);
    if p.len() < 20 {
        return None;
    }
    let returns: Vec<f64> = p.windows(2).map(|w| (w[1] - w[0]) / w[0]).collect();
    let mut abs_ret: Vec<f64> = returns.iter().map(|&r| r.abs()).collect();
    abs_ret.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let k = (abs_ret.len() as f64).sqrt() as usize;
    let k = k.max(5).min(abs_ret.len() / 2);
    if k < 2 {
        return None;
    }
    let threshold = abs_ret[k];
    if threshold <= 0.0 {
        return None;
    }
    let sum_ln: f64 = abs_ret[..k].iter().map(|&x| (x / threshold).ln()).sum();
    let tail_index = if sum_ln > 0.0 { k as f64 / sum_ln } else { 0.0 };
    let signal = if tail_index < 2.0 {
        "fat_tailed".into()
    } else if tail_index < 4.0 {
        "moderate".into()
    } else {
        "thin_tailed".into()
    };
    Some(HillTailResult { tail_index, signal })
}

pub fn compute_variance_ratio(candles: &[Candle]) -> Option<VarianceRatioResult> {
    let p = closes(candles);
    if p.len() < 30 {
        return None;
    }
    let returns: Vec<f64> = p.windows(2).map(|w| (w[1] - w[0]) / w[0]).collect();
    let n = returns.len();
    if n < 10 {
        return None;
    }
    let q = 2usize;
    let r1_var = variance(&returns);
    let rq: Vec<f64> = returns.windows(q).map(|w| w.iter().sum()).collect();
    let rq_var = variance(&rq);
    let vr = if r1_var == 0.0 {
        1.0
    } else {
        rq_var / (q as f64 * r1_var)
    };
    let theta = 2.0 * (2.0 * q as f64 - 1.0) * (q as f64 - 1.0) / (3.0 * q as f64);
    let z = if theta <= 0.0 {
        0.0
    } else {
        (vr - 1.0) * (n as f64).sqrt() / theta.sqrt()
    };
    let signal = if z.abs() > 2.0 {
        "not_random_walk".into()
    } else {
        "random_walk".into()
    };
    Some(VarianceRatioResult {
        vr_stat: vr,
        z_score: z,
        signal,
    })
}
