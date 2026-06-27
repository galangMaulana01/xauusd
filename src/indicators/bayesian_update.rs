use serde::Serialize;

use crate::math::helpers::*;
use crate::math::structs::Candle;
use std::cmp::Ordering;

// ─── Result Structs ──────────────────────────────────────────────────────────

#[derive(Clone, Default, Serialize)]
pub struct IndicatorAccuracy {
    pub name: String,
    pub alpha: f64,
    pub beta: f64,
    pub expected_value: f64,
    pub weight: f64,
    pub total_predictions: usize,
    pub correct_predictions: usize,
}

#[derive(Clone, Default, Serialize)]
pub struct BayesianWeightsResult {
    pub indicators: Vec<IndicatorAccuracy>,
    pub ensemble_accuracy: f64,
    pub total_predictions: usize,
    pub best_indicator: String,
    pub worst_indicator: String,
}

#[derive(Clone, Default, Serialize)]
pub struct PredictionConfidenceResult {
    pub hit_rate: f64,
    pub recent_hit_rate: f64,
    pub regime_change_detected: bool,
    pub confidence_adjustment: f64,
    pub recent_window: usize,
    pub overall_window: usize,
}

#[derive(Clone, Default, Serialize)]
pub struct RegimeStateResult {
    pub regime_type: String,
    pub hurst_value: f64,
    pub volatility_level: String,
    pub volatility_value: f64,
    pub weight_multiplier: f64,
    pub trend_weight_mult: f64,
    pub mean_revert_weight_mult: f64,
    pub momentum_weight_mult: f64,
}

// ─── Indicator Signal Functions ──────────────────────────────────────────────
// Each returns: 1 = bullish, -1 = bearish, 0 = neutral

fn rsi_signal(candles: &[Candle]) -> i32 {
    let period = 14;
    let prices = closes(candles);
    if prices.len() < period + 1 {
        return 0;
    }
    let (mut gains, mut losses) = (0.0f64, 0.0f64);
    for i in 1..=period {
        let d = prices[prices.len() - i] - prices[prices.len() - i - 1];
        if d > 0.0 {
            gains += d;
        } else {
            losses -= d;
        }
    }
    let mut ag = gains / period as f64;
    let mut al = losses / period as f64;
    // Smooth remaining with Wilder's method
    for i in (period + 1)..prices.len() {
        let d = prices[prices.len() - i] - prices[prices.len() - i - 1];
        let g = if d > 0.0 { d } else { 0.0 };
        let l = if d < 0.0 { -d } else { 0.0 };
        ag = (ag * (period as f64 - 1.0) + g) / period as f64;
        al = (al * (period as f64 - 1.0) + l) / period as f64;
    }
    let rs = if al == 0.0 { 100.0 } else { ag / al };
    let rsi = 100.0 - 100.0 / (1.0 + rs);
    if rsi < 30.0 {
        1 // oversold -> bullish
    } else if rsi > 70.0 {
        -1 // overbought -> bearish
    } else {
        0
    }
}

fn macd_signal(candles: &[Candle]) -> i32 {
    let p = closes(candles);
    if p.len() < 35 {
        return 0;
    }
    let e12 = compute_ema_values(&p, 12);
    let e26 = compute_ema_values(&p, 26);
    if e12.is_empty() || e26.is_empty() {
        return 0;
    }
    let macd_now = e12.last().unwrap() - e26.last().unwrap();
    let macd_vals: Vec<f64> = e12.iter().zip(e26.iter()).map(|(a, b)| a - b).collect();
    let sig = compute_ema_values(&macd_vals, 9);
    let signal_now = if sig.is_empty() {
        macd_now
    } else {
        *sig.last().unwrap()
    };
    let histogram = macd_now - signal_now;
    let prev_hist = if macd_vals.len() >= 2 && sig.len() >= 2 {
        let prev_macd = macd_vals[macd_vals.len() - 2];
        let prev_sig = sig[sig.len() - 2];
        prev_macd - prev_sig
    } else {
        histogram
    };
    // Bullish cross: histogram goes from negative to positive
    if histogram > 0.0 && prev_hist <= 0.0 {
        1
    } else if histogram < 0.0 && prev_hist >= 0.0 {
        -1
    } else if histogram > 0.0 {
        1
    } else if histogram < 0.0 {
        -1
    } else {
        0
    }
}

fn stochastic_signal(candles: &[Candle]) -> i32 {
    let period: usize = 14;
    if candles.len() < period {
        return 0;
    }
    let (hs, ls, cs) = (highs(candles), lows(candles), closes(candles));
    let n = cs.len();
    let hh = highest(&hs[n - period..]);
    let ll = lowest(&ls[n - period..]);
    let k = if hh == ll {
        50.0
    } else {
        (cs.last().unwrap() - ll) / (hh - ll) * 100.0
    };
    // Compute %D (3-period SMA of %K)
    let mut ks = Vec::new();
    for i in (period + 1)..=n {
        let hh2 = highest(&hs[i - period..i]);
        let ll2 = lowest(&ls[i - period..i]);
        ks.push(if hh2 == ll2 {
            50.0
        } else {
            (cs[i - 1] - ll2) / (hh2 - ll2) * 100.0
        });
    }
    let d = if ks.len() < 3 {
        k
    } else {
        ks[ks.len() - 3..].iter().sum::<f64>() / 3.0
    };
    if k < 20.0 && k > d {
        1 // oversold and turning up
    } else if k > 80.0 && k < d {
        -1 // overbought and turning down
    } else if k < 20.0 {
        1
    } else if k > 80.0 {
        -1
    } else {
        0
    }
}

fn bollinger_signal(candles: &[Candle]) -> i32 {
    let period = 20;
    let prices = closes(candles);
    if prices.len() < period {
        return 0;
    }
    let r = &prices[prices.len() - period..];
    let m = mean(r);
    let sd = std_dev(r);
    if sd == 0.0 {
        return 0;
    }
    let upper = m + 2.0 * sd;
    let lower = m - 2.0 * sd;
    let last = *prices.last().unwrap();
    let percent_b = (last - lower) / (upper - lower);
    if percent_b < 0.0 {
        1 // below lower band -> bullish (mean reversion)
    } else if percent_b > 1.0 {
        -1 // above upper band -> bearish (mean reversion)
    } else if percent_b < 0.2 {
        1 // near lower band
    } else if percent_b > 0.8 {
        -1 // near upper band
    } else {
        0
    }
}

fn adx_signal(candles: &[Candle]) -> i32 {
    let period: usize = 14;
    if candles.len() < period * 2 {
        return 0;
    }
    let (hs, ls, cs) = (highs(candles), lows(candles), closes(candles));
    let n = hs.len();
    let mut plus_dm = Vec::with_capacity(n);
    let mut minus_dm = Vec::with_capacity(n);
    let mut trs = Vec::with_capacity(n);
    for i in 1..n {
        let (h, h1) = (hs[i], hs[i - 1]);
        let (l, l1) = (ls[i], ls[i - 1]);
        let (up, down) = (h - h1, l1 - l);
        plus_dm.push(if up > down && up > 0.0 { up } else { 0.0 });
        minus_dm.push(if down > up && down > 0.0 { down } else { 0.0 });
        let tr = (h - l)
            .max((h - cs[i - 1]).abs())
            .max((l - cs[i - 1]).abs());
        trs.push(tr);
    }
    let m = trs.len();
    if m < period {
        return 0;
    }
    let mut atr = trs[..period].iter().sum::<f64>() / period as f64;
    let mut s_plus = plus_dm[..period].iter().sum::<f64>() / period as f64;
    let mut s_minus = minus_dm[..period].iter().sum::<f64>() / period as f64;
    for i in period..m {
        atr = (atr * (period as f64 - 1.0) + trs[i]) / period as f64;
        s_plus = (s_plus * (period as f64 - 1.0) + plus_dm[i]) / period as f64;
        s_minus = (s_minus * (period as f64 - 1.0) + minus_dm[i]) / period as f64;
    }
    let pdi = if atr > 0.0 { s_plus / atr * 100.0 } else { 0.0 };
    let ndi = if atr > 0.0 {
        s_minus / atr * 100.0
    } else {
        0.0
    };
    let dx = if (pdi + ndi) == 0.0 {
        0.0
    } else {
        (pdi - ndi).abs() / (pdi + ndi) * 100.0
    };
    // ADX measures trend strength, +DI/-DI determine direction
    if dx > 20.0 && pdi > ndi {
        1 // strong uptrend
    } else if dx > 20.0 && ndi > pdi {
        -1 // strong downtrend
    } else {
        0 // weak trend or no clear direction
    }
}

fn cci_signal(candles: &[Candle]) -> i32 {
    let period: usize = 20;
    if candles.len() < period {
        return 0;
    }
    let tp = typical(candles);
    let recent = &tp[tp.len() - period..];
    let m = mean(recent);
    let mad: f64 = recent.iter().map(|v| (v - m).abs()).sum::<f64>() / period as f64;
    let cci = if mad == 0.0 {
        0.0
    } else {
        (tp.last().unwrap() - m) / (0.015 * mad)
    };
    if cci < -100.0 {
        1 // oversold -> bullish
    } else if cci > 100.0 {
        -1 // overbought -> bearish
    } else {
        0
    }
}

// ─── Hurst Exponent (R/S Analysis) ──────────────────────────────────────────

fn compute_hurst_exponent(candles: &[Candle]) -> Option<f64> {
    let p = closes(candles);
    let log_ret: Vec<f64> = p
        .windows(2)
        .map(|w| {
            if w[0].abs() < 1e-15 || w[1] <= 0.0 {
                0.0
            } else {
                (w[1] / w[0]).ln()
            }
        })
        .collect();
    let total = log_ret.len();
    if total < 20 {
        return None;
    }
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
}

// ─── Volatility Metric ──────────────────────────────────────────────────────

fn compute_normalized_volatility(candles: &[Candle]) -> f64 {
    if candles.len() < 14 {
        return 0.0;
    }
    let mut trs = Vec::new();
    for i in 1..candles.len() {
        let (h, l, pc) = (
            candles[i].high as f64,
            candles[i].low as f64,
            candles[i - 1].close as f64,
        );
        let tr = (h - l).max((h - pc).abs()).max((l - pc).abs());
        trs.push(tr);
    }
    let period = 14usize;
    if trs.len() < period {
        return 0.0;
    }
    let mut atr = trs[..period].iter().sum::<f64>() / period as f64;
    for i in period..trs.len() {
        atr = (atr * (period as f64 - 1.0) + trs[i]) / period as f64;
    }
    let last_close = candles.last().unwrap().close as f64;
    if last_close == 0.0 {
        0.0
    } else {
        atr / last_close * 100.0
    }
}

// ─── Public API ──────────────────────────────────────────────────────────────

/// Compute Bayesian posterior weights for each indicator using a Beta(1,1)
/// prior and updating based on historical prediction accuracy over the last
/// 200 candles.
pub fn compute_bayesian_weights(candles: &[Candle]) -> Option<BayesianWeightsResult> {
    let window = 200usize;
    if candles.len() < window + 2 {
        return None;
    }

    // Use candles[..window] to generate signals, and candles[1..window+1]
    // as the "next candle" to check correctness.
    let eval_candles = &candles[..window + 1];

    // Indicator names and signal functions
    let indicators: Vec<(&str, fn(&[Candle]) -> i32)> = vec![
        ("RSI", rsi_signal),
        ("MACD", macd_signal),
        ("Stochastic", stochastic_signal),
        ("Bollinger", bollinger_signal),
        ("ADX", adx_signal),
        ("CCI", cci_signal),
    ];

    let mut results: Vec<IndicatorAccuracy> = Vec::new();

    for &(name, signal_fn) in &indicators {
        // Start with Beta(1,1) uniform prior
        let mut alpha = 1.0f64;
        let mut beta = 1.0f64;
        let mut total = 0usize;
        let mut correct = 0usize;

        // For each candle i in [1..window], compute signal using candles up to i,
        // then check against candle i+1 direction.
        for i in 20..window {
            // Need enough history for signal computation
            let slice = &eval_candles[..=i];
            let sig = signal_fn(slice);
            if sig == 0 {
                continue; // neutral predictions don't count
            }

            // Actual next candle direction
            let actual_close = eval_candles[i + 1].close as f64;
            let current_close = eval_candles[i].close as f64;
            let actual_direction = if actual_close > current_close {
                1
            } else if actual_close < current_close {
                -1
            } else {
                0
            };
            if actual_direction == 0 {
                continue;
            }

            total += 1;
            if sig == actual_direction {
                correct += 1;
                alpha += 1.0;
            } else {
                beta += 1.0;
            }
        }

        let expected_value = alpha / (alpha + beta);
        results.push(IndicatorAccuracy {
            name: name.to_string(),
            alpha,
            beta,
            expected_value,
            weight: 0.0, // filled after normalization
            total_predictions: total,
            correct_predictions: correct,
        });
    }

    // Normalize weights by posterior expected values
    let total_ev: f64 = results.iter().map(|r| r.expected_value).sum();
    if total_ev == 0.0 {
        return None;
    }
    for r in &mut results {
        r.weight = r.expected_value / total_ev;
    }

    // Compute overall ensemble accuracy (weighted)
    let ensemble_accuracy: f64 = results
        .iter()
        .map(|r| {
            let acc = if r.total_predictions > 0 {
                r.correct_predictions as f64 / r.total_predictions as f64
            } else {
                0.5
            };
            r.weight * acc
        })
        .sum();

    let total_predictions: usize = results.iter().map(|r| r.total_predictions).sum();

    // Find best and worst
    let best = results
        .iter()
        .max_by(|a, b| {
            a.expected_value
                .partial_cmp(&b.expected_value)
                .unwrap_or(Ordering::Equal)
        })
        .map(|r| r.name.clone())
        .unwrap_or_default();
    let worst = results
        .iter()
        .min_by(|a, b| {
            a.expected_value
                .partial_cmp(&b.expected_value)
                .unwrap_or(Ordering::Equal)
        })
        .map(|r| r.name.clone())
        .unwrap_or_default();

    Some(BayesianWeightsResult {
        indicators: results,
        ensemble_accuracy,
        total_predictions,
        best_indicator: best,
        worst_indicator: worst,
    })
}

/// Compute prediction confidence metrics by simulating recent prediction
/// outcomes and comparing recent vs overall accuracy.
pub fn compute_prediction_confidence(candles: &[Candle]) -> Option<PredictionConfidenceResult> {
    let min_len = 100usize;
    if candles.len() < min_len {
        return None;
    }

    let window = 200usize.min(candles.len() - 1);
    let recent_window = 20usize.min(window / 2);

    let signal_fns: Vec<fn(&[Candle]) -> i32> = vec![
        rsi_signal,
        macd_signal,
        stochastic_signal,
        bollinger_signal,
        adx_signal,
        cci_signal,
    ];

    // Collect prediction outcomes: (was_correct, confidence_proxy)
    // confidence_proxy = fraction of indicators that agree
    let mut outcomes: Vec<(bool, f64)> = Vec::new();

    for i in 20..window {
        let slice = &candles[..=i];
        let actual_close = candles[i + 1].close as f64;
        let current_close = candles[i].close as f64;
        let actual_direction = if actual_close > current_close {
            1
        } else if actual_close < current_close {
            -1
        } else {
            0
        };
        if actual_direction == 0 {
            continue;
        }

        let mut bullish_count = 0i32;
        let mut bearish_count = 0i32;
        let mut total_active = 0i32;

        for &fn_ in &signal_fns {
            let sig = fn_(slice);
            if sig != 0 {
                total_active += 1;
                if sig == 1 {
                    bullish_count += 1;
                } else {
                    bearish_count += 1;
                }
            }
        }

        if total_active == 0 {
            continue;
        }

        let ensemble_signal = if bullish_count > bearish_count {
            1
        } else if bearish_count > bullish_count {
            -1
        } else {
            0
        };
        if ensemble_signal == 0 {
            continue;
        }

        let confidence = if bullish_count > bearish_count {
            bullish_count as f64 / total_active as f64
        } else {
            bearish_count as f64 / total_active as f64
        };

        let correct = ensemble_signal == actual_direction;
        outcomes.push((correct, confidence));
    }

    if outcomes.is_empty() {
        return None;
    }

    let total = outcomes.len();
    let total_correct = outcomes.iter().filter(|(c, _)| *c).count();
    let hit_rate = total_correct as f64 / total as f64;

    let recent_n = recent_window.min(total);
    let recent_outcomes = &outcomes[total - recent_n..];
    let recent_correct = recent_outcomes.iter().filter(|(c, _)| *c).count();
    let recent_hit_rate = recent_correct as f64 / recent_n as f64;

    // Confidence when correct vs incorrect
    let conf_correct: f64 = outcomes
        .iter()
        .filter(|(c, _)| *c)
        .map(|(_, conf)| conf)
        .sum::<f64>()
        / total_correct.max(1) as f64;

    let conf_incorrect: f64 = outcomes
        .iter()
        .filter(|(c, _)| !*c)
        .map(|(_, conf)| conf)
        .sum::<f64>()
        / (total - total_correct).max(1) as f64;

    // Regime change detection: recent accuracy significantly worse than overall
    let regime_change = recent_hit_rate < hit_rate - 0.1;

    // Confidence adjustment: scale based on recent performance
    // If recent > overall, boost confidence; if recent < overall, reduce
    let confidence_adjustment = if hit_rate > 0.0 {
        let raw = recent_hit_rate / hit_rate;
        // Clamp between 0.5 and 1.5
        raw.clamp(0.5, 1.5)
    } else {
        1.0
    };

    // Factor in confidence calibration: when correct predictions had higher
    // confidence than incorrect ones, the model is well-calibrated
    let calibration_factor = if conf_incorrect > 0.0 {
        (conf_correct / conf_incorrect).clamp(0.8, 1.2)
    } else {
        1.0
    };

    Some(PredictionConfidenceResult {
        hit_rate,
        recent_hit_rate,
        regime_change_detected: regime_change,
        confidence_adjustment: confidence_adjustment * calibration_factor,
        recent_window: recent_n,
        overall_window: total,
    })
}

/// Classify the current market regime using Hurst exponent and volatility,
/// then compute regime-specific weight multipliers for different signal types.
pub fn compute_regime_state(candles: &[Candle]) -> Option<RegimeStateResult> {
    if candles.len() < 50 {
        return None;
    }

    let hurst = compute_hurst_exponent(candles).unwrap_or(0.5);
    let vol = compute_normalized_volatility(candles);

    // Classify volatility level using historical ATR percentiles
    // For gold, normalized ATR > 1.0% is high volatility
    let vol_threshold_high = 1.0f64;
    let vol_threshold_low = 0.3f64;
    let is_high_vol = vol > vol_threshold_high;
    let is_low_vol = vol < vol_threshold_low;
    let vol_level = if is_high_vol {
        "high".to_string()
    } else if is_low_vol {
        "low".to_string()
    } else {
        "moderate".to_string()
    };

    // Classify into 4 regimes
    let (regime_type, trend_mult, mr_mult, mom_mult): (String, f64, f64, f64) = if hurst > 0.55 && !is_high_vol {
        // Trending Low Vol: follow trend signals confidently
        (
            "trending_low_vol".to_string(),
            1.3,  // boost trend signals
            0.6,  // reduce mean-reversion
            1.2,  // momentum is useful
        )
    } else if hurst > 0.55 && is_high_vol {
        // Trending High Vol: cautious trend following
        (
            "trending_high_vol".to_string(),
            1.1,  // slight boost for trend
            0.5,  // strongly reduce mean-reversion
            1.0,  // neutral momentum
        )
    } else if hurst < 0.45 && !is_high_vol {
        // Mean-Reverting Low Vol: fade extremes
        (
            "mean_reverting_low_vol".to_string(),
            0.7,  // reduce trend signals
            1.4,  // boost mean-reversion
            0.8,  // reduce momentum
        )
    } else if hurst < 0.45 && is_high_vol {
        // Mean-Reverting High Vol: avoid / reduce position
        (
            "mean_reverting_high_vol".to_string(),
            0.5,  // strongly reduce trend
            1.0,  // mean-reversion risky in high vol
            0.5,  // reduce momentum
        )
    } else {
        // Random walk / indeterminate
        (
            "random_walk".to_string(),
            1.0,
            1.0,
            1.0,
        )
    };

    // Compute overall weight multiplier (geometric mean of the three)
    let product = trend_mult * mr_mult * mom_mult;
    let overall_mult = product.powf(1.0_f64 / 3.0);

    Some(RegimeStateResult {
        regime_type,
        hurst_value: hurst,
        volatility_level: vol_level,
        volatility_value: vol,
        weight_multiplier: overall_mult,
        trend_weight_mult: trend_mult,
        mean_revert_weight_mult: mr_mult,
        momentum_weight_mult: mom_mult,
    })
}

#[cfg(test)]
mod verify_audit_fixes {
    use super::*;
    use std::cmp::Ordering;

    #[test]
    fn verify_max_by_min_by_no_panic_with_nan() {
        // Mirrors the fix at lines ~479,~484: partial_cmp unwrap
        struct EV { name: String, val: f64 }
        let items = vec![
            EV { name: "A".into(), val: 0.6 },
            EV { name: "B".into(), val: f64::NAN },
            EV { name: "C".into(), val: 0.4 },
            EV { name: "D".into(), val: 0.8 },
        ];
        // Should not panic
        let best = items.iter().max_by(|a, b| {
            a.val.partial_cmp(&b.val).unwrap_or(Ordering::Equal)
        });
        let worst = items.iter().min_by(|a, b| {
            a.val.partial_cmp(&b.val).unwrap_or(Ordering::Equal)
        });
        assert!(best.is_some());
        assert!(worst.is_some());
    }

    #[test]
    fn verify_log_returns_guard_zero_price() {
        // Mirrors the fix at line ~282: log returns with zero/negative prices
        let p = vec![100.0f64, 0.0, 50.0, 200.0];
        let log_ret: Vec<f64> = p
            .windows(2)
            .map(|w| {
                if w[0].abs() < 1e-15 || w[1] <= 0.0 {
                    0.0
                } else {
                    (w[1] / w[0]).ln()
                }
            })
            .collect();
        assert!(log_ret.iter().all(|v| v.is_finite()),
            "Non-finite in log_ret: {:?}", log_ret);
        assert_eq!(log_ret[0], 0.0); // w[0]=100,w[1]=0: w[1]<=0 → 0
        assert_eq!(log_ret[1], 0.0); // w[0]=0 → guarded
        // log_ret[2]: w[0]=50, w[1]=200 → (200/50).ln = ln(4)
        assert!((log_ret[2] - 4.0f64.ln()).abs() < 1e-10);
    }

    #[test]
    fn confirm_old_log_returns_would_be_nan() {
        let p = vec![100.0f64, 0.0, 50.0];
        let log_ret: Vec<f64> = p.windows(2).map(|w| (w[1] / w[0]).ln()).collect();
        assert!(log_ret.iter().any(|v| !v.is_finite()),
            "Old unguarded log returns should produce Inf/NaN, got {:?}", log_ret);
    }
}
