#[allow(unused_imports)]
use crate::math::helpers::{closes, highs, lows, mean};
use crate::math::structs::Candle;
use serde::Serialize;

// ─── Result Structs ────────────────────────────────────────────────────────

#[derive(Clone, Default, Serialize)]
pub struct MaxAdverseExcursionResult {
    pub mae_pct: f64,
    pub worst_case_direction: String,
}

#[derive(Clone, Default, Serialize)]
pub struct MaxFavorableExcursionResult {
    pub mfe_pct: f64,
    pub efficiency_ratio: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct OmegaThresholdResult {
    pub omega_neg1: f64,
    pub omega_0: f64,
    pub omega_half: f64,
    pub omega_1: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct GainToPainResult {
    pub gpr: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct TailRatioResult {
    pub tail_ratio: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct ProfitFactorResult {
    pub profit_factor: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct CalmarRatioResult {
    pub calmar_ratio: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct SterlingRatioResult {
    pub sterling_ratio: f64,
}

// ─── Helpers ──────────────────────────────────────────────────────────────

fn compute_returns(candles: &[Candle]) -> Vec<f64> {
    let c = closes(candles);
    if c.len() < 2 {
        return vec![];
    }
    c.windows(2)
        .filter(|w| w[0] != 0.0)
        .map(|w| (w[1] - w[0]) / w[0])
        .collect()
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

/// Compute max drawdown from a series of closing prices (as a fraction).
fn max_drawdown_from_prices(prices: &[f64]) -> f64 {
    if prices.is_empty() {
        return 0.0;
    }
    let mut peak = prices[0];
    let mut max_dd = 0.0f64;
    for &price in &prices[1..] {
        if price > peak {
            peak = price;
        }
        let dd = if peak > 0.0 { (peak - price) / peak } else { 0.0 };
        if dd > max_dd {
            max_dd = dd;
        }
    }
    max_dd
}

/// Compute all individual drawdown periods from a price series.
/// Returns the drawdown depth (as fraction) for each drawdown period.
fn all_drawdown_periods(prices: &[f64]) -> Vec<f64> {
    if prices.is_empty() {
        return vec![];
    }
    let mut drawdowns = Vec::new();
    let mut peak = prices[0];
    let mut in_drawdown = false;
    let mut current_dd = 0.0f64;

    for &price in &prices[1..] {
        if price > peak {
            // End of any drawdown
            if in_drawdown {
                drawdowns.push(current_dd);
                in_drawdown = false;
                current_dd = 0.0;
            }
            peak = price;
        } else {
            let dd = if peak > 0.0 { (peak - price) / peak } else { 0.0 };
            if dd > 0.0 {
                in_drawdown = true;
                current_dd = dd;
            }
        }
    }
    // Capture final drawdown if still in one
    if in_drawdown && current_dd > 0.0 {
        drawdowns.push(current_dd);
    }
    drawdowns
}

// ─── 1. Maximum Adverse Excursion (MAE) ──────────────────────────────────

pub fn maximum_adverse_excursion(candles: &[Candle]) -> Option<MaxAdverseExcursionResult> {
    if candles.len() < 2 {
        return None;
    }

    // Use last 20 candles as a synthetic 'trade window' (long entry at first close)
    let window = if candles.len() > 20 {
        &candles[candles.len() - 20..]
    } else {
        candles
    };

    let entry_price = window[0].close as f64;
    if entry_price == 0.0 {
        return None;
    }

    let low_prices = lows(window);
    let lowest_during_trade = low_prices.iter().cloned().fold(f64::MAX, f64::min);

    let mae = entry_price - lowest_during_trade;
    let mae_pct = (mae / entry_price) * 100.0;

    let close_prices = closes(window);
    let exit_price = *close_prices.last().unwrap_or(&entry_price);
    let direction = if exit_price < entry_price {
        "adverse_long".to_string()
    } else {
        "favorable_long".to_string()
    };

    Some(MaxAdverseExcursionResult {
        mae_pct,
        worst_case_direction: direction,
    })
}

// ─── 2. Maximum Favorable Excursion (MFE) ────────────────────────────────

pub fn maximum_favorable_excursion(candles: &[Candle]) -> Option<MaxFavorableExcursionResult> {
    if candles.len() < 2 {
        return None;
    }

    let window = if candles.len() > 20 {
        &candles[candles.len() - 20..]
    } else {
        candles
    };

    let entry_price = window[0].close as f64;
    if entry_price == 0.0 {
        return None;
    }

    let high_prices = highs(window);
    let highest_during_trade = high_prices.iter().cloned().fold(f64::MIN, f64::max);

    let mfe = highest_during_trade - entry_price;
    let mfe_pct = (mfe / entry_price) * 100.0;

    // Efficiency ratio = actual profit / MFE
    let exit_price = window.last().map(|c| c.close as f64).unwrap_or(entry_price);
    let actual_profit = exit_price - entry_price;
    let efficiency_ratio = if mfe > 0.0 { actual_profit / mfe } else { 0.0 };

    Some(MaxFavorableExcursionResult {
        mfe_pct,
        efficiency_ratio,
    })
}

// ─── 3. Omega Ratio (threshold variants) ─────────────────────────────────

pub fn omega_ratio_thresholds(candles: &[Candle]) -> Option<OmegaThresholdResult> {
    let rets = compute_returns(candles);
    if rets.is_empty() {
        return None;
    }

    let thresholds = [-0.01, 0.0, 0.005, 0.01];

    let compute_omega = |threshold: f64| -> f64 {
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
            if gains > 0.0 {
                f64::INFINITY
            } else {
                1.0 // no deviation from threshold
            }
        } else {
            gains / losses
        }
    };

    Some(OmegaThresholdResult {
        omega_neg1: compute_omega(thresholds[0]),
        omega_0: compute_omega(thresholds[1]),
        omega_half: compute_omega(thresholds[2]),
        omega_1: compute_omega(thresholds[3]),
    })
}

// ─── 4. Gain-to-Pain Ratio ───────────────────────────────────────────────

pub fn gain_to_pain_ratio(candles: &[Candle]) -> Option<GainToPainResult> {
    let rets = compute_returns(candles);
    if rets.is_empty() {
        return None;
    }

    let sum_returns: f64 = rets.iter().sum();
    let sum_abs_negative: f64 = rets.iter().filter(|&&r| r < 0.0).map(|r| r.abs()).sum();

    if sum_abs_negative == 0.0 {
        // All returns are non-negative — effectively infinite GPR
        return Some(GainToPainResult {
            gpr: if sum_returns > 0.0 {
                f64::INFINITY
            } else {
                0.0
            },
        });
    }

    Some(GainToPainResult {
        gpr: sum_returns / sum_abs_negative,
    })
}

// ─── 5. Tail Ratio ───────────────────────────────────────────────────────

pub fn tail_ratio(candles: &[Candle]) -> Option<TailRatioResult> {
    let mut rets = compute_returns(candles);
    if rets.len() < 10 {
        return None;
    }

    rets.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let p95 = percentile(&rets, 0.95);
    let p5 = percentile(&rets, 0.05);

    let abs_p5 = p5.abs();
    if abs_p5 == 0.0 {
        return Some(TailRatioResult {
            tail_ratio: if p95 > 0.0 { f64::INFINITY } else { 0.0 },
        });
    }

    Some(TailRatioResult {
        tail_ratio: p95 / abs_p5,
    })
}

// ─── 6. Profit Factor ────────────────────────────────────────────────────

pub fn profit_factor(candles: &[Candle]) -> Option<ProfitFactorResult> {
    let rets = compute_returns(candles);
    if rets.is_empty() {
        return None;
    }

    let sum_positive: f64 = rets.iter().filter(|&&r| r > 0.0).sum();
    let sum_negative: f64 = rets.iter().filter(|&&r| r < 0.0).sum::<f64>().abs();

    if sum_negative == 0.0 {
        return Some(ProfitFactorResult {
            profit_factor: if sum_positive > 0.0 {
                f64::INFINITY
            } else {
                0.0
            },
        });
    }

    Some(ProfitFactorResult {
        profit_factor: sum_positive / sum_negative,
    })
}

// ─── 7. Calmar Ratio ─────────────────────────────────────────────────────

pub fn calmar_ratio(candles: &[Candle]) -> Option<CalmarRatioResult> {
    let rets = compute_returns(candles);
    if rets.len() < 2 {
        return None;
    }

    let mr = mean(&rets);
    let annualized_return = mr * 252.0;

    let prices = closes(candles);
    let max_dd = max_drawdown_from_prices(&prices);
    if max_dd == 0.0 {
        return Some(CalmarRatioResult {
            calmar_ratio: if annualized_return > 0.0 {
                f64::INFINITY
            } else {
                0.0
            },
        });
    }

    Some(CalmarRatioResult {
        calmar_ratio: annualized_return / max_dd,
    })
}

// ─── 8. Sterling Ratio ───────────────────────────────────────────────────

pub fn sterling_ratio(candles: &[Candle]) -> Option<SterlingRatioResult> {
    let rets = compute_returns(candles);
    if rets.len() < 2 {
        return None;
    }

    let mr = mean(&rets);
    let annualized_return = mr * 252.0;

    let prices = closes(candles);
    let drawdowns = all_drawdown_periods(&prices);
    if drawdowns.is_empty() {
        return Some(SterlingRatioResult {
            sterling_ratio: if annualized_return > 0.0 {
                f64::INFINITY
            } else {
                0.0
            },
        });
    }

    let avg_dd = mean(&drawdowns);
    let denominator = avg_dd + 0.10;
    if denominator == 0.0 {
        return Some(SterlingRatioResult {
            sterling_ratio: if annualized_return > 0.0 {
                f64::INFINITY
            } else {
                0.0
            },
        });
    }

    Some(SterlingRatioResult {
        sterling_ratio: annualized_return / denominator,
    })
}

// ─── Tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn make_candles(prices: &[f32]) -> Vec<Candle> {
        prices
            .iter()
            .enumerate()
            .map(|(i, &p)| Candle {
                timestamp: i as u64 * 60,
                open: p - 0.5,
                high: p + 1.0,
                low: p - 1.0,
                close: p,
            })
            .collect()
    }

    #[test]
    fn test_mae() {
        let candles = make_candles(&[
            100.0, 102.0, 98.0, 95.0, 97.0, 101.0, 103.0, 99.0, 96.0, 94.0,
        ]);
        let r = maximum_adverse_excursion(&candles).unwrap();
        // Entry at first close=100, lowest low = 94-1=93 => MAE=7 => 7%
        assert!(r.mae_pct > 0.0, "MAE% should be positive, got {}", r.mae_pct);
        assert!(
            r.mae_pct < 100.0,
            "MAE% should be < 100, got {}",
            r.mae_pct
        );
        assert!(
            (r.mae_pct - 7.0).abs() < 0.5,
            "expected ~7%, got {}",
            r.mae_pct
        );
        assert!(
            r.worst_case_direction == "adverse_long"
                || r.worst_case_direction == "favorable_long",
            "direction should be valid, got {}",
            r.worst_case_direction
        );
    }

    #[test]
    fn test_mfe() {
        let candles = make_candles(&[
            100.0, 102.0, 98.0, 95.0, 97.0, 101.0, 103.0, 99.0, 96.0, 94.0,
        ]);
        let r = maximum_favorable_excursion(&candles).unwrap();
        assert!(r.mfe_pct > 0.0, "MFE% should be positive, got {}", r.mfe_pct);
        // Highest high = 103+1=104, entry=100 => MFE=4 => 4%
        assert!(
            (r.mfe_pct - 4.0).abs() < 0.5,
            "expected ~4%, got {}",
            r.mfe_pct
        );
        // Exit at 94, entry 100, actual profit = -6, MFE=4 => efficiency = -1.5
        assert!(
            r.efficiency_ratio < 0.0,
            "efficiency should be negative (lost money), got {}",
            r.efficiency_ratio
        );
    }

    #[test]
    fn test_omega_thresholds() {
        let candles = make_candles(&[
            100.0, 101.0, 99.0, 102.0, 98.0, 103.0, 97.0, 104.0, 96.0, 105.0,
        ]);
        let r = omega_ratio_thresholds(&candles).unwrap();
        assert!(
            r.omega_0 > 0.0,
            "omega at 0 should be > 0, got {}",
            r.omega_0
        );
        assert!(
            r.omega_neg1 >= r.omega_0 * 0.5,
            "omega at -1% should be >= omega at 0%"
        );
    }

    #[test]
    fn test_gain_to_pain() {
        let candles = make_candles(&[
            100.0, 101.0, 99.0, 102.0, 98.0, 103.0, 97.0, 104.0, 96.0, 105.0,
        ]);
        let r = gain_to_pain_ratio(&candles).unwrap();
        assert!(
            r.gpr > 0.0,
            "GPR should be positive with upward drift, got {}",
            r.gpr
        );
    }

    #[test]
    fn test_tail_ratio() {
        let candles = make_candles(&[
            100.0, 101.0, 99.0, 102.0, 98.0, 103.0, 97.0, 104.0, 96.0, 105.0, 94.0, 106.0,
        ]);
        let r = tail_ratio(&candles).unwrap();
        assert!(
            r.tail_ratio.is_finite(),
            "tail ratio should be finite, got {}",
            r.tail_ratio
        );
    }

    #[test]
    fn test_profit_factor_uptrend() {
        // Strong uptrend: all returns positive => profit_factor = inf
        let candles = make_candles(&[
            100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0, 109.0,
        ]);
        let r = profit_factor(&candles).unwrap();
        assert!(
            r.profit_factor.is_infinite(),
            "pure uptrend PF should be infinite, got {}",
            r.profit_factor
        );
    }

    #[test]
    fn test_profit_factor_mixed() {
        let candles = make_candles(&[
            100.0, 102.0, 99.0, 103.0, 98.0, 104.0, 97.0, 105.0, 96.0, 106.0,
        ]);
        let r = profit_factor(&candles).unwrap();
        assert!(
            r.profit_factor > 0.0,
            "mixed PF should be > 0, got {}",
            r.profit_factor
        );
    }

    #[test]
    fn test_calmar_ratio() {
        let candles = make_candles(&[
            100.0, 101.0, 99.0, 102.0, 98.0, 103.0, 97.0, 104.0, 96.0, 105.0,
        ]);
        let r = calmar_ratio(&candles).unwrap();
        assert!(
            r.calmar_ratio.is_finite(),
            "calmar should be finite, got {}",
            r.calmar_ratio
        );
    }

    #[test]
    fn test_sterling_ratio() {
        let candles = make_candles(&[
            100.0, 101.0, 99.0, 102.0, 98.0, 103.0, 97.0, 104.0, 96.0, 105.0,
        ]);
        let r = sterling_ratio(&candles).unwrap();
        assert!(
            r.sterling_ratio.is_finite(),
            "sterling should be finite, got {}",
            r.sterling_ratio
        );
    }

    #[test]
    fn test_empty_input() {
        let empty: Vec<Candle> = vec![];
        assert!(maximum_adverse_excursion(&empty).is_none());
        assert!(maximum_favorable_excursion(&empty).is_none());
        assert!(omega_ratio_thresholds(&empty).is_none());
        assert!(gain_to_pain_ratio(&empty).is_none());
        assert!(tail_ratio(&empty).is_none());
        assert!(profit_factor(&empty).is_none());
        assert!(calmar_ratio(&empty).is_none());
        assert!(sterling_ratio(&empty).is_none());
    }

    #[test]
    fn test_two_candles() {
        // Minimum viable input
        let candles = make_candles(&[100.0, 105.0]);
        assert!(maximum_adverse_excursion(&candles).is_some());
        assert!(maximum_favorable_excursion(&candles).is_some());
        assert!(omega_ratio_thresholds(&candles).is_some());
        assert!(gain_to_pain_ratio(&candles).is_some());
        // tail_ratio needs >= 10 returns
        assert!(tail_ratio(&candles).is_none());
        assert!(profit_factor(&candles).is_some());
        // calmar/sterling need >= 2 returns (>= 3 candles), 2 candles = 1 return
        assert!(calmar_ratio(&candles).is_none());
        assert!(sterling_ratio(&candles).is_none());
    }

    #[test]
    fn test_serialization() {
        let candles = make_candles(&[
            100.0, 101.0, 99.0, 102.0, 98.0, 103.0, 97.0, 104.0, 96.0, 105.0, 94.0, 106.0,
        ]);

        let mae = maximum_adverse_excursion(&candles).unwrap();
        let json = serde_json::to_string(&mae).unwrap();
        assert!(json.contains("mae_pct"));

        let mfe = maximum_favorable_excursion(&candles).unwrap();
        let json = serde_json::to_string(&mfe).unwrap();
        assert!(json.contains("efficiency_ratio"));

        let omega = omega_ratio_thresholds(&candles).unwrap();
        let json = serde_json::to_string(&omega).unwrap();
        assert!(json.contains("omega_neg1"));

        let gpr = gain_to_pain_ratio(&candles).unwrap();
        let json = serde_json::to_string(&gpr).unwrap();
        assert!(json.contains("gpr"));

        let tail = tail_ratio(&candles).unwrap();
        let json = serde_json::to_string(&tail).unwrap();
        assert!(json.contains("tail_ratio"));

        let pf = profit_factor(&candles).unwrap();
        let json = serde_json::to_string(&pf).unwrap();
        assert!(json.contains("profit_factor"));

        let cal = calmar_ratio(&candles).unwrap();
        let json = serde_json::to_string(&cal).unwrap();
        assert!(json.contains("calmar_ratio"));

        let ster = sterling_ratio(&candles).unwrap();
        let json = serde_json::to_string(&ster).unwrap();
        assert!(json.contains("sterling_ratio"));
    }
}
