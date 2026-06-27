use crate::math::helpers::*;
use crate::math::structs::*;
use serde::Serialize;

/// Result of a single-scale DTW comparison.
#[derive(Clone, Default, Serialize)]
pub struct DtwResult {
    /// Normalized DTW distance between reference and current windows.
    pub distance: f64,
    /// Pearson correlation between the two normalized series.
    pub correlation: f64,
    /// True when distance < 0.15 AND correlation > 0.7.
    pub similar_pattern_found: bool,
    /// "bullish", "bearish", or "neutral".
    pub signal: String,
    /// Candle index where the reference window starts.
    pub match_start_idx: usize,
}

/// Result of multi-scale DTW analysis.
#[derive(Clone, Default, Serialize)]
pub struct MultiScaleDtwResult {
    pub short_distance: f64,
    pub short_correlation: f64,
    pub short_signal: String,
    pub medium_distance: f64,
    pub medium_correlation: f64,
    pub medium_signal: String,
    pub long_distance: f64,
    pub long_correlation: f64,
    pub long_signal: String,
    pub overall_signal: String,
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Min-max normalize a slice to [0, 1]. Returns `None` when all values are
/// equal (range is zero).
fn normalize(series: &[f64]) -> Option<Vec<f64>> {
    if series.is_empty() {
        return None;
    }
    let lo = lowest(series);
    let hi = highest(series);
    let range = hi - lo;
    if range == 0.0 {
        // All values identical → every normalized value is 0.5.
        return Some(vec![0.5; series.len()]);
    }
    Some(series.iter().map(|v| (v - lo) / range).collect())
}

/// Pearson correlation coefficient between two equal-length slices.
fn pearson(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len();
    if n < 2 || n != y.len() {
        return 0.0;
    }
    let mx = mean(x);
    let my = mean(y);
    let (mut num, mut dx2, mut dy2) = (0.0_f64, 0.0_f64, 0.0_f64);
    for i in 0..n {
        let dx = x[i] - mx;
        let dy = y[i] - my;
        num += dx * dy;
        dx2 += dx * dx;
        dy2 += dy * dy;
    }
    let denom = (dx2 * dy2).sqrt();
    if denom == 0.0 {
        0.0
    } else {
        num / denom
    }
}

/// Core DTW: returns the *normalized* distance √(dtw[n][m] / (n + m)).
fn dtw_distance(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len();
    let m = y.len();
    if n == 0 || m == 0 {
        return f64::MAX;
    }

    // Use two rows to keep memory O(m).
    let mut prev = vec![f64::MAX; m + 1];
    let mut curr = vec![f64::MAX; m + 1];
    prev[0] = 0.0;

    for i in 1..=n {
        curr[0] = f64::MAX;
        for j in 1..=m {
            let cost = (x[i - 1] - y[j - 1]).powi(2);
            curr[j] = cost + prev[j].min(curr[j - 1]).min(prev[j - 1]);
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    (prev[m] / (n + m) as f64).sqrt()
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Single-scale DTW on the last 100 candles (50 reference + 50 current).
pub fn compute_dtw(candles: &[Candle]) -> Option<DtwResult> {
    const WINDOW: usize = 50;
    const MIN_CANDLES: usize = WINDOW * 2;

    if candles.len() < MIN_CANDLES {
        return None;
    }

    let all_closes = closes(candles);
    let ref_slice = &all_closes[candles.len() - MIN_CANDLES..candles.len() - WINDOW];
    let cur_slice = &all_closes[candles.len() - WINDOW..];

    let ref_norm = normalize(ref_slice)?;
    let cur_norm = normalize(cur_slice)?;

    let distance = dtw_distance(&ref_norm, &cur_norm);
    let correlation = pearson(&ref_norm, &cur_norm);

    let similar_pattern_found = distance < 0.15 && correlation > 0.7;

    // Determine signal: look at what happened right after the reference window.
    // If the price after the reference window went up → bullish, else bearish.
    let signal = if similar_pattern_found {
        // Compare last close of reference window to first close of current window
        // to infer the historical direction that followed the reference pattern.
        let ref_last = ref_slice.last()?;
        let cur_first = cur_slice.first()?;
        if cur_first > ref_last {
            "bullish".to_string()
        } else if cur_first < ref_last {
            "bearish".to_string()
        } else {
            "neutral".to_string()
        }
    } else {
        "neutral".to_string()
    };

    let match_start_idx = candles.len() - MIN_CANDLES;

    Some(DtwResult {
        distance,
        correlation,
        similar_pattern_found,
        signal,
        match_start_idx,
    })
}

/// Multi-scale DTW: runs the algorithm at window sizes 20, 50, 100.
pub fn compute_multi_scale_dtw(candles: &[Candle]) -> Option<MultiScaleDtwResult> {
    fn run_scale(candles: &[Candle], window: usize) -> Option<DtwResult> {
        let min_candles = window * 2;
        if candles.len() < min_candles {
            return None;
        }

        let all_closes = closes(candles);
        let ref_slice = &all_closes[candles.len() - min_candles..candles.len() - window];
        let cur_slice = &all_closes[candles.len() - window..];

        let ref_norm = normalize(ref_slice)?;
        let cur_norm = normalize(cur_slice)?;

        let distance = dtw_distance(&ref_norm, &cur_norm);
        let correlation = pearson(&ref_norm, &cur_norm);

        let similar_pattern_found = distance < 0.15 && correlation > 0.7;

        let signal = if similar_pattern_found {
            let ref_last = ref_slice.last()?;
            let cur_first = cur_slice.first()?;
            if cur_first > ref_last {
                "bullish".to_string()
            } else if cur_first < ref_last {
                "bearish".to_string()
            } else {
                "neutral".to_string()
            }
        } else {
            "neutral".to_string()
        };

        Some(DtwResult {
            distance,
            correlation,
            similar_pattern_found,
            signal,
            match_start_idx: candles.len() - min_candles,
        })
    }

    let short = run_scale(candles, 20);
    let medium = run_scale(candles, 50);
    let long = run_scale(candles, 100);

    // We need at least the short-scale result.
    let short = short?;

    let medium_signal = medium
        .as_ref()
        .map_or("neutral".to_string(), |r| r.signal.clone());
    let long_signal = long
        .as_ref()
        .map_or("neutral".to_string(), |r| r.signal.clone());

    // Aggregate signals: count bullish/bearish votes from all available scales.
    let mut bullish = 0_i32;
    let mut bearish = 0_i32;

    for sig in [&short.signal, &medium_signal, &long_signal] {
        match sig.as_str() {
            "bullish" => bullish += 1,
            "bearish" => bearish += 1,
            _ => {}
        }
    }

    let overall_signal = if bullish > bearish {
        "bullish".to_string()
    } else if bearish > bullish {
        "bearish".to_string()
    } else {
        "neutral".to_string()
    };

    Some(MultiScaleDtwResult {
        short_distance: short.distance,
        short_correlation: short.correlation,
        short_signal: short.signal,
        medium_distance: medium.as_ref().map_or(0.0, |r| r.distance),
        medium_correlation: medium.as_ref().map_or(0.0, |r| r.correlation),
        medium_signal,
        long_distance: long.as_ref().map_or(0.0, |r| r.distance),
        long_correlation: long.as_ref().map_or(0.0, |r| r.correlation),
        long_signal,
        overall_signal,
    })
}
