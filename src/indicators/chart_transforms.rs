use serde::Serialize;
use crate::math::helpers::*;
use crate::math::structs::*;

// ─── Internal ATR helper (ATR-14) ──────────────────────────────────────────

fn atr_14(candles: &[Candle]) -> Option<f64> {
    let period = 14usize;
    if candles.len() < period + 1 {
        return None;
    }
    let mut trs = Vec::with_capacity(candles.len() - 1);
    for i in 1..candles.len() {
        let h = candles[i].high as f64;
        let l = candles[i].low as f64;
        let pc = candles[i - 1].close as f64;
        trs.push((h - l).max((h - pc).abs()).max((l - pc).abs()));
    }
    if trs.len() < period {
        return None;
    }
    let mut atr = trs[..period].iter().sum::<f64>() / period as f64;
    for i in period..trs.len() {
        atr = (atr * (period as f64 - 1.0) + trs[i]) / period as f64;
    }
    Some(atr)
}

// ─── Full RSI series helper ────────────────────────────────────────────────

fn rsi_series(candles: &[Candle]) -> Vec<f64> {
    let period = 14usize;
    let prices = closes(candles);
    if prices.len() < period + 1 {
        return vec![];
    }
    let mut gains = Vec::with_capacity(prices.len() - 1);
    let mut losses = Vec::with_capacity(prices.len() - 1);
    for i in 1..prices.len() {
        let d = prices[i] - prices[i - 1];
        gains.push(if d > 0.0 { d } else { 0.0 });
        losses.push(if d < 0.0 { -d } else { 0.0 });
    }
    let mut ag = gains[..period].iter().sum::<f64>() / period as f64;
    let mut al = losses[..period].iter().sum::<f64>() / period as f64;
    let mut rsi_vals = Vec::with_capacity(gains.len() - period + 1);
    // first RSI value
    if al == 0.0 {
        rsi_vals.push(100.0);
    } else {
        let rs = ag / al;
        rsi_vals.push(100.0 - 100.0 / (1.0 + rs));
    }
    for i in period..gains.len() {
        ag = (ag * (period as f64 - 1.0) + gains[i]) / period as f64;
        al = (al * (period as f64 - 1.0) + losses[i]) / period as f64;
        if al == 0.0 {
            rsi_vals.push(100.0);
        } else {
            let rs = ag / al;
            rsi_vals.push(100.0 - 100.0 / (1.0 + rs));
        }
    }
    rsi_vals
}

// ═══════════════════════════════════════════════════════════════════════════
//  1. Heikin-Ashi Candles
// ═══════════════════════════════════════════════════════════════════════════

#[derive(Clone, Default, Serialize)]
pub struct HeikinAshiCandle {
    pub timestamp: u64,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct HeikinAshiResult {
    pub candles: Vec<HeikinAshiCandle>,
    pub trend: String,
    pub consecutive_count: usize,
    pub strong_trend: bool,
}

pub fn compute_heikin_ashi(candles: &[Candle]) -> Option<HeikinAshiResult> {
    if candles.is_empty() {
        return None;
    }

    let mut ha_candles: Vec<HeikinAshiCandle> = Vec::with_capacity(candles.len());

    for (i, c) in candles.iter().enumerate() {
        let o = c.open as f64;
        let h = c.high as f64;
        let l = c.low as f64;
        let cl = c.close as f64;

        let ha_close = (o + h + l + cl) / 4.0;

        let ha_open = if i == 0 {
            (o + cl) / 2.0
        } else {
            let prev = &ha_candles[i - 1];
            (prev.open + prev.close) / 2.0
        };

        let ha_high = h.max(ha_open).max(ha_close);
        let ha_low = l.min(ha_open).min(ha_close);

        ha_candles.push(HeikinAshiCandle {
            timestamp: c.timestamp,
            open: ha_open,
            high: ha_high,
            low: ha_low,
            close: ha_close,
        });
    }

    // Trend detection: count consecutive same-color candles from the end
    let n = ha_candles.len();
    if n < 2 {
        return Some(HeikinAshiResult {
            candles: ha_candles,
            trend: "neutral".into(),
            consecutive_count: 0,
            strong_trend: false,
        });
    }

    // Determine direction of last candle
    let last_bullish = ha_candles[n - 1].close >= ha_candles[n - 1].open;
    let mut consecutive = 1usize;
    for i in (0..n - 1).rev() {
        let bullish = ha_candles[i].close >= ha_candles[i].open;
        if bullish == last_bullish {
            consecutive += 1;
        } else {
            break;
        }
    }

    let trend = if last_bullish { "bullish" } else { "bearish" }.into();

    Some(HeikinAshiResult {
        candles: ha_candles,
        trend,
        consecutive_count: consecutive,
        strong_trend: consecutive >= 5,
    })
}

// ═══════════════════════════════════════════════════════════════════════════
//  2. Renko Chart
// ═══════════════════════════════════════════════════════════════════════════

#[derive(Clone, Default, Serialize)]
pub struct RenkoBrick {
    pub direction: String,
    pub price: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct RenkoResult {
    pub bricks: Vec<RenkoBrick>,
    pub brick_size: f64,
    pub last_direction: String,
    pub num_bricks: usize,
    pub trend: String,
}

pub fn compute_renko(candles: &[Candle]) -> Option<RenkoResult> {
    if candles.len() < 15 {
        return None;
    }

    let atr = atr_14(candles)?;
    let brick_size = atr * 0.5;
    if brick_size <= 0.0 {
        return None;
    }

    let prices = closes(candles);
    let mut bricks: Vec<RenkoBrick> = Vec::new();

    // Initialize with first price rounded to brick_size
    let mut last_brick = (prices[0] / brick_size).floor() * brick_size;

    for &price in &prices[1..] {
        while price >= last_brick + brick_size {
            last_brick += brick_size;
            bricks.push(RenkoBrick {
                direction: "up".into(),
                price: last_brick,
            });
        }
        while price <= last_brick - brick_size {
            last_brick -= brick_size;
            bricks.push(RenkoBrick {
                direction: "down".into(),
                price: last_brick,
            });
        }
    }

    let last_direction = bricks
        .last()
        .map(|b| b.direction.clone())
        .unwrap_or_else(|| "neutral".into());

    // Trend based on recent bricks
    let recent = 5.min(bricks.len());
    if recent == 0 {
        return Some(RenkoResult {
            bricks,
            brick_size,
            last_direction: "neutral".into(),
            num_bricks: 0,
            trend: "neutral".into(),
        });
    }
    let up_count = bricks[bricks.len() - recent..]
        .iter()
        .filter(|b| b.direction == "up")
        .count();
    let down_count = recent - up_count;

    let trend = if up_count > down_count + 1 {
        "strong_bullish"
    } else if up_count > down_count {
        "bullish"
    } else if down_count > up_count + 1 {
        "strong_bearish"
    } else if down_count > up_count {
        "bearish"
    } else {
        "neutral"
    }
    .into();

    let num_bricks = bricks.len();

    Some(RenkoResult {
        bricks,
        brick_size,
        last_direction,
        num_bricks,
        trend,
    })
}

// ═══════════════════════════════════════════════════════════════════════════
//  3. Point & Figure Chart
// ═══════════════════════════════════════════════════════════════════════════

#[derive(Clone, Default, Serialize)]
pub struct PnfColumn {
    pub column_type: String,
    pub boxes: Vec<f64>,
}

#[derive(Clone, Default, Serialize)]
pub struct PointFigureResult {
    pub columns: Vec<PnfColumn>,
    pub current_column_type: String,
    pub boxes_in_current: usize,
    pub box_size: f64,
    pub reversal_boxes: usize,
    pub trend: String,
}

pub fn compute_point_figure(candles: &[Candle]) -> Option<PointFigureResult> {
    if candles.len() < 15 {
        return None;
    }

    let atr = atr_14(candles)?;
    let box_size = atr * 0.3;
    if box_size <= 0.0 {
        return None;
    }
    let reversal = 3usize; // 3 boxes to reverse

    let prices = closes(candles);

    // Initialize: first price determines initial column
    let mut columns: Vec<PnfColumn> = Vec::new();
    let mut current_type: String = "X".into(); // start as rising
    let mut current_boxes: Vec<f64> = Vec::new();
    let mut last_top = (prices[0] / box_size).floor() * box_size;
    let mut last_bottom = last_top;

    current_boxes.push(last_top);

    for &price in &prices[1..] {
        let rounded = (price / box_size).floor() * box_size;

        if current_type == "X" {
            // Rising column
            if rounded >= last_top + box_size {
                // Add boxes upward
                let mut level = last_top + box_size;
                while level <= rounded {
                    current_boxes.push(level);
                    level += box_size;
                }
                last_top = *current_boxes.last().unwrap();
            } else if rounded <= last_top - box_size * reversal as f64 {
                // Reversal to O column
                columns.push(PnfColumn {
                    column_type: "X".into(),
                    boxes: current_boxes.clone(),
                });
                current_type = "O".into();
                current_boxes.clear();
                // Fill O boxes from last_top down to current price
                let mut level = last_top - box_size;
                last_bottom = rounded;
                while level >= last_bottom {
                    current_boxes.push(level);
                    level -= box_size;
                }
            }
        } else {
            // Falling column
            if rounded <= last_bottom - box_size {
                let mut level = last_bottom - box_size;
                while level >= rounded {
                    current_boxes.push(level);
                    level -= box_size;
                }
                last_bottom = *current_boxes.last().unwrap();
            } else if rounded >= last_bottom + box_size * reversal as f64 {
                // Reversal to X column
                columns.push(PnfColumn {
                    column_type: "O".into(),
                    boxes: current_boxes.clone(),
                });
                current_type = "X".into();
                current_boxes.clear();
                let mut level = last_bottom + box_size;
                last_top = rounded;
                while level <= last_top {
                    current_boxes.push(level);
                    level += box_size;
                }
            }
        }
    }

    // Push the current column
    columns.push(PnfColumn {
        column_type: current_type.clone(),
        boxes: current_boxes.clone(),
    });

    let boxes_in_current = current_boxes.len();

    // Trend: based on last few columns
    let trend = if current_type == "X" && boxes_in_current >= 3 {
        "bullish"
    } else if current_type == "O" && boxes_in_current >= 3 {
        "bearish"
    } else {
        "neutral"
    }
    .into();

    Some(PointFigureResult {
        columns,
        current_column_type: current_type,
        boxes_in_current,
        box_size,
        reversal_boxes: reversal,
        trend,
    })
}

// ═══════════════════════════════════════════════════════════════════════════
//  4. Support/Resistance Detection
// ═══════════════════════════════════════════════════════════════════════════

#[derive(Clone, Default, Serialize)]
pub struct SRLevel {
    pub price: f64,
    pub touches: usize,
    pub level_type: String,
    pub strength: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct SupportResistanceResult {
    pub support_levels: Vec<SRLevel>,
    pub resistance_levels: Vec<SRLevel>,
}

fn find_local_extrema(prices: &[f64], window: usize) -> Vec<(f64, bool)> {
    // Returns (price, is_high)
    let mut extrema = Vec::new();
    let n = prices.len();
    if n < 2 * window + 1 {
        return extrema;
    }
    for i in window..n - window {
        let slice = &prices[i - window..=i + window];
        let local_high = *slice.iter().max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)).unwrap();
        let local_low = *slice.iter().min_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)).unwrap();

        if prices[i] == local_high {
            extrema.push((prices[i], true));
        } else if prices[i] == local_low {
            extrema.push((prices[i], false));
        }
    }
    extrema
}

fn cluster_levels(levels: &[(f64, bool)], tolerance_pct: f64) -> Vec<(f64, usize, bool)> {
    // Cluster nearby levels and count touches; returns (avg_price, touches, is_resistance)
    let mut clusters: Vec<(Vec<f64>, bool)> = Vec::new();
    let mut sorted: Vec<(f64, bool)> = levels.to_vec();
    sorted.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    for &(price, is_high) in &sorted {
        let tol = price * tolerance_pct / 100.0;
        let mut merged = false;
        for cluster in &mut clusters {
            let avg: f64 = cluster.0.iter().sum::<f64>() / cluster.0.len() as f64;
            if (price - avg).abs() <= tol {
                cluster.0.push(price);
                merged = true;
                break;
            }
        }
        if !merged {
            clusters.push((vec![price], is_high));
        }
    }

    clusters
        .into_iter()
        .map(|(prices, is_high)| {
            let avg = prices.iter().sum::<f64>() / prices.len() as f64;
            (avg, prices.len(), is_high)
        })
        .collect()
}

pub fn compute_support_resistance(candles: &[Candle]) -> Option<SupportResistanceResult> {
    if candles.len() < 11 {
        return None;
    }

    let prices = closes(candles);
    let window = 5usize;
    let extrema = find_local_extrema(&prices, window);
    if extrema.is_empty() {
        return None;
    }

    let clustered = cluster_levels(&extrema, 0.5);

    // Cluster and weight levels
    let last_price = *prices.last().unwrap();

    let mut supports: Vec<SRLevel> = Vec::new();
    let mut resistances: Vec<SRLevel> = Vec::new();

    for (price, touches, is_high) in &clustered {
        // Strength: touches weighted by recency proximity
        let recency_factor = 1.0; // all extrema already from recent data window
        let strength = *touches as f64 * recency_factor;

        let level = SRLevel {
            price: *price,
            touches: *touches,
            level_type: if *is_high {
                "resistance".into()
            } else {
                "support".into()
            },
            strength,
        };

        if *price < last_price {
            supports.push(level);
        } else {
            resistances.push(level);
        }
    }

    // Sort supports descending (closest below), resistances ascending (closest above)
    supports.sort_by(|a, b| b.price.partial_cmp(&a.price).unwrap_or(std::cmp::Ordering::Equal));
    resistances.sort_by(|a, b| a.price.partial_cmp(&b.price).unwrap_or(std::cmp::Ordering::Equal));

    // Top 3 each
    supports.truncate(3);
    resistances.truncate(3);

    Some(SupportResistanceResult {
        support_levels: supports,
        resistance_levels: resistances,
    })
}

// ═══════════════════════════════════════════════════════════════════════════
//  5. Linear Regression Channel
// ═══════════════════════════════════════════════════════════════════════════

#[derive(Clone, Default, Serialize)]
pub struct LinearRegressionChannelResult {
    pub regression_line_current: f64,
    pub upper_band: f64,
    pub lower_band: f64,
    pub r_squared: f64,
    pub channel_position: f64,
    pub channel_width_pct: f64,
    pub slope: f64,
    pub direction: String,
}

pub fn compute_linear_regression_channel(
    candles: &[Candle],
) -> Option<LinearRegressionChannelResult> {
    let n = candles.len();
    if n < 5 {
        return None;
    }

    let prices = closes(candles);
    let nf = n as f64;

    // Compute linear regression: y = a + b*x
    let x_mean = (nf - 1.0) / 2.0;
    let y_mean = mean(&prices);

    let mut ss_xy = 0.0f64;
    let mut ss_xx = 0.0f64;
    for (i, &y) in prices.iter().enumerate() {
        let xi = i as f64;
        ss_xy += (xi - x_mean) * (y - y_mean);
        ss_xx += (xi - x_mean).powi(2);
    }

    let slope = if ss_xx == 0.0 { 0.0 } else { ss_xy / ss_xx };
    let intercept = y_mean - slope * x_mean;

    // Regression values at each point
    let mut reg_values: Vec<f64> = Vec::with_capacity(n);
    for i in 0..n {
        reg_values.push(intercept + slope * i as f64);
    }

    // Residuals and R-squared
    let mut ss_res = 0.0f64;
    let mut ss_tot = 0.0f64;
    for (i, &y) in prices.iter().enumerate() {
        ss_res += (y - reg_values[i]).powi(2);
        ss_tot += (y - y_mean).powi(2);
    }

    let r_squared = if ss_tot == 0.0 {
        1.0
    } else {
        1.0 - ss_res / ss_tot
    };

    let residual_std = (ss_res / nf).sqrt();
    let upper = reg_values.last().unwrap() + 2.0 * residual_std;
    let lower = reg_values.last().unwrap() - 2.0 * residual_std;
    let current_reg = *reg_values.last().unwrap();
    let last_price = *prices.last().unwrap();

    let channel_width = upper - lower;
    let channel_position = if channel_width == 0.0 {
        0.5
    } else {
        (last_price - lower) / channel_width
    };
    let channel_width_pct = if current_reg == 0.0 {
        0.0
    } else {
        channel_width / current_reg * 100.0
    };

    let direction = if slope > 0.0 {
        "bullish"
    } else if slope < 0.0 {
        "bearish"
    } else {
        "flat"
    }
    .into();

    Some(LinearRegressionChannelResult {
        regression_line_current: current_reg,
        upper_band: upper,
        lower_band: lower,
        r_squared,
        channel_position,
        channel_width_pct,
        slope,
        direction,
    })
}

// ═══════════════════════════════════════════════════════════════════════════
//  6. Ehlers Stochastic RSI
// ═══════════════════════════════════════════════════════════════════════════

#[derive(Clone, Default, Serialize)]
pub struct EhlersStochasticRsiResult {
    pub smoothed_value: f64,
    pub raw_rsi: f64,
    pub cycle_period: f64,
    pub signal: String,
}

pub fn compute_ehlers_stochastic_rsi(candles: &[Candle]) -> Option<EhlersStochasticRsiResult> {
    let rsi_vals = rsi_series(candles);
    if rsi_vals.len() < 10 {
        return None;
    }

    // 1) Ehlers-smooth the RSI: (rsi[i] + 2*rsi[i-1] + 2*rsi[i-2] + rsi[i-3]) / 6
    let mut smooth_rsi: Vec<f64> = Vec::with_capacity(rsi_vals.len());
    for i in 0..rsi_vals.len() {
        if i < 3 {
            smooth_rsi.push(rsi_vals[i]);
        } else {
            let s = rsi_vals[i]
                + 2.0 * rsi_vals[i - 1]
                + 2.0 * rsi_vals[i - 2]
                + rsi_vals[i - 3];
            smooth_rsi.push(s / 6.0);
        }
    }

    // 2) Ehlers cycle measurement using homodyne discriminator
    // Compute dominant cycle period from smoothed RSI using autocorrelation approach
    let n = smooth_rsi.len();
    let min_period = 6usize;
    let max_period = 50usize.min(n / 2);

    let mut best_period = 10.0f64;
    let mut best_corr = -1.0f64;

    for period in min_period..=max_period {
        // Compute autocorrelation at this lag
        let mut sum_prod = 0.0f64;
        let mut sum_sq1 = 0.0f64;
        let mut sum_sq2 = 0.0f64;
        let mut count = 0usize;
        let p = n - period;
        if p < 2 {
            continue;
        }
        for i in 0..p {
            let v1 = smooth_rsi[i];
            let v2 = smooth_rsi[i + period];
            sum_prod += v1 * v2;
            sum_sq1 += v1 * v1;
            sum_sq2 += v2 * v2;
            count += 1;
        }
        if count == 0 {
            continue;
        }
        let denom = (sum_sq1 * sum_sq2).sqrt();
        let corr = if denom == 0.0 { 0.0 } else { sum_prod / denom };
        if corr > best_corr {
            best_corr = corr;
            best_period = period as f64;
        }
    }

    // 3) Apply Ehlers stochastic-like transformation on smoothed RSI
    // Stochastic of smoothed RSI over the detected cycle period
    let cp = best_period as usize;
    let stochastic_len = cp.min(n);
    let recent = &smooth_rsi[n - stochastic_len..];
    let min_val = recent.iter().cloned().fold(f64::MAX, f64::min);
    let max_val = recent.iter().cloned().fold(f64::MIN, f64::max);
    let last_smooth = *smooth_rsi.last().unwrap();

    let stochastic_value = if max_val == min_val {
        50.0
    } else {
        (last_smooth - min_val) / (max_val - min_val) * 100.0
    };

    let raw_rsi = *rsi_vals.last().unwrap();

    let signal = if stochastic_value > 80.0 {
        "overbought"
    } else if stochastic_value < 20.0 {
        "oversold"
    } else if stochastic_value > 50.0 {
        "bullish"
    } else {
        "bearish"
    }
    .into();

    Some(EhlersStochasticRsiResult {
        smoothed_value: stochastic_value,
        raw_rsi,
        cycle_period: best_period,
        signal,
    })
}
