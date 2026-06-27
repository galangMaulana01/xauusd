use serde::Serialize;

use crate::math::helpers::*;
use crate::math::structs::*;

// ── 1. AR(p) Autoregressive Model ──────────────────────────────────────────

#[derive(Clone, Default, Serialize)]
pub struct ArResult {
    pub coefficients: Vec<f64>,
    pub predicted_value: f64,
    pub residual_variance: f64,
    pub aic: f64,
}

pub fn compute_ar(candles: &[Candle]) -> Option<ArResult> {
    let prices = closes(candles);
    let n = prices.len();
    if n < 12 {
        return None;
    }

    let p = 5.min(n / 10);
    if p == 0 {
        return None;
    }

    let m = mean(&prices);
    let var = variance(&prices);
    if var == 0.0 {
        return None;
    }

    // Compute autocorrelation r[k] for k = 0..=p
    let mut r = vec![0.0f64; p + 1];
    for k in 0..=p {
        let mut sum = 0.0;
        for i in k..n {
            sum += (prices[i] - m) * (prices[i - k] - m);
        }
        r[k] = sum / (n as f64 * var);
    }
    // r[0] should be 1.0
    r[0] = 1.0;

    // Durbin-Levinson recursion
    let mut phi = vec![vec![0.0f64; p + 1]; p + 1];

    phi[1][1] = r[1];
    for k in 2..=p {
        let mut num = r[k];
        let mut den = 1.0;
        for j in 1..k {
            num -= phi[k - 1][j] * r[k - j];
            den -= phi[k - 1][j] * r[j];
        }
        phi[k][k] = if den.abs() < 1e-15 { 0.0 } else { num / den };

        for j in 1..k {
            phi[k][j] = phi[k - 1][j] - phi[k][k] * phi[k - 1][k - j];
        }
    }

    // Extract final coefficients
    let coeffs: Vec<f64> = (1..=p).map(|j| phi[p][j]).collect();

    // Constant term c = mean * (1 - sum of coefficients)
    let coeff_sum: f64 = coeffs.iter().sum();
    let c = m * (1.0 - coeff_sum);

    // Predicted value: c + sum(phi[p,j] * y[n-j])  for j=1..p
    let mut predicted = c;
    for j in 0..p {
        predicted += coeffs[j] * prices[n - 1 - j];
    }

    // Residual variance
    let min_train = p + 1;
    let mut sse = 0.0;
    let mut count = 0usize;
    for t in min_train..n {
        let mut fitted = c;
        for j in 0..p {
            fitted += coeffs[j] * prices[t - 1 - j];
        }
        let resid = prices[t] - fitted;
        sse += resid * resid;
        count += 1;
    }
    let residual_variance = if count > 0 { sse / count as f64 } else { var };

    // AIC = n*ln(sigma^2) + 2*(p+1)
    let aic = if residual_variance > 0.0 {
        (count as f64) * residual_variance.ln() + 2.0 * (p as f64 + 1.0)
    } else {
        f64::NEG_INFINITY
    };

    Some(ArResult {
        coefficients: coeffs,
        predicted_value: predicted,
        residual_variance,
        aic,
    })
}

// ── 2. Holt-Winters Triple Exponential Smoothing (no seasonality) ───────────

#[derive(Clone, Default, Serialize)]
pub struct HoltWintersResult {
    pub level: f64,
    pub trend: f64,
    pub forecast_1: f64,
    pub forecast_5: f64,
    pub forecast_10: f64,
}

pub fn compute_holt_winters(candles: &[Candle]) -> Option<HoltWintersResult> {
    let prices = closes(candles);
    let n = prices.len();
    if n < 3 {
        return None;
    }

    let alpha = 0.3_f64;
    let beta = 0.1_f64;

    // Initialize
    let mut level = prices[0];
    let mut trend = prices[1] - prices[0];

    // Update through all observations
    for t in 1..n {
        let new_level = alpha * prices[t] + (1.0 - alpha) * (level + trend);
        trend = beta * (new_level - level) + (1.0 - beta) * trend;
        level = new_level;
    }

    Some(HoltWintersResult {
        level,
        trend,
        forecast_1: level + 1.0 * trend,
        forecast_5: level + 5.0 * trend,
        forecast_10: level + 10.0 * trend,
    })
}

// ── 3. Theta Model ─────────────────────────────────────────────────────────

#[derive(Clone, Default, Serialize)]
pub struct ThetaResult {
    pub theta_forecast: f64,
    pub theta_component: f64,
    pub ses_component: f64,
}

pub fn compute_theta(candles: &[Candle]) -> Option<ThetaResult> {
    let prices = closes(candles);
    let n = prices.len();
    if n < 5 {
        return None;
    }

    let theta = 0.5_f64;
    let ses_alpha = 0.5_f64;

    // Theta line 1: short-term, y1[t] = y[t] * theta
    let y1: Vec<f64> = prices.iter().map(|&v| v * theta).collect();

    // Theta line 2: long-term via SES, y2[t] = SES(y[t]) * (2 - theta)
    // SES initialization
    let mut ses = prices[0];
    for i in 1..n {
        ses = ses_alpha * prices[i] + (1.0 - ses_alpha) * ses;
    }
    // ses is now the last SES value applied to the full series

    // Forecast for line 1: use last value (SES of y1 with same alpha)
    let mut ses_y1 = y1[0];
    for i in 1..n {
        ses_y1 = ses_alpha * y1[i] + (1.0 - ses_alpha) * ses_y1;
    }

    // Forecast for line 2: SES extrapolation
    // The SES forecast is just the last smoothed value
    let y2_forecast = ses * (2.0 - theta);
    let _y1_forecast = ses_y1; // already theta-scaled

    // Theta forecast = average of both lines' forecasts
    // But we need to undo the theta scaling for line 1
    // Line 1 forecast in original scale = ses_y1 / theta
    // Line 2 forecast in original scale = ses (the SES value itself)
    // Combined = (y1_orig_forecast + y2_orig_forecast) / 2
    // Actually the standard Theta model: forecast = (theta_line1_fc + theta_line2_fc) / 2
    // where theta_line1 is already scaled. Let me follow the spec literally:
    // y1[t] = y[t]*theta → forecast y1 = SES(y*theta)
    // y2[t] = SES(y)*(2-theta) → forecast y2 = SES_last * (2-theta)
    // Combined = (y1_forecast + y2_forecast) / 2

    let theta_forecast = (ses_y1 + y2_forecast) / 2.0;

    Some(ThetaResult {
        theta_forecast,
        theta_component: ses_y1,
        ses_component: y2_forecast,
    })
}

// ── 4. Coppock Curve ───────────────────────────────────────────────────────

#[derive(Clone, Default, Serialize)]
pub struct CoppockResult {
    pub value: f64,
    pub signal: String,
}

pub fn compute_coppock(candles: &[Candle]) -> Option<CoppockResult> {
    let prices = closes(candles);
    let n = prices.len();
    if n < 25 {
        return None;
    }

    let roc_long = 14;
    let roc_short = 11;
    let wma_period = 10;
    let start = roc_long; // first index where both ROCs are valid

    // Compute ROC sum: ROC_14 + ROC_11
    let mut roc_sum = Vec::new();
    for i in start..n {
        let roc14 = if prices[i - roc_long] != 0.0 {
            (prices[i] - prices[i - roc_long]) / prices[i - roc_long] * 100.0
        } else {
            0.0
        };
        let roc11 = if prices[i - roc_short] != 0.0 {
            (prices[i] - prices[i - roc_short]) / prices[i - roc_short] * 100.0
        } else {
            0.0
        };
        roc_sum.push(roc14 + roc11);
    }

    if roc_sum.len() < wma_period {
        return None;
    }

    // WMA with linear weights over the last wma_period values
    // WMA = sum(w[i]*x[i]) / sum(w[i]), w = 1,2,...,period
    let weight_sum: f64 = (1..=wma_period).sum::<usize>() as f64;
    let last_wma_slice = &roc_sum[roc_sum.len() - wma_period..];
    let mut coppock = 0.0;
    for (i, &val) in last_wma_slice.iter().enumerate() {
        coppock += (i as f64 + 1.0) * val;
    }
    coppock /= weight_sum;

    // Signal: buy when Coppock crosses above zero from below
    // Check if previous value was <= 0 and current > 0
    let prev_wma_slice = if roc_sum.len() >= wma_period + 1 {
        &roc_sum[roc_sum.len() - wma_period - 1..roc_sum.len() - 1]
    } else {
        return Some(CoppockResult {
            value: coppock,
            signal: if coppock > 0.0 {
                "bullish".into()
            } else {
                "bearish".into()
            },
        });
    };
    let mut prev_coppock = 0.0;
    for (i, &val) in prev_wma_slice.iter().enumerate() {
        prev_coppock += (i as f64 + 1.0) * val;
    }
    prev_coppock /= weight_sum;

    let signal = if prev_coppock <= 0.0 && coppock > 0.0 {
        "buy_crossover".into()
    } else if coppock > 0.0 {
        "bullish".into()
    } else {
        "bearish".into()
    };

    Some(CoppockResult {
        value: coppock,
        signal,
    })
}

// ── 5. TEMA (Triple EMA) ──────────────────────────────────────────────────

#[derive(Clone, Default, Serialize)]
pub struct TemaResult {
    pub tema: f64,
    pub trend: String,
}

pub fn compute_tema(candles: &[Candle]) -> Option<TemaResult> {
    let prices = closes(candles);
    let period = 20;
    if prices.len() < period * 3 {
        return None;
    }

    let ema1 = compute_ema_values(&prices, period);
    if ema1.len() < period {
        return None;
    }
    let ema2 = compute_ema_values(&ema1, period);
    if ema2.len() < period {
        return None;
    }
    let ema3 = compute_ema_values(&ema2, period);
    if ema3.is_empty() {
        return None;
    }

    // Align indices: ema1 starts at period-1, ema2 at 2*period-2, ema3 at 3*period-3
    // We use the last values of each
    let e1 = *ema1.last().unwrap();
    let e2 = *ema2.last().unwrap();
    let e3 = *ema3.last().unwrap();

    let tema = 3.0 * e1 - 3.0 * e2 + e3;
    let last_price = *prices.last().unwrap();

    let trend = if last_price > tema {
        "bullish".into()
    } else {
        "bearish".into()
    };

    Some(TemaResult { tema, trend })
}

// ── 6. Relative Momentum Index (RMI) ───────────────────────────────────────

#[derive(Clone, Default, Serialize)]
pub struct RmiResult {
    pub rmi: f64,
    pub signal: String,
}

pub fn compute_rmi(candles: &[Candle]) -> Option<RmiResult> {
    let rsi_period = 14;
    let momentum_period = 5;
    let prices = closes(candles);
    let n = prices.len();

    if n < rsi_period + momentum_period + 1 {
        return None;
    }

    // Compute momentum-lagged differences: diff[i] = price[i] - price[i - momentum_period]
    let mut diffs = Vec::new();
    for i in momentum_period..n {
        diffs.push(prices[i] - prices[i - momentum_period]);
    }

    if diffs.len() < rsi_period {
        return None;
    }

    // Compute initial average gain/loss over first rsi_period differences
    let mut avg_gain = 0.0;
    let mut avg_loss = 0.0;
    for i in 0..rsi_period {
        if diffs[i] > 0.0 {
            avg_gain += diffs[i];
        } else {
            avg_loss += -diffs[i];
        }
    }
    avg_gain /= rsi_period as f64;
    avg_loss /= rsi_period as f64;

    // Smooth using Wilder's method
    for i in rsi_period..diffs.len() {
        let gain = if diffs[i] > 0.0 { diffs[i] } else { 0.0 };
        let loss = if diffs[i] < 0.0 { -diffs[i] } else { 0.0 };
        avg_gain = (avg_gain * (rsi_period as f64 - 1.0) + gain) / rsi_period as f64;
        avg_loss = (avg_loss * (rsi_period as f64 - 1.0) + loss) / rsi_period as f64;
    }

    let rs = if avg_loss == 0.0 {
        100.0
    } else {
        avg_gain / avg_loss
    };
    let rmi = 100.0 - 100.0 / (1.0 + rs);

    let signal = if rmi > 70.0 {
        "overbought".into()
    } else if rmi < 30.0 {
        "oversold".into()
    } else {
        "neutral".into()
    };

    Some(RmiResult { rmi, signal })
}

// ── 7. Savitzky-Golay Filter (polynomial smoothing, k=3, w=15) ─────────────

#[derive(Clone, Default, Serialize)]
pub struct SavitzkyGolayResult {
    pub smoothed_price: f64,
    pub velocity: f64,
    pub acceleration: f64,
}

/// Precomputed Savitzky-Golay coefficients for window=15, polynomial order=3.
/// Source: standard tables (e.g. Steinier et al. 1972 / Gorry 1990).
///
/// Smoothing coefficients (normalized by 1/sum_of_weights for unit DC gain):
/// Raw integer numerators for w=15, k=3: [−78, −13, 42, 87, 122, 147, 162, 167, 162, 147, 122, 87, 42, −13, −78]
/// Denominator = 1105
const SG_SMOOTH: [f64; 15] = [
    -78.0 / 1105.0,
    -13.0 / 1105.0,
    42.0 / 1105.0,
    87.0 / 1105.0,
    122.0 / 1105.0,
    147.0 / 1105.0,
    162.0 / 1105.0,
    167.0 / 1105.0,
    162.0 / 1105.0,
    147.0 / 1105.0,
    122.0 / 1105.0,
    87.0 / 1105.0,
    42.0 / 1105.0,
    -13.0 / 1105.0,
    -78.0 / 1105.0,
];

/// First-derivative coefficients for w=15, k=3.
/// Derived from (J^T J)^{-1} J^T for the linear term (Vandermonde with x = -7..7, degree 3).
/// Numerators divided by 334152. Antisymmetric: c[i] = -c[N-1-i], center = 0, sum = 0.
const SG_DERIV1: [f64; 15] = [
    12922.0 / 334152.0,
    -4121.0 / 334152.0,
    -14150.0 / 334152.0,
    -18334.0 / 334152.0,
    -17842.0 / 334152.0,
    -13843.0 / 334152.0,
    -7506.0 / 334152.0,
    0.0,
    7506.0 / 334152.0,
    13843.0 / 334152.0,
    17842.0 / 334152.0,
    18334.0 / 334152.0,
    14150.0 / 334152.0,
    4121.0 / 334152.0,
    -12922.0 / 334152.0,
];

/// Second-derivative coefficients for w=15, k=3.
/// Derived from 2*(J^T J)^{-1} e_2 for the quadratic term (Vandermonde with x = -7..7, degree 3).
/// Numerators divided by 6188. Symmetric: c[i] = c[N-1-i], sum = 0.
const SG_DERIV2: [f64; 15] = [
    91.0 / 6188.0,
    52.0 / 6188.0,
    19.0 / 6188.0,
    -8.0 / 6188.0,
    -29.0 / 6188.0,
    -44.0 / 6188.0,
    -53.0 / 6188.0,
    -56.0 / 6188.0,
    -53.0 / 6188.0,
    -44.0 / 6188.0,
    -29.0 / 6188.0,
    -8.0 / 6188.0,
    19.0 / 6188.0,
    52.0 / 6188.0,
    91.0 / 6188.0,
];

/// Apply a 15-point symmetric convolution kernel to data at the center of a window.
fn convolve_center(data: &[f64], kernel: &[f64; 15], center: usize) -> f64 {
    let half = 7;
    let mut result = 0.0;
    for (k, coeff) in kernel.iter().enumerate() {
        let idx = center + k;
        if idx >= half && idx - half < data.len() {
            result += coeff * data[idx - half];
        }
    }
    result
}

pub fn compute_savitzky_golay(candles: &[Candle]) -> Option<SavitzkyGolayResult> {
    let prices = closes(candles);
    let n = prices.len();
    let window = 15usize;
    if n < window {
        return None;
    }

    // Apply at the rightmost valid center (needs 7 points on each side)
    // center + 7 must be < n, so center = n - 8
    if n < 15 {
        return None;
    }
    let center = n - 8;

    let smoothed_price = convolve_center(&prices, &SG_SMOOTH, center);
    let velocity = convolve_center(&prices, &SG_DERIV1, center);
    let acceleration = convolve_center(&prices, &SG_DERIV2, center);

    Some(SavitzkyGolayResult {
        smoothed_price,
        velocity,
        acceleration,
    })
}
