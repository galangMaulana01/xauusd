use crate::math::helpers::*;
use crate::math::structs::Candle;
use serde::Serialize;

// ─── Result Structs ──────────────────────────────────────────────────────────

#[derive(Clone, Default, Serialize)]
pub struct StochRsiResult {
    pub stoch_rsi: f64,
    pub k: f64,
    pub d: f64,
    pub signal: String,
}

#[derive(Clone, Default, Serialize)]
pub struct UltimateOscillatorResult {
    pub uo: f64,
    pub signal: String,
}

#[derive(Clone, Default, Serialize)]
pub struct PpoResult {
    pub ppo: f64,
    pub signal_line: f64,
    pub histogram: f64,
    pub signal: String,
}

#[derive(Clone, Default, Serialize)]
pub struct TrixResult {
    pub trix: f64,
    pub signal: String,
}

#[derive(Clone, Default, Serialize)]
pub struct BalanceOfPowerResult {
    pub bop: f64,
    pub smoothed: f64,
    pub signal: String,
}

#[derive(Clone, Default, Serialize)]
pub struct RviResult {
    pub rvi: f64,
    pub signal_line: f64,
    pub signal: String,
}

#[derive(Clone, Default, Serialize)]
pub struct SchaffTrendCycleResult {
    pub stc: f64,
    pub signal: String,
}

#[derive(Clone, Default, Serialize)]
pub struct ZlemaResult {
    pub zlema: f64,
    pub signal: String,
}

#[derive(Clone, Default, Serialize)]
pub struct AlmaResult {
    pub alma: f64,
    pub signal: String,
}

#[derive(Clone, Default, Serialize)]
pub struct T3Result {
    pub t3: f64,
    pub signal: String,
}

#[derive(Clone, Default, Serialize)]
pub struct McginleyDynamicResult {
    pub mcginley: f64,
    pub signal: String,
}

#[derive(Clone, Default, Serialize)]
pub struct ConnorsRsiResult {
    pub crsi: f64,
    pub rsi_close: f64,
    pub rsi_streak: f64,
    pub roc_rank: f64,
    pub signal: String,
}

#[derive(Clone, Default, Serialize)]
pub struct MassIndexResult {
    pub mass_index: f64,
    pub reversal: bool,
    pub signal: String,
}

// ─── Internal helpers ────────────────────────────────────────────────────────

fn compute_rsi_values(prices: &[f64], period: usize) -> Vec<f64> {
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
    let rs = if al == 0.0 { 100.0 } else { ag / al };
    rsi_vals.push(100.0 - 100.0 / (1.0 + rs));
    for i in period..gains.len() {
        ag = (ag * (period as f64 - 1.0) + gains[i]) / period as f64;
        al = (al * (period as f64 - 1.0) + losses[i]) / period as f64;
        let rs = if al == 0.0 { 100.0 } else { ag / al };
        rsi_vals.push(100.0 - 100.0 / (1.0 + rs));
    }
    rsi_vals
}

fn sma(data: &[f64], period: usize) -> Vec<f64> {
    if data.len() < period {
        return vec![];
    }
    let mut result = Vec::with_capacity(data.len() - period + 1);
    for i in (period - 1)..data.len() {
        result.push(data[i + 1 - period..=i].iter().sum::<f64>() / period as f64);
    }
    result
}

fn rolling_min(data: &[f64], period: usize) -> Vec<f64> {
    if data.len() < period {
        return vec![];
    }
    let mut result = Vec::with_capacity(data.len() - period + 1);
    for i in (period - 1)..data.len() {
        result.push(lowest(&data[i + 1 - period..=i]));
    }
    result
}

fn rolling_max(data: &[f64], period: usize) -> Vec<f64> {
    if data.len() < period {
        return vec![];
    }
    let mut result = Vec::with_capacity(data.len() - period + 1);
    for i in (period - 1)..data.len() {
        result.push(highest(&data[i + 1 - period..=i]));
    }
    result
}

fn opens(candles: &[Candle]) -> Vec<f64> {
    candles.iter().map(|c| c.open as f64).collect()
}

fn timestamps(candles: &[Candle]) -> Vec<u64> {
    candles.iter().map(|c| c.timestamp).collect()
}

// ─── 1. Stochastic RSI ───────────────────────────────────────────────────────

/// Stochastic RSI: applies the Stochastic formula to RSI values.
/// StochRSI = (RSI - min(RSI,period)) / (max(RSI,period) - min(RSI,period))
/// K = SMA(StochRSI, 3), D = SMA(K, 3)
pub fn compute_stoch_rsi(candles: &[Candle]) -> Option<StochRsiResult> {
    let period = 14usize;
    let prices = closes(candles);
    if prices.len() < period * 2 {
        return None;
    }
    let rsi_vals = compute_rsi_values(&prices, period);
    if rsi_vals.len() < period {
        return None;
    }
    // Compute StochRSI over last `period` RSI values
    let recent_rsi = &rsi_vals[rsi_vals.len() - period..];
    let min_rsi = lowest(recent_rsi);
    let max_rsi = highest(recent_rsi);
    let range = max_rsi - min_rsi;
    let stoch_rsi = if range < 1e-12 {
        50.0
    } else {
        (rsi_vals[rsi_vals.len() - 1] - min_rsi) / range * 100.0
    };
    // Build StochRSI series for SMA(K) and SMA(D)
    let mut stoch_rsi_series = Vec::with_capacity(rsi_vals.len() - period + 1);
    for i in (period - 1)..rsi_vals.len() {
        let window = &rsi_vals[i + 1 - period..=i];
        let lo = lowest(window);
        let hi = highest(window);
        let r = hi - lo;
        stoch_rsi_series.push(if r < 1e-12 {
            50.0
        } else {
            (rsi_vals[i] - lo) / r * 100.0
        });
    }
    let k_series = sma(&stoch_rsi_series, 3);
    let d_series = sma(&k_series, 3);
    let k = *k_series.last().unwrap_or(&stoch_rsi);
    let d = *d_series.last().unwrap_or(&k);
    let signal = if k > 80.0 {
        "overbought".into()
    } else if k < 20.0 {
        "oversold".into()
    } else {
        "neutral".into()
    };
    Some(StochRsiResult {
        stoch_rsi,
        k,
        d,
        signal,
    })
}

// ─── 2. Ultimate Oscillator ──────────────────────────────────────────────────

/// Ultimate Oscillator (Larry Williams):
/// BP = Close - min(Low, PrevClose), TR = max(High, PrevClose) - min(Low, PrevClose)
/// Avg7/14/28 = sum(BP,n)/sum(TR,n)
/// UO = 100 * (4*Avg7 + 2*Avg14 + Avg28) / 7
pub fn compute_ultimate_oscillator(candles: &[Candle]) -> Option<UltimateOscillatorResult> {
    if candles.len() < 29 {
        return None;
    }
    let cs = closes(candles);
    let hs = highs(candles);
    let ls = lows(candles);
    let n = cs.len();
    // Build BP and TR series (starting from index 1)
    let mut bp = Vec::with_capacity(n - 1);
    let mut tr = Vec::with_capacity(n - 1);
    for i in 1..n {
        let prev_close = cs[i - 1];
        let true_low = ls[i].min(prev_close);
        let true_high = hs[i].max(prev_close);
        bp.push(cs[i] - true_low);
        tr.push(true_high - true_low);
    }
    let m = bp.len();
    if m < 28 {
        return None;
    }
    let bp7: f64 = bp[m - 7..].iter().sum();
    let tr7: f64 = tr[m - 7..].iter().sum();
    let bp14: f64 = bp[m - 14..].iter().sum();
    let tr14: f64 = tr[m - 14..].iter().sum();
    let bp28: f64 = bp[m - 28..].iter().sum();
    let tr28: f64 = tr[m - 28..].iter().sum();
    let avg7 = if tr7 < 1e-12 { 0.0 } else { bp7 / tr7 };
    let avg14 = if tr14 < 1e-12 { 0.0 } else { bp14 / tr14 };
    let avg28 = if tr28 < 1e-12 { 0.0 } else { bp28 / tr28 };
    let uo = 100.0 * (4.0 * avg7 + 2.0 * avg14 + avg28) / 7.0;
    let signal = if uo > 70.0 {
        "overbought".into()
    } else if uo < 30.0 {
        "oversold".into()
    } else {
        "neutral".into()
    };
    Some(UltimateOscillatorResult { uo, signal })
}

// ─── 3. Percentage Price Oscillator (PPO) ────────────────────────────────────

/// PPO = (EMA12 - EMA26) / EMA26 * 100
/// Signal = EMA9(PPO line series)
/// Histogram = PPO - Signal
pub fn compute_ppo(candles: &[Candle]) -> Option<PpoResult> {
    let prices = closes(candles);
    if prices.len() < 35 {
        return None;
    }
    let ema12 = compute_ema_values(&prices, 12);
    let ema26 = compute_ema_values(&prices, 26);
    if ema12.is_empty() || ema26.is_empty() {
        return None;
    }
    // The EMA12 and EMA26 have different start indices.
    // ema12 starts at index 11, ema26 starts at index 25.
    // We align them: ema12 has (n-11) values, ema26 has (n-25) values.
    // PPO series uses the overlapping region.
    let offset = 25 - 11; // ema12 is `offset` elements ahead
    let len = ema26.len();
    if len == 0 {
        return None;
    }
    let mut ppo_line = Vec::with_capacity(len);
    for i in 0..len {
        let e12_val = ema12[offset + i];
        let e26_val = ema26[i];
        ppo_line.push(if e26_val.abs() < 1e-12 {
            0.0
        } else {
            (e12_val - e26_val) / e26_val * 100.0
        });
    }
    if ppo_line.is_empty() {
        return None;
    }
    let ppo = *ppo_line.last().unwrap();
    let signal_series = compute_ema_values(&ppo_line, 9);
    let signal_line = if signal_series.is_empty() {
        ppo
    } else {
        *signal_series.last().unwrap()
    };
    let histogram = ppo - signal_line;
    let signal = if ppo > signal_line {
        "bullish".into()
    } else if ppo < signal_line {
        "bearish".into()
    } else {
        "neutral".into()
    };
    Some(PpoResult {
        ppo,
        signal_line,
        histogram,
        signal,
    })
}

// ─── 4. TRIX ─────────────────────────────────────────────────────────────────

/// TRIX: Triple exponential smoothed rate of change.
/// EMA1 = EMA(Close, 15), EMA2 = EMA(EMA1, 15), EMA3 = EMA(EMA2, 15)
/// TRIX = (EMA3[i] - EMA3[i-1]) / EMA3[i-1] * 100
pub fn compute_trix(candles: &[Candle]) -> Option<TrixResult> {
    let period = 15usize;
    let prices = closes(candles);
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
    if ema3.len() < 2 {
        return None;
    }
    let n = ema3.len();
    let trix = if ema3[n - 2].abs() < 1e-12 {
        0.0
    } else {
        (ema3[n - 1] - ema3[n - 2]) / ema3[n - 2] * 100.0
    };
    let signal = if trix > 0.0 {
        "bullish".into()
    } else if trix < 0.0 {
        "bearish".into()
    } else {
        "neutral".into()
    };
    Some(TrixResult { trix, signal })
}

// ─── 5. Balance of Power ─────────────────────────────────────────────────────

/// BOP = (Close - Open) / (High - Low), smoothed with SMA(14)
pub fn compute_balance_of_power(candles: &[Candle]) -> Option<BalanceOfPowerResult> {
    let period = 14usize;
    if candles.len() < period {
        return None;
    }
    let cs = closes(candles);
    let os = opens(candles);
    let hs = highs(candles);
    let ls = lows(candles);
    let n = cs.len();
    let mut bop_vals = Vec::with_capacity(n);
    for i in 0..n {
        let range = hs[i] - ls[i];
        bop_vals.push(if range.abs() < 1e-12 {
            0.0
        } else {
            (cs[i] - os[i]) / range
        });
    }
    if bop_vals.len() < period {
        return None;
    }
    let smoothed = bop_vals[n - period..].iter().sum::<f64>() / period as f64;
    let bop = *bop_vals.last().unwrap();
    let signal = if smoothed > 0.25 {
        "strong_bullish".into()
    } else if smoothed > 0.0 {
        "bullish".into()
    } else if smoothed < -0.25 {
        "strong_bearish".into()
    } else if smoothed < 0.0 {
        "bearish".into()
    } else {
        "neutral".into()
    };
    Some(BalanceOfPowerResult {
        bop,
        smoothed,
        signal,
    })
}

// ─── 6. Relative Vigor Index (RVI) ──────────────────────────────────────────

/// RVI: Measures conviction of a recent price move.
/// NUM = weighted average of (C-O) over 4 bars, averaged over 10 periods
/// DEN = weighted average of (H-L) over 4 bars, averaged over 10 periods
/// RVI = SMA(NUM,10) / SMA(DEN,10)
/// Signal = (RVI + 2*RVI1 + 2*RVI2 + RVI3) / 6
pub fn compute_rvi(candles: &[Candle]) -> Option<RviResult> {
    let period = 10usize;
    if candles.len() < period + 3 {
        return None;
    }
    let cs = closes(candles);
    let os = opens(candles);
    let hs = highs(candles);
    let ls = lows(candles);
    let n = cs.len();
    // Compute NUM and DEN for each bar using weighted average of 4 bars
    // weight = [1, 2, 2, 1], divisor = 6
    let mut num_vals = Vec::with_capacity(n.saturating_sub(3));
    let mut den_vals = Vec::with_capacity(n.saturating_sub(3));
    for i in 3..n {
        let co0 = cs[i] - os[i];
        let co1 = cs[i - 1] - os[i - 1];
        let co2 = cs[i - 2] - os[i - 2];
        let co3 = cs[i - 3] - os[i - 3];
        num_vals.push((co0 + 2.0 * co1 + 2.0 * co2 + co3) / 6.0);

        let hl0 = hs[i] - ls[i];
        let hl1 = hs[i - 1] - ls[i - 1];
        let hl2 = hs[i - 2] - ls[i - 2];
        let hl3 = hs[i - 3] - ls[i - 3];
        den_vals.push((hl0 + 2.0 * hl1 + 2.0 * hl2 + hl3) / 6.0);
    }
    if num_vals.len() < period {
        return None;
    }
    let num_sma = sma(&num_vals, period);
    let den_sma = sma(&den_vals, period);
    if num_sma.is_empty() || den_sma.is_empty() {
        return None;
    }
    let m = num_sma.len();
    // Build RVI series
    let mut rvi_series = Vec::with_capacity(m);
    for i in 0..m {
        rvi_series.push(if den_sma[i].abs() < 1e-12 {
            0.0
        } else {
            num_sma[i] / den_sma[i]
        });
    }
    if rvi_series.is_empty() {
        return None;
    }
    let rvi = *rvi_series.last().unwrap();
    // Signal = weighted avg of last 4 RVI values
    let s = rvi_series.len();
    let signal_line = if s >= 4 {
        (rvi_series[s - 1]
            + 2.0 * rvi_series[s - 2]
            + 2.0 * rvi_series[s - 3]
            + rvi_series[s - 4])
            / 6.0
    } else {
        rvi
    };
    let signal = if rvi > signal_line {
        "bullish".into()
    } else if rvi < signal_line {
        "bearish".into()
    } else {
        "neutral".into()
    };
    Some(RviResult {
        rvi,
        signal_line,
        signal,
    })
}

// ─── 7. Schaff Trend Cycle ───────────────────────────────────────────────────

/// STC: MACD-based with double-smoothed stochastic.
/// MACD = EMA12 - EMA26
/// Stochastic of MACD, then double-smooth with EMA3.
pub fn compute_schaff_trend_cycle(candles: &[Candle]) -> Option<SchaffTrendCycleResult> {
    let prices = closes(candles);
    if prices.len() < 35 {
        return None;
    }
    let ema12 = compute_ema_values(&prices, 12);
    let ema26 = compute_ema_values(&prices, 26);
    if ema12.is_empty() || ema26.is_empty() {
        return None;
    }
    let offset = 25 - 11;
    let len = ema26.len();
    if len < 10 {
        return None;
    }
    let mut macd_line = Vec::with_capacity(len);
    for i in 0..len {
        macd_line.push(ema12[offset + i] - ema26[i]);
    }
    // First stochastic application on MACD
    let stoch_period = 10usize;
    if macd_line.len() < stoch_period {
        return None;
    }
    let mut stoch1 = Vec::with_capacity(macd_line.len() - stoch_period + 1);
    for i in (stoch_period - 1)..macd_line.len() {
        let window = &macd_line[i + 1 - stoch_period..=i];
        let lo = lowest(window);
        let hi = highest(window);
        let range = hi - lo;
        stoch1.push(if range.abs() < 1e-12 {
            50.0
        } else {
            (macd_line[i] - lo) / range * 100.0
        });
    }
    if stoch1.is_empty() {
        return None;
    }
    // Double smooth with EMA3
    let ema_st1 = compute_ema_values(&stoch1, 3);
    if ema_st1.is_empty() {
        return None;
    }
    let ema_st2 = compute_ema_values(&ema_st1, 3);
    if ema_st2.is_empty() {
        return None;
    }
    // Second stochastic application on double-smoothed series
    let stc_raw = *ema_st2.last().unwrap();
    // Re-apply stochastic to the double-smoothed series
    let stc = if ema_st2.len() >= stoch_period {
        let window = &ema_st2[ema_st2.len() - stoch_period..];
        let lo = lowest(window);
        let hi = highest(window);
        let range = hi - lo;
        if range.abs() < 1e-12 {
            50.0
        } else {
            (stc_raw - lo) / range * 100.0
        }
    } else {
        stc_raw
    };
    let signal = if stc > 80.0 {
        "overbought".into()
    } else if stc < 20.0 {
        "oversold".into()
    } else {
        "neutral".into()
    };
    Some(SchaffTrendCycleResult { stc, signal })
}

// ─── 8. ZLEMA - Zero Lag EMA ────────────────────────────────────────────────

/// ZLEMA: lag = (period-1)/2; ZLEMA = EMA(2*Close - Close[lag], period)
pub fn compute_zlema(candles: &[Candle]) -> Option<ZlemaResult> {
    let period = 21usize;
    let lag = (period - 1) / 2;
    let prices = closes(candles);
    if prices.len() < period + lag {
        return None;
    }
    // Build adjusted series: 2*Close[i] - Close[i-lag]
    let mut adjusted = Vec::with_capacity(prices.len() - lag);
    for i in lag..prices.len() {
        adjusted.push(2.0 * prices[i] - prices[i - lag]);
    }
    if adjusted.len() < period {
        return None;
    }
    let zlema_vals = compute_ema_values(&adjusted, period);
    if zlema_vals.is_empty() {
        return None;
    }
    let zlema = *zlema_vals.last().unwrap();
    let price = *prices.last().unwrap();
    let signal = if price > zlema {
        "bullish".into()
    } else if price < zlema {
        "bearish".into()
    } else {
        "neutral".into()
    };
    Some(ZlemaResult { zlema, signal })
}

// ─── 9. ALMA - Arnaud Legoux Moving Average ──────────────────────────────────

/// ALMA: Gaussian-weighted moving average.
/// w[i] = exp(-((i-m)^2) / (2*s^2))
/// m = offset*(window-1), s = window/sigma
pub fn compute_alma(candles: &[Candle]) -> Option<AlmaResult> {
    let window = 20usize;
    let offset = 0.85f64;
    let sigma = 6.0f64;
    let prices = closes(candles);
    if prices.len() < window {
        return None;
    }
    let m = offset * (window as f64 - 1.0);
    let s = window as f64 / sigma;
    let s2 = s * s;
    let recent = &prices[prices.len() - window..];
    // Pre-compute weights
    let mut weights = Vec::with_capacity(window);
    for i in 0..window {
        let diff = i as f64 - m;
        weights.push((-diff * diff / (2.0 * s2)).exp());
    }
    let w_sum: f64 = weights.iter().sum();
    if w_sum.abs() < 1e-15 {
        return None;
    }
    let alma: f64 = weights
        .iter()
        .zip(recent.iter())
        .map(|(w, p)| w * p)
        .sum::<f64>()
        / w_sum;
    let price = *prices.last().unwrap();
    let signal = if price > alma {
        "bullish".into()
    } else if price < alma {
        "bearish".into()
    } else {
        "neutral".into()
    };
    Some(AlmaResult { alma, signal })
}

// ─── 10. T3 Moving Average ───────────────────────────────────────────────────

/// T3: Triple-smoothed EMA with volume factor v=0.7.
/// Uses 6-term polynomial of nested EMAs (Tillson method).
pub fn compute_t3(candles: &[Candle]) -> Option<T3Result> {
    let period = 5usize;
    let v = 0.7f64;
    let prices = closes(candles);
    if prices.len() < period * 6 {
        return None;
    }
    let e1 = compute_ema_values(&prices, period);
    if e1.len() < period * 5 {
        return None;
    }
    let e2 = compute_ema_values(&e1, period);
    if e2.len() < period * 4 {
        return None;
    }
    let e3 = compute_ema_values(&e2, period);
    if e3.len() < period * 3 {
        return None;
    }
    let e4 = compute_ema_values(&e3, period);
    if e4.len() < period * 2 {
        return None;
    }
    let e5 = compute_ema_values(&e4, period);
    if e5.len() < period {
        return None;
    }
    let e6 = compute_ema_values(&e5, period);
    if e6.is_empty() {
        return None;
    }
    // T3 coefficients
    let v2 = v * v;
    let v3 = v2 * v;
    let c1 = -v3;
    let c2 = 3.0 * v2 + 3.0 * v3;
    let c3 = -6.0 * v2 - 3.0 * v - 3.0 * v3;
    let c4 = 1.0 + 3.0 * v + v3 + 3.0 * v2;
    // We need aligned values from e1..e6 at the same index
    // e6 is the most lagged. Each successive EMA loses (period-1) elements.
    // To get corresponding values: e6 has len n6, e5 has n6+(period-1) etc.
    let idx6 = e6.len() - 1;
    let idx5 = e5.len() - 1;
    let idx4 = e4.len() - 1;
    let idx3 = e3.len() - 1;
    // Tillson T3: coefficients applied to 6 nested EMAs
    // c1=-v^3, c2=3v^3+3v^2, c3=-3v^3-6v^2-3v, c4=v^3+3v^2+3v+1
    // T3 = c1*EMA6 + c2*EMA5 + c3*EMA4 + c4*EMA3
    let t3_final = c1 * e6[idx6] + c2 * e5[idx5] + c3 * e4[idx4] + c4 * e3[idx3];
    let price = *prices.last().unwrap();
    let signal = if price > t3_final {
        "bullish".into()
    } else if price < t3_final {
        "bearish".into()
    } else {
        "neutral".into()
    };
    Some(T3Result {
        t3: t3_final,
        signal,
    })
}

// ─── 11. McGinley Dynamic ────────────────────────────────────────────────────

/// MD = MD_prev + (Price - MD_prev) / (N * (Price/MD_prev)^4)
pub fn compute_mcginley_dynamic(candles: &[Candle]) -> Option<McginleyDynamicResult> {
    let n_period = 14usize;
    let prices = closes(candles);
    if prices.len() < n_period {
        return None;
    }
    // Initialize with SMA of first n_period values
    let mut md: f64 = prices[..n_period].iter().sum::<f64>() / n_period as f64;
    for i in n_period..prices.len() {
        let p = prices[i];
        if md.abs() < 1e-12 {
            md = p;
        } else {
            let ratio = p / md;
            let ratio4 = ratio.powi(4);
            let denom = n_period as f64 * ratio4;
            if denom.abs() < 1e-12 {
                md = p;
            } else {
                md += (p - md) / denom;
            }
        }
    }
    let price = *prices.last().unwrap();
    let signal = if price > md {
        "bullish".into()
    } else if price < md {
        "bearish".into()
    } else {
        "neutral".into()
    };
    Some(McginleyDynamicResult {
        mcginley: md,
        signal,
    })
}

// ─── 12. Connors RSI ─────────────────────────────────────────────────────────

/// CRSI = (RSI(close,3) + RSI(streak,2) + ROC_rank(percentChange,100)) / 3
/// streak = consecutive up/down days count
/// ROC_rank = percentile rank of 1-period % change over lookback
pub fn compute_connors_rsi(candles: &[Candle]) -> Option<ConnorsRsiResult> {
    let prices = closes(candles);
    if prices.len() < 110 {
        return None;
    }
    // 1. RSI of close prices with period 3
    let rsi_close_vals = compute_rsi_values(&prices, 3);
    if rsi_close_vals.is_empty() {
        return None;
    }
    let rsi_close = *rsi_close_vals.last().unwrap();
    // 2. Compute streaks
    let mut streaks = Vec::with_capacity(prices.len() - 1);
    let mut current_streak: f64 = 0.0;
    for i in 1..prices.len() {
        if prices[i] > prices[i - 1] {
            if current_streak >= 0.0 {
                current_streak += 1.0;
            } else {
                current_streak = 1.0;
            }
        } else if prices[i] < prices[i - 1] {
            if current_streak <= 0.0 {
                current_streak -= 1.0;
            } else {
                current_streak = -1.0;
            }
        } else {
            current_streak = 0.0;
        }
        streaks.push(current_streak);
    }
    let rsi_streak_vals = compute_rsi_values(&streaks, 2);
    let rsi_streak = if rsi_streak_vals.is_empty() {
        50.0
    } else {
        *rsi_streak_vals.last().unwrap()
    };
    // 3. ROC rank (percentile rank of 1-period % change)
    let mut pct_changes = Vec::with_capacity(prices.len() - 1);
    for i in 1..prices.len() {
        pct_changes.push(if prices[i - 1].abs() < 1e-12 {
            0.0
        } else {
            (prices[i] - prices[i - 1]) / prices[i - 1] * 100.0
        });
    }
    let lookback = 100usize;
    if pct_changes.len() < lookback {
        return None;
    }
    let current_pct = *pct_changes.last().unwrap();
    let recent = &pct_changes[pct_changes.len() - lookback..];
    let rank_count = recent.iter().filter(|&&v| v < current_pct).count() as f64;
    let roc_rank = rank_count / lookback as f64 * 100.0;
    let crsi = (rsi_close + rsi_streak + roc_rank) / 3.0;
    let signal = if crsi > 80.0 {
        "overbought".into()
    } else if crsi < 20.0 {
        "oversold".into()
    } else {
        "neutral".into()
    };
    Some(ConnorsRsiResult {
        crsi,
        rsi_close,
        rsi_streak,
        roc_rank,
        signal,
    })
}

// ─── 13. Mass Index ──────────────────────────────────────────────────────────

/// Mass Index: Detects trend reversals via range expansion.
/// SingleEMA = EMA(High-Low, 9)
/// DoubleEMA = EMA(SingleEMA, 9)
/// Ratio = SingleEMA / DoubleEMA
/// MassIndex = sum(Ratio, 25)
pub fn compute_mass_index(candles: &[Candle]) -> Option<MassIndexResult> {
    let hs = highs(candles);
    let ls = lows(candles);
    let n = hs.len();
    if n < 43 {
        // Need at least 9 + 9 + 25 = 43 for full computation
        return None;
    }
    // High-Low range
    let range: Vec<f64> = hs.iter().zip(ls.iter()).map(|(h, l)| h - l).collect();
    // Single EMA of range
    let single_ema = compute_ema_values(&range, 9);
    if single_ema.len() < 25 {
        return None;
    }
    // Double EMA of single EMA
    let double_ema = compute_ema_values(&single_ema, 9);
    if double_ema.len() < 25 {
        return None;
    }
    // Align: single_ema starts at index 8, double_ema starts at index 16
    // So double_ema[j] corresponds to single_ema[j + 8]
    let offset = 8usize; // single_ema is `offset` ahead of double_ema
    let len = double_ema.len();
    let mut ratio = Vec::with_capacity(len);
    for i in 0..len {
        let se = single_ema[offset + i];
        let de = double_ema[i];
        ratio.push(if de.abs() < 1e-12 { 1.0 } else { se / de });
    }
    if ratio.len() < 25 {
        return None;
    }
    // Mass Index = sum of last 25 ratios
    let mass_index: f64 = ratio[ratio.len() - 25..].iter().sum();
    // Also check previous window for reversal signal
    let prev_mass_index = if ratio.len() >= 26 {
        ratio[ratio.len() - 26..ratio.len() - 1].iter().sum::<f64>()
    } else {
        mass_index
    };
    let reversal = prev_mass_index > 27.0 && mass_index < 26.5;
    let signal = if reversal {
        "reversal_signal".into()
    } else if mass_index > 27.0 {
        "high_expansion".into()
    } else {
        "normal".into()
    };
    Some(MassIndexResult {
        mass_index,
        reversal,
        signal,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::structs::Candle;

    fn make_candles(n: usize, base: f32, step: f32) -> Vec<Candle> {
        (0..n)
            .map(|i| {
                let p = base + step * i as f32;
                Candle {
                    timestamp: 1000 + i as u64,
                    open: p - 0.5,
                    high: p + 2.0,
                    low: p - 2.0,
                    close: p,
                }
            })
            .collect()
    }

    #[test]
    fn stoch_rsi_ok() {
        let c = make_candles(150, 1800.0, 0.5);
        let r = compute_stoch_rsi(&c).unwrap();
        assert!(r.k >= 0.0 && r.k <= 100.0, "k={}", r.k);
        assert!(r.d >= 0.0 && r.d <= 100.0, "d={}", r.d);
        assert!(!r.signal.is_empty());
    }

    #[test]
    fn ultimate_oscillator_ok() {
        let c = make_candles(150, 1800.0, 0.5);
        let r = compute_ultimate_oscillator(&c).unwrap();
        assert!(r.uo >= 0.0 && r.uo <= 100.0, "uo={}", r.uo);
        assert!(!r.signal.is_empty());
    }

    #[test]
    fn ppo_ok() {
        let c = make_candles(150, 1800.0, 0.5);
        let r = compute_ppo(&c).unwrap();
        assert!(!r.signal.is_empty());
    }

    #[test]
    fn trix_ok() {
        let c = make_candles(150, 1800.0, 0.5);
        let r = compute_trix(&c).unwrap();
        assert!(!r.signal.is_empty());
    }

    #[test]
    fn balance_of_power_ok() {
        let c = make_candles(150, 1800.0, 0.5);
        let r = compute_balance_of_power(&c).unwrap();
        assert!(r.bop >= -1.0 && r.bop <= 1.0, "bop={}", r.bop);
        assert!(!r.signal.is_empty());
    }

    #[test]
    fn rvi_ok() {
        let c = make_candles(150, 1800.0, 0.5);
        let r = compute_rvi(&c).unwrap();
        assert!(!r.signal.is_empty());
    }

    #[test]
    fn schaff_trend_cycle_ok() {
        let c = make_candles(150, 1800.0, 0.5);
        let r = compute_schaff_trend_cycle(&c).unwrap();
        assert!(r.stc >= 0.0 && r.stc <= 100.0, "stc={}", r.stc);
        assert!(!r.signal.is_empty());
    }

    #[test]
    fn zlema_ok() {
        let c = make_candles(150, 1800.0, 0.5);
        let r = compute_zlema(&c).unwrap();
        assert!(!r.signal.is_empty());
    }

    #[test]
    fn alma_ok() {
        let c = make_candles(150, 1800.0, 0.5);
        let r = compute_alma(&c).unwrap();
        assert!(!r.signal.is_empty());
    }

    #[test]
    fn t3_ok() {
        let c = make_candles(150, 1800.0, 0.5);
        let r = compute_t3(&c).unwrap();
        assert!(!r.signal.is_empty());
    }

    #[test]
    fn mcginley_dynamic_ok() {
        let c = make_candles(150, 1800.0, 0.5);
        let r = compute_mcginley_dynamic(&c).unwrap();
        assert!(!r.signal.is_empty());
    }

    #[test]
    fn connors_rsi_ok() {
        let c = make_candles(150, 1800.0, 0.5);
        let r = compute_connors_rsi(&c).unwrap();
        assert!(r.crsi >= 0.0 && r.crsi <= 100.0, "crsi={}", r.crsi);
        assert!(!r.signal.is_empty());
    }

    #[test]
    fn mass_index_ok() {
        let c = make_candles(150, 1800.0, 0.5);
        let r = compute_mass_index(&c).unwrap();
        assert!(r.mass_index > 0.0, "mi={}", r.mass_index);
        assert!(!r.signal.is_empty());
    }

    #[test]
    fn short_input_returns_none() {
        let c = make_candles(5, 1800.0, 1.0);
        assert!(compute_stoch_rsi(&c).is_none());
        assert!(compute_ultimate_oscillator(&c).is_none());
        assert!(compute_ppo(&c).is_none());
        assert!(compute_trix(&c).is_none());
        assert!(compute_connors_rsi(&c).is_none());
        assert!(compute_mass_index(&c).is_none());
        assert!(compute_zlema(&c).is_none());
        assert!(compute_alma(&c).is_none());
        assert!(compute_t3(&c).is_none());
    }
}
