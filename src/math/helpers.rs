use crate::math::structs::Candle;

pub fn closes(candles: &[Candle]) -> Vec<f64> {
    candles.iter().map(|c| c.close as f64).collect()
}
pub fn highs(candles: &[Candle]) -> Vec<f64> {
    candles.iter().map(|c| c.high as f64).collect()
}
pub fn lows(candles: &[Candle]) -> Vec<f64> {
    candles.iter().map(|c| c.low as f64).collect()
}
pub fn typical(candles: &[Candle]) -> Vec<f64> {
    candles
        .iter()
        .map(|c| (c.high as f64 + c.low as f64 + c.close as f64) / 3.0)
        .collect()
}
pub fn mean(data: &[f64]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for &v in data {
        if v.is_finite() {
            sum += v;
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        sum / count as f64
    }
}
pub fn std_dev(data: &[f64]) -> f64 {
    if data.len() < 2 {
        return 0.0;
    }
    let m = mean(data);
    let mut sum_sq = 0.0f64;
    let mut count = 0usize;
    for &v in data {
        if v.is_finite() {
            sum_sq += (v - m).powi(2);
            count += 1;
        }
    }
    if count < 2 {
        0.0
    } else {
        (sum_sq / (count - 1) as f64).sqrt()
    }
}

pub fn variance(data: &[f64]) -> f64 {
    if data.len() < 2 {
        return 0.0;
    }
    let m = mean(data);
    let mut sum_sq = 0.0f64;
    let mut count = 0usize;
    for &v in data {
        if v.is_finite() {
            sum_sq += (v - m).powi(2);
            count += 1;
        }
    }
    if count < 2 {
        0.0
    } else {
        sum_sq / (count - 1) as f64
    }
}

pub fn compute_ema_values(prices: &[f64], period: usize) -> Vec<f64> {
    if prices.len() < period {
        return vec![];
    }
    let alpha = 2.0 / (period as f64 + 1.0);
    let mut ema = vec![prices[..period].iter().sum::<f64>() / period as f64];
    for i in period..prices.len() {
        let prev = match ema.last() {
            Some(&v) => v,
            None => break,
        };
        ema.push(prices[i] * alpha + prev * (1.0 - alpha));
    }
    ema
}

pub fn highest(data: &[f64]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    data.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}
pub fn lowest(data: &[f64]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    data.iter().copied().fold(f64::INFINITY, f64::min)
}
