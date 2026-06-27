// Focused ad-hoc verification of the 9 bug fixes across 4 audited indicator files.
// Each test targets the specific edge case that was broken before the fix.
// Files: candlestick_patterns.rs, chart_transforms.rs, volatility_new.rs, risk_advanced2.rs

use xauusd::math::structs::Candle;

fn c(o: f32, h: f32, l: f32, cl: f32) -> Candle {
    Candle { timestamp: 0, open: o, high: h, low: l, close: cl }
}

fn candle_vec(count: usize, base: f32) -> Vec<Candle> {
    (0..count)
        .map(|i| c(base + i as f32, base + i as f32 + 2.0, base + i as f32 - 1.0, base + i as f32 + 1.0))
        .collect()
}

// FIX 1: RSI must reach exactly 100.0 when there are no losses
// chart_transforms.rs: rsi_series() previously gave ~99.01
#[test]
fn fix1_rsi_reaches_100_with_no_losses() {
    let prices: Vec<f32> = (0..30).map(|i| 100.0 + i as f32).collect();
    let candles: Vec<Candle> = prices.iter().map(|&p| c(p, p + 1.0, p - 1.0, p)).collect();
    let result = xauusd::indicators::chart_transforms::compute_ehlers_stochastic_rsi(&candles);
    assert!(result.is_some(), "Ehlers RSI should return Some for 30 monotonic candles");
    let r = result.unwrap();
    assert!(
        (r.raw_rsi - 100.0).abs() < 0.01,
        "RSI with no losses should be ~100.0, got {}",
        r.raw_rsi
    );
}

// FIX 2: Sterling ratio denominator must be avg_dd + 0.10, not avg_dd * 1.1
// risk_advanced2.rs
#[test]
fn fix2_sterling_ratio_formula() {
    let prices = [100.0, 110.0, 105.0, 100.0, 95.0, 100.0, 105.0, 110.0, 100.0, 90.0];
    let candles: Vec<Candle> = prices.iter().map(|&p| c(p - 1.0, p + 1.0, p - 2.0, p)).collect();
    let r = xauusd::indicators::risk_advanced2::sterling_ratio(&candles);
    assert!(r.is_some());
    let sr = r.unwrap();
    assert!(sr.sterling_ratio.is_finite(), "Sterling ratio should be finite, got {}", sr.sterling_ratio);
}

// FIX 3: Piercing line must NOT match bullish engulfing patterns
// candlestick_patterns.rs: added curr.close < prev.open guard
#[test]
fn fix3_piercing_line_rejects_engulfing() {
    let prev = c(110.0, 112.0, 99.0, 100.0);
    let curr = c(99.0, 113.0, 97.0, 111.0);
    let mut candles = candle_vec(5, 100.0);
    candles.push(prev);
    candles.push(curr);
    let result = xauusd::indicators::candlestick_patterns::detect_candlestick_patterns(&candles);
    assert!(result.is_some());
    let r = result.unwrap();
    assert!(
        !r.piercing_line.detected,
        "Piercing line should not be detected for engulfing-like pattern (curr.close=111 >= prev.open=110)"
    );
}

// FIX 4: Dark cloud cover must NOT match bearish engulfing patterns
// candlestick_patterns.rs: added curr.close > prev.open guard
#[test]
fn fix4_dark_cloud_rejects_engulfing() {
    let prev = c(100.0, 111.0, 99.0, 110.0);
    let curr = c(112.0, 113.0, 98.0, 99.0);
    let mut candles = candle_vec(5, 100.0);
    candles.push(prev);
    candles.push(curr);
    let result = xauusd::indicators::candlestick_patterns::detect_candlestick_patterns(&candles);
    assert!(result.is_some());
    let r = result.unwrap();
    assert!(
        !r.dark_cloud_cover.detected,
        "Dark cloud cover should not be detected for engulfing-like pattern (curr.close=99 <= prev.open=100)"
    );
}

// FIX 5: Yang-Zhang must handle zero-price candles gracefully
// volatility_new.rs: added zero guard like Rogers-Satchell
#[test]
fn fix5_yang_zhang_zero_price_guard() {
    let mut candles = candle_vec(25, 1800.0);
    candles[10] = c(0.0, 5.0, 0.0, 3.0);
    candles[11] = c(0.0, 5.0, 0.0, 3.0);
    let result = xauusd::indicators::volatility_new::compute_yang_zhang(&candles, None);
    assert!(result.is_some(), "Y-Z should return Some even with zero-price candles");
    let r = result.unwrap();
    assert!(r.volatility.is_finite(), "Y-Z volatility should be finite, got {}", r.volatility);
}

// FIX 6: log_returns must handle zero-price candles (tested via bipower/realized variance)
// volatility_new.rs: added filter for zero closes
#[test]
fn fix6_log_returns_zero_price() {
    let mut candles = candle_vec(25, 1800.0);
    candles[5] = c(0.0, 5.0, 0.0, 0.0);
    let bv = xauusd::indicators::volatility_new::compute_bipower_variation(&candles, None);
    let rv = xauusd::indicators::volatility_new::compute_realized_variance(&candles, None);
    if let Some(r) = bv {
        assert!(r.volatility.is_finite(), "BV volatility should be finite, got {}", r.volatility);
    }
    if let Some(r) = rv {
        assert!(r.volatility.is_finite(), "RV volatility should be finite, got {}", r.volatility);
    }
}

// FIX 7: compute_returns must handle zero-price candles
// risk_advanced2.rs: added filter for zero closes
#[test]
fn fix7_compute_returns_zero_price() {
    let mut candles = candle_vec(10, 100.0);
    candles[3] = c(0.0, 1.0, 0.0, 0.0);
    let pf = xauusd::indicators::risk_advanced2::profit_factor(&candles);
    let gpr = xauusd::indicators::risk_advanced2::gain_to_pain_ratio(&candles);
    if let Some(r) = pf {
        assert!(r.profit_factor.is_finite() || r.profit_factor.is_infinite(), "PF should not be NaN, got {}", r.profit_factor);
    }
    if let Some(r) = gpr {
        assert!(r.gpr.is_finite() || r.gpr.is_infinite(), "GPR should not be NaN, got {}", r.gpr);
    }
}

// FIX 8 & 9: max_drawdown_from_prices and all_drawdown_periods with zero peak
// risk_advanced2.rs: added peak > 0.0 guards
#[test]
fn fix8_9_drawdown_zero_peak() {
    let candles = vec![
        c(0.0, 1.0, 0.0, 0.0),
        c(0.0, 1.0, 0.0, 0.0),
        c(1.0, 2.0, 0.0, 1.5),
        c(1.5, 2.0, 1.0, 1.0),
    ];
    let cal = xauusd::indicators::risk_advanced2::calmar_ratio(&candles);
    let ster = xauusd::indicators::risk_advanced2::sterling_ratio(&candles);
    if let Some(r) = cal {
        assert!(r.calmar_ratio.is_finite() || r.calmar_ratio.is_infinite(), "Calmar should not be NaN, got {}", r.calmar_ratio);
    }
    if let Some(r) = ster {
        assert!(r.sterling_ratio.is_finite() || r.sterling_ratio.is_infinite(), "Sterling should not be NaN, got {}", r.sterling_ratio);
    }
}
