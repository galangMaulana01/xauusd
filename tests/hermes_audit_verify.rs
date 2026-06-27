/// Focused verification for the audit fixes in main.rs, structs.rs, helpers.rs
use xauusd::math::structs::Candle;
use xauusd::math::helpers::{mean, std_dev, variance, highest, lowest, compute_ema_values, typical};

// ─── Candle::from_bytes short buffer guard ───
#[test]
fn from_bytes_short_buffer_returns_default() {
    let short_buf = [0u8; 10];
    // Before the fix this would panic; now it returns a default candle
    let c = Candle::from_bytes(&short_buf);
    assert_eq!(c.timestamp, 0);
    assert_eq!(c.open, 0.0);
    assert_eq!(c.close, 0.0);
}

#[test]
fn from_bytes_exact_24_succeeds() {
    let buf = [0u8; 24];
    let c = Candle::from_bytes(&buf);
    assert_eq!(c.timestamp, 0);
    assert_eq!(c.open, 0.0);
}

// ─── Candle::update NaN/Inf guard ───
#[test]
fn update_rejects_nan() {
    let mut c = Candle::new(100, 2000.0);
    c.update(f32::NAN);
    assert_eq!(c.close, 2000.0, "NaN must not overwrite close");
    assert_eq!(c.high, 2000.0);
    assert_eq!(c.low, 2000.0);
}

#[test]
fn update_rejects_infinity() {
    let mut c = Candle::new(100, 2000.0);
    c.update(f32::INFINITY);
    assert_eq!(c.close, 2000.0, "Inf must not overwrite close");
    c.update(f32::NEG_INFINITY);
    assert_eq!(c.close, 2000.0, "-Inf must not overwrite close");
}

#[test]
fn update_accepts_valid_price() {
    let mut c = Candle::new(100, 2000.0);
    c.update(2010.0);
    assert_eq!(c.close, 2010.0);
    assert_eq!(c.high, 2010.0);
    c.update(1990.0);
    assert_eq!(c.low, 1990.0);
}

// ─── mean() NaN filtering ───
#[test]
fn mean_skips_nan_values() {
    let m = mean(&[1.0, f64::NAN, 3.0]);
    assert!((m - 2.0).abs() < 1e-10, "mean should skip NaN, got {}", m);
}

#[test]
fn mean_all_nan_returns_zero() {
    let m = mean(&[f64::NAN, f64::NAN]);
    assert_eq!(m, 0.0, "all-NaN mean should be 0.0, got {}", m);
}

#[test]
fn mean_empty_returns_zero() {
    assert_eq!(mean(&[]), 0.0);
}

#[test]
fn mean_normal() {
    assert!((mean(&[2.0, 4.0, 6.0]) - 4.0).abs() < 1e-10);
}

// ─── std_dev() NaN filtering ───
#[test]
fn std_dev_with_nan_is_finite() {
    let sd = std_dev(&[1.0, f64::NAN, 3.0, 5.0]);
    assert!(sd.is_finite(), "std_dev should be finite with NaN input, got {}", sd);
}

#[test]
fn std_dev_single_element_zero() {
    assert_eq!(std_dev(&[5.0]), 0.0);
}

#[test]
fn std_dev_normal() {
    // mean=5.0, variance=32/7, std_dev=sqrt(32/7)≈2.138
    let sd = std_dev(&[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]);
    let expected = (32.0f64 / 7.0).sqrt();
    assert!((sd - expected).abs() < 1e-10, "expected {}, got {}", expected, sd);
}

// ─── variance() NaN filtering ───
#[test]
fn variance_with_nan_is_finite() {
    let v = variance(&[1.0, f64::NAN, 3.0, 5.0]);
    assert!(v.is_finite(), "variance should be finite with NaN input, got {}", v);
}

// ─── highest/lowest empty slice ───
#[test]
fn highest_empty_returns_zero() {
    assert_eq!(highest(&[]), 0.0);
}

#[test]
fn lowest_empty_returns_zero() {
    assert_eq!(lowest(&[]), 0.0);
}

#[test]
fn highest_normal() {
    assert_eq!(highest(&[1.0, 5.0, 3.0]), 5.0);
}

#[test]
fn lowest_normal() {
    assert_eq!(lowest(&[1.0, 5.0, 3.0]), 1.0);
}

// ─── compute_ema_values unwrap removal ───
#[test]
fn ema_empty_input() {
    assert!(compute_ema_values(&[], 5).is_empty());
}

#[test]
fn ema_short_input() {
    assert!(compute_ema_values(&[1.0, 2.0], 5).is_empty());
}

#[test]
fn ema_normal_values() {
    let prices: Vec<f64> = (0..20).map(|i| 100.0 + i as f64).collect();
    let e = compute_ema_values(&prices, 5);
    assert!(!e.is_empty());
    assert_eq!(e[0], 102.0, "first EMA = SMA of first 5");
    assert!(e.last().unwrap().is_finite());
}

// ─── typical() precision ───
#[test]
fn typical_uses_f64_precision() {
    let candles = vec![Candle {
        timestamp: 0,
        open: 2000.123,
        high: 2000.123,
        low: 1999.456,
        close: 2000.789,
    }];
    let t = typical(&candles);
    assert_eq!(t.len(), 1);
    assert!(t[0].is_finite(), "typical should be finite");
    // Candle fields are f32, so cast each to f64 individually (the fix),
    // then compute the expected result the same way
    let h = 2000.123f32 as f64;
    let l = 1999.456f32 as f64;
    let cl = 2000.789f32 as f64;
    let expected = (h + l + cl) / 3.0;
    assert!(
        (t[0] - expected).abs() < 1e-10,
        "typical mismatch: got {} expected {}",
        t[0],
        expected
    );
}
