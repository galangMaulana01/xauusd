use serde::Serialize;

use crate::math::structs::Candle;

/// Result structs for advanced volatility estimators

#[derive(Clone, Default, Serialize)]
pub struct YangZhangResult {
    pub volatility: f64,
    pub overnight_var: f64,
    pub close_to_close_var: f64,
    pub rogers_satchell_var: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct RogersSatchellResult {
    pub volatility: f64,
    pub variance: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct BipowerVariationResult {
    pub volatility: f64,
    pub bipower_var: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct RealizedVarianceResult {
    pub volatility: f64,
    pub variance: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct GarmanKlassYangZhangResult {
    pub volatility: f64,
    pub overnight_var: f64,
    pub intraday_var: f64,
    pub rs_var: f64,
}

const ANNUALIZATION_FACTOR: f64 = 252.0;
const DEFAULT_PERIOD: usize = 20;

// ─── Helpers ─────────────────────────────────────────────────────────────────

/// Compute log returns of close prices: ln(close[i] / close[i-1])
fn log_returns(candles: &[Candle]) -> Vec<f64> {
    candles
        .windows(2)
        .filter(|w| w[0].close > 0.0 && w[1].close > 0.0)
        .map(|w| (w[1].close as f64 / w[0].close as f64).ln())
        .collect()
}

/// Variance of a slice (population variance, dividing by n)
fn variance_pop(data: &[f64]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let m = data.iter().sum::<f64>() / data.len() as f64;
    data.iter().map(|x| (x - m).powi(2)).sum::<f64>() / data.len() as f64
}

/// Mean of a slice
fn mean(data: &[f64]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    data.iter().sum::<f64>() / data.len() as f64
}

// ─── 1. Yang-Zhang Volatility ───────────────────────────────────────────────

/// Yang-Zhang (2000) volatility estimator.
/// Combines overnight, close-to-close, and Rogers-Satchell components.
/// k = 0.34 / (1.34 + (n+1)/(n-1))
/// yz_var = overnight_var + k * close_to_close_var + (1-k) * rs_var
pub fn compute_yang_zhang(
    candles: &[Candle],
    period: Option<usize>,
) -> Option<YangZhangResult> {
    let n = period.unwrap_or(DEFAULT_PERIOD);
    if candles.len() < n + 1 {
        return None;
    }

    let mut overnight = Vec::with_capacity(candles.len() - 1);
    let mut close_to_close = Vec::with_capacity(candles.len() - 1);
    let mut rs_terms = Vec::with_capacity(candles.len() - 1);

    for i in 1..candles.len() {
        let o = candles[i].open as f64;
        let h = candles[i].high as f64;
        let l = candles[i].low as f64;
        let c = candles[i].close as f64;
        let pc = candles[i - 1].close as f64;

        if o <= 0.0 || h <= 0.0 || l <= 0.0 || c <= 0.0 || pc <= 0.0 {
            continue;
        }

        overnight.push((o / pc).ln());
        close_to_close.push((c / o).ln());
        rs_terms.push((h / c).ln() * (h / o).ln() + (l / c).ln() * (l / o).ln());
    }

    if overnight.len() < n {
        return None;
    }

    // Use last `n` observations
    let ov = &overnight[overnight.len() - n..];
    let cc = &close_to_close[close_to_close.len() - n..];
    let rs = &rs_terms[rs_terms.len() - n..];

    // Yang-Zhang (2000) uses sample variance (n-1 denominator) for overnight and close-to-close
    let overnight_var = {
        let m = ov.iter().sum::<f64>() / ov.len() as f64;
        ov.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (ov.len() - 1).max(1) as f64
    };
    let cc_var = {
        let m = cc.iter().sum::<f64>() / cc.len() as f64;
        cc.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (cc.len() - 1).max(1) as f64
    };
    let rs_var = mean(rs);

    let n_f = n as f64;
    let k = 0.34 / (1.34 + (n_f + 1.0) / (n_f - 1.0));

    let yz_var = overnight_var + k * cc_var + (1.0 - k) * rs_var;
    let yz_vol = yz_var.max(0.0).sqrt() * ANNUALIZATION_FACTOR.sqrt();

    Some(YangZhangResult {
        volatility: yz_vol,
        overnight_var,
        close_to_close_var: cc_var,
        rogers_satchell_var: rs_var,
    })
}

// ─── 2. Rogers-Satchell Volatility ──────────────────────────────────────────

/// Rogers-Satchell (1991) volatility estimator.
/// Drift-independent, uses OHLC data.
/// rs_var = mean( ln(h/c)*ln(h/o) + ln(l/c)*ln(l/o) )
pub fn compute_rogers_satchell(
    candles: &[Candle],
    period: Option<usize>,
) -> Option<RogersSatchellResult> {
    let n = period.unwrap_or(DEFAULT_PERIOD);
    if candles.len() < n {
        return None;
    }

    let mut rs_vals = Vec::with_capacity(candles.len());
    for c in candles {
        let o = c.open as f64;
        let h = c.high as f64;
        let l = c.low as f64;
        let cl = c.close as f64;
        if o <= 0.0 || h <= 0.0 || l <= 0.0 || cl <= 0.0 {
            continue;
        }
        let val = (h / cl).ln() * (h / o).ln() + (l / cl).ln() * (l / o).ln();
        rs_vals.push(val);
    }

    if rs_vals.len() < n {
        return None;
    }

    let window = &rs_vals[rs_vals.len() - n..];
    let rs_var = mean(window);
    let rs_vol = rs_var.max(0.0).sqrt() * ANNUALIZATION_FACTOR.sqrt();

    Some(RogersSatchellResult {
        volatility: rs_vol,
        variance: rs_var,
    })
}

// ─── 3. Bipower Variation ───────────────────────────────────────────────────

/// Bipower Variation (Barndorff-Nielsen & Shephard, 2004).
/// Robust to jumps; measures continuous component of quadratic variation.
/// bpv = (pi/2) * mean( |r[i]| * |r[i-1]| )
pub fn compute_bipower_variation(
    candles: &[Candle],
    period: Option<usize>,
) -> Option<BipowerVariationResult> {
    let n = period.unwrap_or(DEFAULT_PERIOD);
    let returns = log_returns(candles);
    if returns.len() < n {
        return None;
    }

    let window = &returns[returns.len() - n..];
    let mut bpv_sum = 0.0;
    for i in 1..window.len() {
        bpv_sum += window[i].abs() * window[i - 1].abs();
    }
    let bpv = (std::f64::consts::PI / 2.0) * (bpv_sum / (window.len() - 1) as f64);
    let bv = bpv.max(0.0).sqrt() * ANNUALIZATION_FACTOR.sqrt();

    Some(BipowerVariationResult {
        volatility: bv,
        bipower_var: bpv,
    })
}

// ─── 4. Realized Variance (close-to-close) ──────────────────────────────────

/// Realized Variance: sum of squared log returns.
/// Simple but assumes no microstructure noise.
/// rv = sum(r[i]^2) over window
pub fn compute_realized_variance(
    candles: &[Candle],
    period: Option<usize>,
) -> Option<RealizedVarianceResult> {
    let n = period.unwrap_or(DEFAULT_PERIOD);
    let returns = log_returns(candles);
    if returns.len() < n {
        return None;
    }

    let window = &returns[returns.len() - n..];
    let rv: f64 = window.iter().map(|r| r.powi(2)).sum();
    let vol = (rv * ANNUALIZATION_FACTOR).sqrt();

    Some(RealizedVarianceResult {
        volatility: vol,
        variance: rv,
    })
}

// ─── 5. Garman-Klass-Yang-Zhang (hybrid) ────────────────────────────────────

/// Garman-Klass-Yang-Zhang hybrid estimator.
/// Combines intraday OHLC dynamics with overnight jumps.
/// s2_o  = var(ln(open / close_prev))
/// s2_c  = var(ln(close / open))
/// s2_rs = mean(ln(h/c)*ln(h/o) + ln(l/c)*ln(l/o))
/// gkyz  = s2_o + s2_c + s2_rs
pub fn compute_garman_klass_yang_zhang(
    candles: &[Candle],
    period: Option<usize>,
) -> Option<GarmanKlassYangZhangResult> {
    let n = period.unwrap_or(DEFAULT_PERIOD);
    if candles.len() < n + 1 {
        return None;
    }

    let mut overnight_jumps = Vec::with_capacity(candles.len() - 1);
    let mut intraday_returns = Vec::with_capacity(candles.len());
    let mut rs_terms = Vec::with_capacity(candles.len());

    // First candle: only intraday
    {
        let o = candles[0].open as f64;
        let h = candles[0].high as f64;
        let l = candles[0].low as f64;
        let cl = candles[0].close as f64;
        if o > 0.0 && h > 0.0 && l > 0.0 && cl > 0.0 {
            intraday_returns.push((cl / o).ln());
            rs_terms.push((h / cl).ln() * (h / o).ln() + (l / cl).ln() * (l / o).ln());
        }
    }

    for i in 1..candles.len() {
        let o = candles[i].open as f64;
        let h = candles[i].high as f64;
        let l = candles[i].low as f64;
        let cl = candles[i].close as f64;
        let pc = candles[i - 1].close as f64;
        if o <= 0.0 || h <= 0.0 || l <= 0.0 || cl <= 0.0 || pc <= 0.0 {
            continue;
        }
        overnight_jumps.push((o / pc).ln());
        intraday_returns.push((cl / o).ln());
        rs_terms.push((h / cl).ln() * (h / o).ln() + (l / cl).ln() * (l / o).ln());
    }

    if overnight_jumps.len() < n || intraday_returns.len() < n || rs_terms.len() < n {
        return None;
    }

    let ov = &overnight_jumps[overnight_jumps.len() - n..];
    let id = &intraday_returns[intraday_returns.len() - n..];
    let rs = &rs_terms[rs_terms.len() - n..];

    let s2_o = variance_pop(ov);
    let s2_c = variance_pop(id);
    let s2_rs = mean(rs);

    let gkyz = s2_o + s2_c + s2_rs;
    let vol = gkyz.max(0.0).sqrt() * ANNUALIZATION_FACTOR.sqrt();

    Some(GarmanKlassYangZhangResult {
        volatility: vol,
        overnight_var: s2_o,
        intraday_var: s2_c,
        rs_var: s2_rs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_candles(n: usize) -> Vec<Candle> {
        let mut candles = Vec::new();
        let mut price = 1800.0f32;
        for i in 0..n {
            let o = price;
            let h = price + 5.0 + (i as f32 * 0.3 % 3.0);
            let l = price - 5.0 - (i as f32 * 0.7 % 2.0);
            let c = price + ((i as f32 * 1.7).sin() * 4.0);
            candles.push(Candle {
                timestamp: 1000000 + i as u64 * 86400,
                open: o,
                high: h,
                low: l,
                close: c,
            });
            price = c + ((i as f32 * 0.5).cos() * 2.0);
        }
        candles
    }

    #[test]
    fn test_yang_zhang() {
        let candles = make_candles(50);
        let r = compute_yang_zhang(&candles, None).unwrap();
        assert!(r.volatility > 0.0);
        assert!(r.volatility < 10.0);
        assert!(r.overnight_var >= 0.0);
        assert!(r.close_to_close_var >= 0.0);
    }

    #[test]
    fn test_rogers_satchell() {
        let candles = make_candles(50);
        let r = compute_rogers_satchell(&candles, None).unwrap();
        assert!(r.volatility > 0.0);
        assert!(r.variance >= 0.0);
    }

    #[test]
    fn test_bipower_variation() {
        let candles = make_candles(50);
        let r = compute_bipower_variation(&candles, None).unwrap();
        assert!(r.volatility > 0.0);
        assert!(r.bipower_var >= 0.0);
    }

    #[test]
    fn test_realized_variance() {
        let candles = make_candles(50);
        let r = compute_realized_variance(&candles, None).unwrap();
        assert!(r.volatility > 0.0);
        assert!(r.variance >= 0.0);
    }

    #[test]
    fn test_garman_klass_yang_zhang() {
        let candles = make_candles(50);
        let r = compute_garman_klass_yang_zhang(&candles, None).unwrap();
        assert!(r.volatility > 0.0);
        assert!(r.overnight_var >= 0.0);
        assert!(r.intraday_var >= 0.0);
        assert!(r.rs_var >= 0.0);
    }

    #[test]
    fn test_too_few_candles_returns_none() {
        let few = make_candles(3);
        assert!(compute_yang_zhang(&few, None).is_none());
        assert!(compute_rogers_satchell(&few, None).is_none());
        assert!(compute_bipower_variation(&few, None).is_none());
        assert!(compute_realized_variance(&few, None).is_none());
        assert!(compute_garman_klass_yang_zhang(&few, None).is_none());
    }

    #[test]
    fn test_custom_period() {
        let candles = make_candles(50);
        let yz10 = compute_yang_zhang(&candles, Some(10)).unwrap();
        assert!(yz10.volatility > 0.0);
        let rs5 = compute_rogers_satchell(&candles, Some(5)).unwrap();
        assert!(rs5.volatility > 0.0);
    }
}
