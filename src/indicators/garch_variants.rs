use serde::Serialize;
use crate::math::structs::Candle;
use crate::math::helpers::{variance, closes};

// ─── GJR-GARCH(1,1) ─────────────────────────────────────────────────────────

#[derive(Clone, Default, Serialize)]
pub struct GjrGarchResult {
    pub current_variance: f64,
    pub current_vol: f64,
    pub annualized_vol: f64,
    pub alpha: f64,
    pub gamma: f64,
    pub beta: f64,
    pub omega: f64,
    pub leverage_effect: bool,
}

pub fn compute_gjr_garch(candles: &[Candle]) -> Option<GjrGarchResult> {
    let prices = closes(candles);
    if prices.len() < 10 { return None; }

    let returns: Vec<f64> = prices.windows(2)
        .map(|w| (w[1] / w[0]).ln())
        .collect();
    if returns.is_empty() { return None; }

    let r_var = variance(&returns);
    if r_var <= 0.0 { return None; }

    let alpha = 0.05_f64;
    let gamma = 0.10_f64;
    let beta = 0.85_f64;
    let omega = r_var * (1.0 - alpha - gamma / 2.0 - beta);

    let mut sigma2 = r_var;
    for i in 1..returns.len() {
        let r = returns[i - 1];
        let indicator = if r < 0.0 { 1.0 } else { 0.0 };
        sigma2 = omega + alpha * r * r + gamma * r * r * indicator + beta * sigma2;
        if !sigma2.is_finite() || sigma2 <= 0.0 { sigma2 = r_var; }
    }

    let current_vol = sigma2.sqrt();
    let leverage = gamma > 0.0;

    Some(GjrGarchResult {
        current_variance: sigma2,
        current_vol,
        annualized_vol: current_vol * (252.0_f64).sqrt(),
        alpha,
        gamma,
        beta,
        omega,
        leverage_effect: leverage,
    })
}

// ─── EGARCH(1,1) ─────────────────────────────────────────────────────────────

#[derive(Clone, Default, Serialize)]
pub struct EGarchResult {
    pub log_variance: f64,
    pub current_vol: f64,
    pub annualized_vol: f64,
    pub gamma: f64,
    pub omega: f64,
    pub alpha: f64,
    pub beta: f64,
}

pub fn compute_egarch(candles: &[Candle]) -> Option<EGarchResult> {
    let prices = closes(candles);
    if prices.len() < 10 { return None; }

    let returns: Vec<f64> = prices.windows(2)
        .map(|w| (w[1] / w[0]).ln())
        .collect();
    if returns.is_empty() { return None; }

    let r_var = variance(&returns);
    if r_var <= 0.0 { return None; }

    let omega = 0.01_f64;
    let alpha = 0.10_f64;
    let gamma = -0.05_f64;
    let beta = 0.90_f64;
    let sqrt_2_over_pi = (2.0_f64 / std::f64::consts::PI).sqrt();

    let mut ln_sigma2 = r_var.ln();
    let mut sigma = r_var.sqrt();

    for i in 1..returns.len() {
        let r = returns[i - 1];
        let z = if sigma > 1e-15 { r / sigma } else { 0.0 };
        let abs_z = z.abs();

        ln_sigma2 = omega + alpha * (abs_z - sqrt_2_over_pi) + gamma * z + beta * ln_sigma2;
        if !ln_sigma2.is_finite() { ln_sigma2 = r_var.ln(); }
        sigma = ln_sigma2.exp().sqrt();
    }

    let current_vol = sigma;
    Some(EGarchResult {
        log_variance: ln_sigma2,
        current_vol,
        annualized_vol: current_vol * (252.0_f64).sqrt(),
        gamma,
        omega,
        alpha,
        beta,
    })
}

// ─── GARCH(2,1) ──────────────────────────────────────────────────────────────

#[derive(Clone, Default, Serialize)]
pub struct Garch21Result {
    pub current_variance: f64,
    pub current_vol: f64,
    pub annualized_vol: f64,
    pub alpha1: f64,
    pub alpha2: f64,
    pub beta: f64,
    pub omega: f64,
}

pub fn compute_garch21(candles: &[Candle]) -> Option<Garch21Result> {
    let prices = closes(candles);
    if prices.len() < 12 { return None; }

    let returns: Vec<f64> = prices.windows(2)
        .map(|w| (w[1] / w[0]).ln())
        .collect();
    if returns.len() < 2 { return None; }

    let r_var = variance(&returns);
    if r_var <= 0.0 { return None; }

    let alpha1 = 0.08_f64;
    let alpha2 = 0.05_f64;
    let beta = 0.82_f64;
    let omega = r_var * (1.0 - alpha1 - alpha2 - beta);

    let mut sigma2 = r_var;

    for i in 2..returns.len() {
        let r1_sq = returns[i - 1] * returns[i - 1];
        let r2_sq = returns[i - 2] * returns[i - 2];

        let new_sigma2 = omega + alpha1 * r1_sq + alpha2 * r2_sq + beta * sigma2;
        sigma2 = if !new_sigma2.is_finite() || new_sigma2 <= 0.0 { r_var } else { new_sigma2 };
    }

    let current_vol = sigma2.sqrt();
    Some(Garch21Result {
        current_variance: sigma2,
        current_vol,
        annualized_vol: current_vol * (252.0_f64).sqrt(),
        alpha1,
        alpha2,
        beta,
        omega,
    })
}

// ─── Component GARCH ─────────────────────────────────────────────────────────

#[derive(Clone, Default, Serialize)]
pub struct ComponentGarchResult {
    pub long_run_variance: f64,
    pub current_variance: f64,
    pub current_vol: f64,
    pub annualized_vol: f64,
    pub alpha: f64,
    pub beta: f64,
    pub rho: f64,
    pub phi: f64,
}

pub fn compute_component_garch(candles: &[Candle]) -> Option<ComponentGarchResult> {
    let prices = closes(candles);
    if prices.len() < 20 { return None; }

    let returns: Vec<f64> = prices.windows(2)
        .map(|w| (w[1] / w[0]).ln())
        .collect();
    if returns.is_empty() { return None; }

    let omega_bar = variance(&returns);
    if omega_bar <= 0.0 { return None; }

    let rho = 0.95_f64;
    let phi = 0.05_f64;
    let alpha = 0.05_f64;
    let beta = 0.85_f64;

    let mut q = omega_bar;
    let mut sigma2 = omega_bar;

    for i in 1..returns.len() {
        let r = returns[i - 1];
        let r_sq = r * r;

        // Long-run component
        q = omega_bar + rho * (q - omega_bar) + phi * (r_sq - sigma2);
        if !q.is_finite() || q <= 0.0 { q = omega_bar; }

        // Short-run component
        sigma2 = q + alpha * (r_sq - q) + beta * (sigma2 - q);
        if !sigma2.is_finite() || sigma2 <= 0.0 { sigma2 = omega_bar; }
    }

    let current_vol = sigma2.sqrt();
    Some(ComponentGarchResult {
        long_run_variance: omega_bar,
        current_variance: sigma2,
        current_vol,
        annualized_vol: current_vol * (252.0_f64).sqrt(),
        alpha,
        beta,
        rho,
        phi,
    })
}

// ─── Parkinson Realized Volatility ───────────────────────────────────────────

#[derive(Clone, Default, Serialize)]
pub struct ParkinsonVolResult {
    pub volatility: f64,
    pub annualized_vol: f64,
}

pub fn compute_parkinson_vol(candles: &[Candle]) -> Option<ParkinsonVolResult> {
    if candles.is_empty() { return None; }
    let ln2 = 2.0_f64.ln();
    let n = candles.len() as f64;

    let sum: f64 = candles.iter()
        .map(|c| {
            let h = c.high as f64;
            let l = c.low as f64;
            if h > 0.0 && l > 0.0 && h >= l {
                let ln_hl = (h / l).ln();
                ln_hl * ln_hl
            } else {
                0.0
            }
        })
        .sum();

    let variance_est = sum / (4.0 * n * ln2);
    if variance_est < 0.0 { return None; }
    let vol = variance_est.sqrt();

    Some(ParkinsonVolResult {
        volatility: vol,
        annualized_vol: vol * (252.0_f64).sqrt(),
    })
}

// ─── Meilijson (1980) Volatility ─────────────────────────────────────────────

#[derive(Clone, Default, Serialize)]
pub struct MeilijsonVolResult {
    pub volatility: f64,
    pub annualized_vol: f64,
}

pub fn compute_meilijson_vol(candles: &[Candle]) -> Option<MeilijsonVolResult> {
    if candles.is_empty() { return None; }
    let ln2 = 2.0_f64.ln();
    let n = candles.len() as f64;

    let sum: f64 = candles.iter()
        .map(|c| {
            let h = c.high as f64;
            let l = c.low as f64;
            let o = c.open as f64;
            let cl = c.close as f64;
            if h > 0.0 && l > 0.0 && h >= l {
                let range_term = (h - l).powi(2) / (4.0 * ln2);
                let body_term = ((2.0 * ln2 - 1.0) / ln2) * (cl - o).powi(2);
                range_term - body_term
            } else {
                0.0
            }
        })
        .sum();

    let variance_est = sum / n;
    if variance_est < 0.0 { return None; }
    let vol = variance_est.sqrt();

    Some(MeilijsonVolResult {
        volatility: vol,
        annualized_vol: vol * (252.0_f64).sqrt(),
    })
}

#[cfg(test)]
mod garch_variants_verify {
    use super::*;
    use crate::math::structs::Candle;

    fn make_candles(count: usize, base: f32, step: f32) -> Vec<Candle> {
        (0..count)
            .map(|i| {
                let p = base + i as f32 * step;
                Candle {
                    timestamp: i as u64,
                    open: p,
                    high: p * 1.01,
                    low: p * 0.99,
                    close: p + step * 0.5,
                }
            })
            .collect()
    }

    #[test]
    fn test_gjr_garch() {
        let c = make_candles(50, 100.0, 0.5);
        let r = compute_gjr_garch(&c).expect("GJR-GARCH should return Some");
        assert!(r.current_variance > 0.0);
        assert!(r.current_vol > 0.0);
        assert!(r.annualized_vol > r.current_vol);
        assert_eq!(r.alpha, 0.05);
        assert_eq!(r.gamma, 0.10);
        assert_eq!(r.beta, 0.85);
    }

    #[test]
    fn test_egarch() {
        let c = make_candles(50, 100.0, 0.5);
        let r = compute_egarch(&c).expect("EGARCH should return Some");
        assert!(r.current_vol > 0.0);
        assert!(r.annualized_vol > r.current_vol);
        assert!(r.log_variance.is_finite());
        assert_eq!(r.gamma, -0.05);
    }

    #[test]
    fn test_garch21() {
        let c = make_candles(50, 100.0, 0.5);
        let r = compute_garch21(&c).expect("GARCH(2,1) should return Some");
        assert!(r.current_variance > 0.0);
        assert!(r.current_vol > 0.0);
        assert!(r.annualized_vol > r.current_vol);
        assert_eq!(r.alpha1, 0.08);
        assert_eq!(r.alpha2, 0.05);
        assert_eq!(r.beta, 0.82);
    }

    #[test]
    fn test_component_garch() {
        let c = make_candles(50, 100.0, 0.5);
        let r = compute_component_garch(&c).expect("Component GARCH should return Some");
        assert!(r.long_run_variance > 0.0);
        assert!(r.current_variance > 0.0);
        assert!(r.current_vol > 0.0);
        assert!(r.annualized_vol > r.current_vol);
    }

    #[test]
    fn test_parkinson_vol() {
        let c = make_candles(30, 100.0, 0.5);
        let r = compute_parkinson_vol(&c).expect("Parkinson vol should return Some");
        assert!(r.volatility > 0.0);
        assert!(r.annualized_vol > r.volatility);
    }

    #[test]
    fn test_meilijson_vol() {
        let c = make_candles(30, 100.0, 0.5);
        let r = compute_meilijson_vol(&c).expect("Meilijson vol should return Some");
        assert!(r.volatility > 0.0);
        assert!(r.annualized_vol > r.volatility);
    }

    #[test]
    fn test_insufficient_data_returns_none() {
        let c = make_candles(3, 100.0, 0.5);
        assert!(compute_gjr_garch(&c).is_none());
        assert!(compute_egarch(&c).is_none());
        assert!(compute_garch21(&c).is_none());
        assert!(compute_component_garch(&c).is_none());
    }

    #[test]
    fn test_empty_returns_none() {
        let c: Vec<Candle> = vec![];
        assert!(compute_gjr_garch(&c).is_none());
        assert!(compute_egarch(&c).is_none());
        assert!(compute_garch21(&c).is_none());
        assert!(compute_component_garch(&c).is_none());
        assert!(compute_parkinson_vol(&c).is_none());
        assert!(compute_meilijson_vol(&c).is_none());
    }
}
