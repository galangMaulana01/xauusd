use crate::math::helpers::*;
use crate::math::structs::Candle;
use serde::Serialize;

// ═══════════════════════════════════════════════════════════════════════════════
// Result structs
// ═══════════════════════════════════════════════════════════════════════════════

#[derive(Clone, Default, Serialize)]
pub struct CamarillaPivotResult {
    pub pp: f64,
    pub r1: f64,
    pub r2: f64,
    pub r3: f64,
    pub r4: f64,
    pub s1: f64,
    pub s2: f64,
    pub s3: f64,
    pub s4: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct WoodiePivotResult {
    pub pp: f64,
    pub r1: f64,
    pub r2: f64,
    pub s1: f64,
    pub s2: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct DemarkPivotResult {
    pub pp: f64,
    pub r1: f64,
    pub s1: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct FibonacciPivotResult {
    pub pp: f64,
    pub r1: f64,
    pub r2: f64,
    pub r3: f64,
    pub s1: f64,
    pub s2: f64,
    pub s3: f64,
}

#[derive(Clone, Default, Serialize)]
pub struct EhlersInstantaneousTrendlineResult {
    pub trendline: Vec<f64>,
    pub signal: String,
}

#[derive(Clone, Default, Serialize)]
pub struct MesaSineWaveResult {
    pub sine: Vec<f64>,
    pub lead_sine: Vec<f64>,
    pub trend_mode: Vec<bool>,
    pub signal: String,
}

#[derive(Clone, Default, Serialize)]
pub struct EhlersCyberCycleResult {
    pub cycle: Vec<f64>,
    pub signal_line: Vec<f64>,
    pub signal: String,
}

#[derive(Clone, Default, Serialize)]
pub struct EhlersFisherTransformResult {
    pub fisher: Vec<f64>,
    pub trigger: Vec<f64>,
    pub signal: String,
}

#[derive(Clone, Default, Serialize)]
pub struct CenterOfGravityResult {
    pub cog: Vec<f64>,
    pub signal_line: Vec<f64>,
    pub signal: String,
}

// ═══════════════════════════════════════════════════════════════════════════════
// 1. Camarilla Pivot Points
// ═══════════════════════════════════════════════════════════════════════════════

pub fn camarilla_pivots(candles: &[Candle]) -> Option<CamarillaPivotResult> {
    if candles.len() < 2 {
        return None;
    }
    // Use the previous candle's H, L, C
    let prev = &candles[candles.len() - 2];
    let h = prev.high as f64;
    let l = prev.low as f64;
    let c = prev.close as f64;
    let range = h - l;
    let factor = 1.1;

    Some(CamarillaPivotResult {
        pp: (h + l + c) / 3.0,
        r4: c + range * factor / 2.0,
        r3: c + range * factor / 4.0,
        r2: c + range * factor / 6.0,
        r1: c + range * factor / 12.0,
        s1: c - range * factor / 12.0,
        s2: c - range * factor / 6.0,
        s3: c - range * factor / 4.0,
        s4: c - range * factor / 2.0,
    })
}

// ═══════════════════════════════════════════════════════════════════════════════
// 2. Woodie Pivot Points
// ═══════════════════════════════════════════════════════════════════════════════

pub fn woodie_pivots(candles: &[Candle]) -> Option<WoodiePivotResult> {
    if candles.len() < 2 {
        return None;
    }
    let prev = &candles[candles.len() - 2];
    let h = prev.high as f64;
    let l = prev.low as f64;
    let c = prev.close as f64;

    let pp = (h + l + 2.0 * c) / 4.0;
    let r1 = 2.0 * pp - l;
    let r2 = pp + (h - l);
    let s1 = 2.0 * pp - h;
    let s2 = pp - (h - l);

    Some(WoodiePivotResult { pp, r1, r2, s1, s2 })
}

// ═══════════════════════════════════════════════════════════════════════════════
// 3. DeMark Pivot Points
// ═══════════════════════════════════════════════════════════════════════════════

pub fn demark_pivots(candles: &[Candle]) -> Option<DemarkPivotResult> {
    if candles.len() < 2 {
        return None;
    }
    let prev = &candles[candles.len() - 2];
    let h = prev.high as f64;
    let l = prev.low as f64;
    let o = prev.open as f64;
    let c = prev.close as f64;

    let x = if c < o {
        h + 2.0 * l + c
    } else if c > o {
        2.0 * h + l + c
    } else {
        h + l + 2.0 * c
    };

    let pp = x / 4.0;
    let r1 = x / 2.0 - l;
    let s1 = x / 2.0 - h;

    Some(DemarkPivotResult { pp, r1, s1 })
}

// ═══════════════════════════════════════════════════════════════════════════════
// 4. Fibonacci Pivot Points
// ═══════════════════════════════════════════════════════════════════════════════

pub fn fibonacci_pivots(candles: &[Candle]) -> Option<FibonacciPivotResult> {
    if candles.len() < 2 {
        return None;
    }
    let prev = &candles[candles.len() - 2];
    let h = prev.high as f64;
    let l = prev.low as f64;
    let c = prev.close as f64;
    let range = h - l;

    let pp = (h + l + c) / 3.0;
    let r1 = pp + 0.382 * range;
    let r2 = pp + 0.618 * range;
    let r3 = pp + 1.0 * range;
    let s1 = pp - 0.382 * range;
    let s2 = pp - 0.618 * range;
    let s3 = pp - 1.0 * range;

    Some(FibonacciPivotResult {
        pp,
        r1,
        r2,
        r3,
        s1,
        s2,
        s3,
    })
}

// ═══════════════════════════════════════════════════════════════════════════════
// 5. Ehlers Instantaneous Trendline
//    Smoothed price: sp[i] = (4*C[i] + 3*C[i-1] + 2*C[i-2] + C[i-3]) / 10
//    Trendline:      it[i] = 0.5*(sp[i] - sp[i-2]) + 0.5*(it[i-1] + it[i-2])
//    Seeded with it[0] = sp[0], it[1] = sp[1]
// ═══════════════════════════════════════════════════════════════════════════════

pub fn ehlers_instantaneous_trendline(
    candles: &[Candle],
) -> Option<EhlersInstantaneousTrendlineResult> {
    let cl = closes(candles);
    let n = cl.len();
    if n < 4 {
        return None;
    }

    // Smoothed price
    let mut sp = vec![0.0f64; n];
    for i in 3..n {
        sp[i] = (4.0 * cl[i] + 3.0 * cl[i - 1] + 2.0 * cl[i - 2] + cl[i - 3]) / 10.0;
    }
    // Fill early values with close for seeding
    sp[0] = cl[0];
    if n > 1 {
        sp[1] = cl[1];
    }
    if n > 2 {
        sp[2] = cl[2];
    }

    let mut it = vec![0.0f64; n];
    it[0] = sp[0];
    it[1] = sp[1];
    for i in 2..n {
        it[i] = 0.5 * (sp[i] - sp[i - 2]) + 0.5 * (it[i - 1] + it[i - 2]);
    }

    let last = *it.last().unwrap();
    let prev = it[n - 2];
    let signal = if last > prev {
        "bullish".into()
    } else {
        "bearish".into()
    };

    Some(EhlersInstantaneousTrendlineResult {
        trendline: it,
        signal,
    })
}

// ═══════════════════════════════════════════════════════════════════════════════
// 6. MESA Sine Wave (Ehlers, 1992)
//    Uses Hilbert Transform to decompose price into sine and lead-sine components.
// ═══════════════════════════════════════════════════════════════════════════════

pub fn mesa_sine_wave(candles: &[Candle]) -> Option<MesaSineWaveResult> {
    let cl = closes(candles);
    let n = cl.len();
    if n < 10 {
        return None;
    }

    let period = 20.0f64;

    // Smooth = (4*close + 3*close[1] + 2*close[2] + close[3]) / 10
    let mut smooth = vec![0.0f64; n];
    for i in 3..n {
        smooth[i] = (4.0 * cl[i] + 3.0 * cl[i - 1] + 2.0 * cl[i - 2] + cl[i - 3]) / 10.0;
    }

    // Detrender with Hilbert Transform weighting
    // detrender[i] = (0.0962*smooth[i] + 0.5769*smooth[i-2] - 0.5769*smooth[i-4] - 0.0962*smooth[i-6]) * (0.075*period + 0.54)
    let q1_coeff = 0.075 * period + 0.54;
    let mut detrender = vec![0.0f64; n];
    for i in 6..n {
        detrender[i] = (0.0962 * smooth[i] + 0.5769 * smooth[i - 2]
            - 0.5769 * smooth[i - 4]
            - 0.0962 * smooth[i - 6])
            * q1_coeff;
    }

    // Quadrature component Q1 (same transform applied to detrender)
    let mut q1 = vec![0.0f64; n];
    for i in 6..n {
        q1[i] = (0.0962 * detrender[i] + 0.5769 * detrender[i - 2]
            - 0.5769 * detrender[i - 4]
            - 0.0962 * detrender[i - 6])
            * q1_coeff;
    }

    // In-phase component I1 = detrender delayed by 3 bars
    let mut i1 = vec![0.0f64; n];
    for i in 9..n {
        i1[i] = detrender[i - 3];
    }

    // Phase, Sine, Lead Sine
    let pi = std::f64::consts::PI;
    let mut sine = vec![0.0f64; n];
    let mut lead_sine = vec![0.0f64; n];
    let mut phase_vec = vec![0.0f64; n];

    for i in 9..n {
        let phase = q1[i].atan2(i1[i]);
        phase_vec[i] = phase * 180.0 / pi; // degrees
        sine[i] = phase.sin();
        lead_sine[i] = (phase + pi / 4.0).sin();
    }

    // Trend mode: sine crosses lead_sine
    let mut trend_mode = vec![false; n];
    for i in 10..n {
        trend_mode[i] =
            (sine[i] - lead_sine[i]).signum() != (sine[i - 1] - lead_sine[i - 1]).signum();
    }

    let last_sine = *sine.last().unwrap();
    let last_lead = *lead_sine.last().unwrap();
    let signal = if last_sine > last_lead {
        "bullish".into()
    } else {
        "bearish".into()
    };

    Some(MesaSineWaveResult {
        sine,
        lead_sine,
        trend_mode,
        signal,
    })
}

// ═══════════════════════════════════════════════════════════════════════════════
// 7. Ehlers Cyber Cycle (Ehlers, 2001)
//    Smooth = (close + 2*close[1] + 2*close[2] + close[3]) / 6
//    Cycle[i] = (1-0.5*α)²*(smooth - 2*smooth[1] + smooth[2])
//               + 2*(1-α)*Cycle[i-1] - (1-α)²*Cycle[i-2]
//    α = 2/(period+1) with period=20
// ═══════════════════════════════════════════════════════════════════════════════

pub fn ehlers_cyber_cycle(candles: &[Candle]) -> Option<EhlersCyberCycleResult> {
    let cl = closes(candles);
    let n = cl.len();
    if n < 5 {
        return None;
    }

    let period = 20.0f64;
    let alpha = 2.0 / (period + 1.0);

    // Smooth
    let mut smooth = vec![0.0f64; n];
    for i in 2..n {
        smooth[i] = (cl[i] + 2.0 * cl[i - 1] + 2.0 * cl[i - 2] + cl[i - 3.min(i)]) / 6.0;
    }
    // Fix index 2 to not underflow: we only iterate from 3 to be safe
    if n > 2 {
        smooth[2] = (cl[2] + 2.0 * cl[1] + 2.0 * cl[0] + cl[0]) / 6.0;
    }
    // Actually just redo properly from index 3
    for i in 3..n {
        smooth[i] = (cl[i] + 2.0 * cl[i - 1] + 2.0 * cl[i - 2] + cl[i - 3]) / 6.0;
    }

    let one_minus_a = 1.0 - alpha;
    let coeff_sq = (1.0 - 0.5 * alpha).powi(2);

    let mut cycle = vec![0.0f64; n];
    // Seed: cycle[0..2] = 0
    for i in 3..n {
        cycle[i] = coeff_sq * (smooth[i] - 2.0 * smooth[i - 1] + smooth[i - 2])
            + 2.0 * one_minus_a * cycle[i - 1]
            - one_minus_a.powi(2) * cycle[i - 2];
    }

    // Signal line: 3-bar SMA of cycle (trigger)
    let mut signal_line = vec![0.0f64; n];
    for i in 2..n {
        signal_line[i] = (cycle[i] + cycle[i - 1] + cycle[i - 2]) / 3.0;
    }

    let last_c = cycle[n - 1];
    let last_s = signal_line[n - 1];
    let signal = if last_c > last_s && last_c > 0.0 {
        "bullish".into()
    } else if last_c < last_s && last_c < 0.0 {
        "bearish".into()
    } else {
        "neutral".into()
    };

    Some(EhlersCyberCycleResult {
        cycle,
        signal_line,
        signal,
    })
}

// ═══════════════════════════════════════════════════════════════════════════════
// 8. Ehlers Fisher Transform
//    Normalize price to [-1, 1] using highest/lowest over period
//    Fisher = 0.5 * ln((1+x)/(1-x))
//    EMA-smoothed: smooth = 0.5*value + 0.5*prev_smooth
//    Trigger = previous fisher value
// ═══════════════════════════════════════════════════════════════════════════════

pub fn ehlers_fisher_transform(candles: &[Candle]) -> Option<EhlersFisherTransformResult> {
    let hl = typical(candles); // (H+L+C)/3
    let n = hl.len();
    let period = 10usize;
    if n < period + 1 {
        return None;
    }

    // Normalize to [-1+ε, 1-ε]
    let mut norm = vec![0.0f64; n];
    for i in period..n {
        let window = &hl[i - period + 1..=i];
        let hi = highest(window);
        let lo = lowest(window);
        let range = hi - lo;
        if range > 1e-10 {
            // Map to [-1, 1], clamp to avoid ln(0)
            let mid = (hi + lo) / 2.0;
            let x_raw = 2.0 * (hl[i] - mid) / range;
            norm[i] = x_raw.max(-0.999).min(0.999);
        }
    }

    // Fisher transform with EMA smoothing
    let mut value = vec![0.0f64; n];
    let mut smoothed = vec![0.0f64; n];
    let mut fisher = vec![0.0f64; n];

    for i in period..n {
        // EMA smooth the normalized value
        if i == period {
            smoothed[i] = norm[i];
        } else {
            smoothed[i] = 0.5 * norm[i] + 0.5 * smoothed[i - 1];
        }
        let x = smoothed[i].max(-0.999).min(0.999);
        value[i] = 0.5 * ((1.0 + x) / (1.0 - x)).ln();
        // Fisher is the cumulative sum of values (simplified Ehlers form)
        if i == period {
            fisher[i] = value[i];
        } else {
            fisher[i] = 0.5 * value[i] + 0.5 * fisher[i - 1];
        }
    }

    // Trigger = previous fisher value
    let mut trigger = vec![0.0f64; n];
    for i in 1..n {
        trigger[i] = fisher[i - 1];
    }

    let last_f = fisher[n - 1];
    let last_t = trigger[n - 1];
    let signal = if last_f > last_t {
        "bullish".into()
    } else {
        "bearish".into()
    };

    Some(EhlersFisherTransformResult {
        fisher,
        trigger,
        signal,
    })
}

// ═══════════════════════════════════════════════════════════════════════════════
// 9. Center of Gravity (COG) Oscillator (Ehlers)
//    COG = -Σ(i+1)*hl2[i] / Σ hl2[i] + (period+1)/2
//    hl2 = (high + low) / 2
//    Signal = SMA(3) of COG
// ═══════════════════════════════════════════════════════════════════════════════

pub fn center_of_gravity(candles: &[Candle]) -> Option<CenterOfGravityResult> {
    let hi = highs(candles);
    let lo = lows(candles);
    let n = hi.len();
    let period = 10usize;
    if n < period + 2 {
        return None;
    }

    let mut hl2 = vec![0.0f64; n];
    for i in 0..n {
        hl2[i] = (hi[i] + lo[i]) / 2.0;
    }

    let mut cog = vec![0.0f64; n];
    for i in period - 1..n {
        let start = i + 1 - period;
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for j in 0..period {
            let weight = (j + 1) as f64;
            num += weight * hl2[start + j];
            den += hl2[start + j];
        }
        if den > 1e-10 {
            cog[i] = -num / den + (period as f64 + 1.0) / 2.0;
        }
    }

    // Signal line: SMA(3) of COG
    let mut signal_line = vec![0.0f64; n];
    for i in period + 1..n {
        signal_line[i] = (cog[i] + cog[i - 1] + cog[i - 2]) / 3.0;
    }

    let last_c = cog[n - 1];
    let last_s = signal_line[n - 1];
    let signal = if last_c > last_s {
        "bullish".into()
    } else {
        "bearish".into()
    };

    Some(CenterOfGravityResult {
        cog,
        signal_line,
        signal,
    })
}

// ═══════════════════════════════════════════════════════════════════════════════
// Tests
// ═══════════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    fn make_candles(prices: &[(f32, f32, f32, f32)]) -> Vec<Candle> {
        prices
            .iter()
            .enumerate()
            .map(|(i, &(o, h, l, c))| Candle {
                timestamp: i as u64 * 60,
                open: o,
                high: h,
                low: l,
                close: c,
            })
            .collect()
    }

    #[test]
    fn test_camarilla() {
        let candles = make_candles(&[(100.0, 105.0, 95.0, 102.0), (102.0, 106.0, 98.0, 103.0)]);
        let r = camarilla_pivots(&candles).unwrap();
        // Uses prev candle: H=105, L=95, C=102, range=10
        assert!(r.r4 > r.r3);
        assert!(r.r3 > r.r2);
        assert!(r.r2 > r.r1);
        assert!(r.r1 > r.s1);
        assert!(r.s2 < r.s1);
        assert!(r.s3 < r.s2);
        assert!(r.s4 < r.s3);
    }

    #[test]
    fn test_woodie() {
        let candles = make_candles(&[(100.0, 105.0, 95.0, 102.0), (102.0, 106.0, 98.0, 103.0)]);
        let r = woodie_pivots(&candles).unwrap();
        let expected_pp = (105.0 + 95.0 + 2.0 * 102.0) / 4.0;
        assert!((r.pp - expected_pp).abs() < 1e-10);
    }

    #[test]
    fn test_demark() {
        let candles = make_candles(&[
            (100.0, 105.0, 95.0, 102.0), // close(102) > open(100)
            (102.0, 106.0, 98.0, 103.0),
        ]);
        let r = demark_pivots(&candles).unwrap();
        // Uses prev candle (index 0): O=100, H=105, L=95, C=102
        // close > open => x = 2*105 + 95 + 102 = 407
        assert!((r.pp - 407.0 / 4.0).abs() < 1e-10);
        assert!((r.r1 - (407.0 / 2.0 - 95.0)).abs() < 1e-10);
        assert!((r.s1 - (407.0 / 2.0 - 105.0)).abs() < 1e-10);
    }

    #[test]
    fn test_fibonacci_pivots() {
        let candles = make_candles(&[(100.0, 105.0, 95.0, 102.0), (102.0, 106.0, 98.0, 103.0)]);
        let r = fibonacci_pivots(&candles).unwrap();
        assert!(r.r3 > r.r2);
        assert!(r.s3 < r.s2);
    }

    #[test]
    fn test_ehlers_it() {
        let candles: Vec<Candle> = (0..30)
            .map(|i| {
                let p = 100.0 + (i as f32).sin() * 5.0;
                Candle {
                    timestamp: i * 60,
                    open: p,
                    high: p + 1.0,
                    low: p - 1.0,
                    close: p,
                }
            })
            .collect();
        let r = ehlers_instantaneous_trendline(&candles).unwrap();
        assert_eq!(r.trendline.len(), 30);
        assert!(!r.signal.is_empty());
    }

    #[test]
    fn test_mesa_sine() {
        let candles: Vec<Candle> = (0..30)
            .map(|i| {
                let p = 100.0 + (i as f32).sin() * 5.0;
                Candle {
                    timestamp: i * 60,
                    open: p,
                    high: p + 1.0,
                    low: p - 1.0,
                    close: p,
                }
            })
            .collect();
        let r = mesa_sine_wave(&candles).unwrap();
        assert_eq!(r.sine.len(), 30);
    }

    #[test]
    fn test_cyber_cycle() {
        let candles: Vec<Candle> = (0..30)
            .map(|i| {
                let p = 100.0 + (i as f32).sin() * 5.0;
                Candle {
                    timestamp: i * 60,
                    open: p,
                    high: p + 1.0,
                    low: p - 1.0,
                    close: p,
                }
            })
            .collect();
        let r = ehlers_cyber_cycle(&candles).unwrap();
        assert_eq!(r.cycle.len(), 30);
    }

    #[test]
    fn test_fisher_transform() {
        let candles: Vec<Candle> = (0..30)
            .map(|i| {
                let p = 100.0 + (i as f32).sin() * 5.0;
                Candle {
                    timestamp: i * 60,
                    open: p,
                    high: p + 1.0,
                    low: p - 1.0,
                    close: p,
                }
            })
            .collect();
        let r = ehlers_fisher_transform(&candles).unwrap();
        assert_eq!(r.fisher.len(), 30);
    }

    #[test]
    fn test_cog() {
        let candles: Vec<Candle> = (0..30)
            .map(|i| {
                let p = 100.0 + (i as f32).sin() * 5.0;
                Candle {
                    timestamp: i * 60,
                    open: p,
                    high: p + 1.0,
                    low: p - 1.0,
                    close: p,
                }
            })
            .collect();
        let r = center_of_gravity(&candles).unwrap();
        assert_eq!(r.cog.len(), 30);
    }
}
